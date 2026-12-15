import warnings
warnings.filterwarnings("ignore")

import os
import json
import re
import time
import wave
import subprocess
import base64
from io import BytesIO
from datetime import datetime
import numpy as np
import anthropic
import gradio as gr
import cv2
from PIL import Image

# Claude APIクライアントの初期化（環境変数 ANTHROPIC_API_KEY を自動で読み込みます）
client = anthropic.Anthropic()
MODEL_ID = "claude-3-5-sonnet-20241022"  # または claude-3-opus-20240229 など

HISTORY_FILE = "/tmp/analysis_history.json"

def save_history(mode, verdict, ja_output, raw_output):
    history_data = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history_data = json.load(f)
        except Exception:
            history_data = []

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "verdict": verdict,
        "explanation": ja_output,
        "raw_output": raw_output
    }
    history_data.append(record)

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2)

    return HISTORY_FILE

def fetch_and_trim_from_url(url, start_sec=0, duration=4):
    raw_dl = "/tmp/url_raw.mp4"
    output_path = "/tmp/temp_clip.mp4"
    for f in [raw_dl, output_path]:
        if os.path.exists(f):
            os.remove(f)

    cmd_dl = [
        "yt-dlp",
        "-f", "best[height<=360][ext=mp4]/worst[ext=mp4]/best[height<=480]",
        "--match-filter", "duration < 300",
        "--socket-timeout", "10",
        "--no-playlist",
        "-o", raw_dl,
        url.strip()
    ]
    try:
        subprocess.run(cmd_dl, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        raise RuntimeError("URLからの動画取得が20秒を超えたため中断しました。")

    if not os.path.exists(raw_dl):
        raise RuntimeError("動画を取得できませんでした。")

    cmd_ff = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-i", raw_dl,
        "-t", str(duration),
        "-vf", "scale='min(256,iw)':-2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
        "-c:a", "aac", "-b:a", "64k",
        output_path
    ]
    subprocess.run(cmd_ff, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path

def trim_video_ultra_fast(input_path, start_sec=0, duration=4):
    output_path = "/tmp/temp_clip.mp4"
    if os.path.exists(output_path):
        os.remove(output_path)
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-i", input_path,
        "-t", str(duration),
        "-vf", "scale='min(256,iw)':-2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
        "-c:a", "aac", "-b:a", "64k",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path

def analyze_audio_features(video_path):
    wav_path = "/tmp/temp_audio.wav"
    if os.path.exists(wav_path):
        os.remove(wav_path)

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "wav", wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not os.path.exists(wav_path) or os.path.getsize(wav_path) <= 44:
        return "音声なし"

    try:
        with wave.open(wav_path, "rb") as wf:
            n_frames = wf.getnframes()
            if n_frames == 0:
                return "音声なし"
            samples = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0

        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))
        hop = 3200
        if len(samples) >= hop:
            chunks = samples[:len(samples) - (len(samples) % hop)].reshape(-1, hop)
            chunk_rms = np.sqrt(np.mean(chunks ** 2, axis=1))
            silence_ratio = float(np.mean(chunk_rms < 0.005)) * 100.0
            rms_std = float(np.std(chunk_rms))
        else:
            silence_ratio = 100.0 if peak < 0.005 else 0.0
            rms_std = 0.0

        return f"音声あり(RMS:{rms:.2f}, 無音:{silence_ratio:.0f}%, 変動:{rms_std:.2f})"
    except Exception:
        return "音声取得不可"

def extract_fast_visual_hints(video_path):
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    diffs = []
    sharpness_vals = []
    luma_vals = []

    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % 3 == 0: 
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luma_vals.append(float(np.mean(gray)))
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sharpness_vals.append(lap_var)
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))))
            prev_gray = gray
        idx += 1
    cap.release()

    motion_mean = float(np.mean(diffs)) if diffs else 0.0
    motion_max = float(np.max(diffs)) if diffs else 0.0
    sharp_mean = float(np.mean(sharpness_vals)) if sharpness_vals else 0.0
    luma_span = (float(np.max(luma_vals)) - float(np.min(luma_vals))) if luma_vals else 0.0

    return f"動き平均:{motion_mean:.1f}/最大:{motion_max:.1f}, 明暗差:{luma_span:.1f}, 鮮鋭度:{sharp_mean:.0f}"

def extract_frames_as_pil(video_path, nframes=4):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    frame_indices = [int(i * (total_frames - 1) / max(1, nframes - 1)) for i in range(nframes)]
    images = []

    current_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in frame_indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(frame_rgb))
        current_idx += 1
    cap.release()

    if not images:
        ret, frame = cv2.VideoCapture(video_path).read()
        if ret:
            images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        else:
            raise RuntimeError("動画からフレームを抽出できませんでした。")

    return images

def pil_to_base64(img):
    """PIL画像をBase64文字列に変換（Claude API送信要件）"""
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def clean_output_text(text):
    return re.sub(r"Verdict:\s*(Fake|Real|Uncertain)", "", text, flags=re.IGNORECASE).strip()

def format_verdict_banner(raw_text, mode, elapsed):
    lower = raw_text.lower()
    time_str = f"（処理時間: {elapsed:.1f}秒）"

    is_fake = "verdict: fake" in lower or ("fake" in lower and "real" not in lower and "uncertain" not in lower)
    is_uncertain = "verdict: uncertain" in lower or "判定保留" in lower or "不明" in lower

    if mode == "アニメのAI編集チェック":
        if is_fake:
            return f"## 判定結果：【Fake】AI編集・生成の痕跡あり {time_str}"
        elif is_uncertain:
            return f"## 判定結果：【判定保留】決定打がなく慎重判定 {time_str}"
        else:
            return f"## 判定結果：【Real】AI編集の痕跡なし {time_str}"
    else:
        if is_fake:
            return f"## 判定結果：【Fake】生成AIの可能性が高いです {time_str}"
        elif is_uncertain:
            return f"## 判定結果：【判定保留】自然現象やノイズ等もあり断定保留 {time_str}"
        else:
            return f"## 判定結果：【Real】本物（実写）の可能性が高いです {time_str}"

def analyze_unified(video_path, video_url, mode, start_sec, nframes):
    if not video_path and not (video_url and video_url.strip()):
        yield "### 動画をアップロードするか、動画のURLを入力してから開始してください。", "", "", None
        return

    start_time = time.time()
    try:
        if video_url and video_url.strip():
            yield "### [1/2] URLから軽量動画を取得して4秒間を切り出し中...", "動画を取得しています...", "", None
            clipped_path = fetch_and_trim_from_url(video_url, start_sec=start_sec, duration=4)
        else:
            yield "### [1/2] アップロード動画から4秒間を抽出しています...", "動画を準備しています...", "", None
            clipped_path = trim_video_ultra_fast(video_path, start_sec=start_sec, duration=4)
    except Exception as e:
        yield "### 動画の取得に失敗しました", str(e), "", None
        return

    yield f"### [2/2] {int(nframes)}枚のフレームと12観点＋音声・映像指標を分析中...", "分析を実行中です...", "", None

    pil_frames = extract_frames_as_pil(clipped_path, nframes=int(nframes))
    audio_summary = analyze_audio_features(clipped_path)
    visual_hints = extract_fast_visual_hints(clipped_path)

    if mode == "アニメのAI編集チェック":
        prompt_text = (
            f"Stats: {visual_hints} | {audio_summary}\n"
            "Check this anime clip across these 12 points + audio/motion stats concisely in Japanese "
            "(keep each item brief, ~10-20 chars; write '問題なし' or '対象外' if not applicable):\n"
            "1.文字化け 2.表情変化 3.現実的な表情 4.音声と口の動き 5.背景の動き "
            "6.AI生成マーク 7.太陽と影 8.瞳 9.指の数 10.きれいすぎる 11.焦点の一致 12.空間のねじれ\n"
            "Do NOT force Fake on ambiguous or stylized scenes; use Uncertain when unsure. "
            "End strictly with one line: Verdict: Fake, Verdict: Real, or Verdict: Uncertain."
        )
    else:
        prompt_text = (
            f"Stats: {visual_hints} | {audio_summary}\n"
            "Judge if this video is generative AI (Fake) or real (Real) using these 12 points + audio/motion stats concisely in Japanese "
            "(keep each item brief, ~10-20 chars; write '問題なし' or '対象外' if not applicable):\n"
            "1.文字化け 2.表情変化 3.現実的な表情 4.音声と口の動き 5.背景の動き "
            "6.AI生成マーク 7.太陽と影 8.瞳 9.指の数 10.きれいすぎる 11.焦点の一致 12.空間のねじれ\n"
            "Do NOT mistake fireworks, flashing lights, or camera noise for Fake; use Uncertain when ambiguous. "
            "End strictly with one line: Verdict: Fake, Verdict: Real, or Verdict: Uncertain."
        )

    # Claude用のメッセージ構築
    content_list = []
    for img in pil_frames:
        content_list.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": pil_to_base64(img)
            }
        })
    content_list.append({
        "type": "text",
        "text": prompt_text
    })

    try:
        response = client.messages.create(
            model=MODEL_ID,
            max_tokens=400,
            messages=[
                {"role": "user", "content": content_list}
            ]
        )
        
        raw_output = response.content[0].text

        final_ja = clean_output_text(raw_output)
        elapsed = time.time() - start_time
        banner = format_verdict_banner(raw_output, mode, elapsed)

        saved_file_path = save_history(mode, banner, final_ja, raw_output)
        yield banner, final_ja, raw_output, saved_file_path

    except Exception as e:
        yield "### エラーが発生しました", f"詳細: {str(e)}", "", None

with gr.Blocks(theme=gr.themes.Soft(), title="AI動画・アニメ編集チェッカー") as demo:
    gr.Markdown("# AI動画・アニメ編集チェッカー（Claude API版）")
    gr.Markdown("12のチェック項目と映像・音声の数値指標を組み合わせて総合判定します。")

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.TabItem("動画URLから判定"):
                    url_input = gr.Textbox(
                        label="X(Twitter)・TikTokなどの動画リンク",
                        placeholder="https://x.com/..."
                    )
                with gr.TabItem("ファイルから判定"):
                    video_input = gr.Video(label="判定する動画を選択（MP4など）")

            mode_radio = gr.Radio(
                choices=["アニメのAI編集チェック", "実写・一般動画のAI生成チェック"],
                value="実写・一般動画のAI生成チェック",
                label="判定モードを選択"
            )

            start_slider = gr.Slider(
                minimum=0, maximum=180, step=1, value=0,
                label="分析開始位置（秒）",
                info="指定した秒数から4秒間を分析します"
            )

            nframes_slider = gr.Slider(
                minimum=2, maximum=8, step=1, value=4,
                label="分析フレーム数（nframes）",
                info="抽出する画像数"
            )

            submit_btn = gr.Button("分析を開始する", variant="primary", size="lg")

            download_btn = gr.DownloadButton(
                label="履歴JSONファイルをダウンロード",
                value=HISTORY_FILE if os.path.exists(HISTORY_FILE) else None
            )

        with gr.Column(scale=1):
            verdict_output = gr.Markdown("### 左側からURLを入力するか動画をアップロードしてください")
            ja_output = gr.Textbox(
                label="12観点チェック結果",
                lines=15,
                placeholder="ここに12項目のチェック結果が表示されます。"
            )
            with gr.Accordion("AI生出力ログを表示", open=False):
                en_output = gr.Textbox(label="生出力ログ", lines=6)

    submit_btn.click(
        fn=analyze_unified,
        inputs=[video_input, url_input, mode_radio, start_slider, nframes_slider],
        outputs=[verdict_output, ja_output, en_output, download_btn]
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
