import os
import re
import io
import json
import time
import tempfile
import urllib.request
import urllib.parse
import gradio as gr
import yt_dlp
from google import genai
from google.genai import types
from PIL import Image

# 1. Gemini APIクライアントの初期化
client = genai.Client()

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

def extract_youtube_id(url):
    """YouTubeの各種URLから11桁の動画IDを抽出する"""
    pattern = r'(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|\/v\/)([0-9A-Za-z_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def fetch_youtube_fallback_frames(video_id):
    """YouTubeのボット制限で動画本体が取得できない場合のみ、シーン画像を取得する"""
    frames = []
    candidates = ["maxresdefault", "hqdefault", "1", "2", "3"]
    for name in candidates:
        if len(frames) >= 4:
            break
        img_url = f"https://img.youtube.com/vi/{video_id}/{name}.jpg"
        try:
            req = urllib.request.Request(img_url, headers={'User-Agent': BROWSER_UA})
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    pil_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                    if pil_img.width >= 120:
                        pil_img.thumbnail((512, 512))
                        frames.append(pil_img)
        except Exception:
            continue
    return frames

def fetch_tiktok_fallback(url, temp_dir):
    """TikTokの制限時に外部API経由で動画MP4（音声付き）を取得する"""
    try:
        api_url = f"https://www.tikwm.com/api/?url={urllib.parse.quote(url, safe='')}"
        req = urllib.request.Request(api_url, headers={'User-Agent': BROWSER_UA})
        with urllib.request.urlopen(req, timeout=10) as resp:
            res_json = json.loads(resp.read().decode('utf-8'))

        if res_json.get("code") == 0 and isinstance(res_json.get("data"), dict):
            data = res_json["data"]
            video_link = data.get("play") or data.get("wmplay")
            if video_link:
                if video_link.startswith("/"):
                    video_link = "https://www.tikwm.com" + video_link
                mp4_path = os.path.join(temp_dir, "tiktok_fallback.mp4")
                req_vid = urllib.request.Request(video_link, headers={'User-Agent': BROWSER_UA})
                with urllib.request.urlopen(req_vid, timeout=15) as vid_resp, open(mp4_path, "wb") as f:
                    f.write(vid_resp.read())
                if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
                    return mp4_path, []

            cover_link = data.get("origin_cover") or data.get("cover")
            if cover_link:
                if cover_link.startswith("/"):
                    cover_link = "https://www.tikwm.com" + cover_link
                req_img = urllib.request.Request(cover_link, headers={'User-Agent': BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=8) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    return None, [pil_img]
    except Exception:
        pass
    return None, []

def download_video_from_url(url, temp_dir):
    """X / TikTok / YouTube から軽量MP4（音声付き）を一時保存する"""
    ydl_opts = {
        'format': 'best[ext=mp4][height<=480]/best[ext=mp4][height<=720]/best[ext=mp4]/best',
        'outtmpl': os.path.join(temp_dir, 'video.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'http_headers': {'User-Agent': BROWSER_UA},
        'extractor_args': {
            'youtube': {
                'player_client': ['ios', 'android', 'tv_embedded']
            }
        },
    }

    for cookie_path in ['/etc/secrets/cookies.txt', 'cookies.txt']:
        if os.path.exists(cookie_path):
            ydl_opts['cookiefile'] = cookie_path
            break

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filepath = ydl.prepare_filename(info)
        if os.path.exists(filepath):
            return filepath
        files = os.listdir(temp_dir)
        if files:
            return os.path.join(temp_dir, files[0])
    return None

def prepare_video_content(video_path):
    """動画をGeminiに直接渡す形式に変換"""
    file_size = os.path.getsize(video_path)
    if file_size <= 15 * 1024 * 1024:
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        return types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"), None
    else:
        uploaded_file = client.files.upload(file=video_path)
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(1)
            uploaded_file = client.files.get(name=uploaded_file.name)
        return uploaded_file, uploaded_file

def analyze_video(video_file, video_url, user_context):
    video_url = (video_url or "").strip()
    user_context = (user_context or "").strip()

    if not video_file and not video_url:
        return "動画をアップロードするか、URLを入力してください。"

    uploaded_remote_file = None
    try:
        target_video_path = None
        fallback_frames = []

        with tempfile.TemporaryDirectory() as temp_dir:
            if video_url:
                try:
                    target_video_path = download_video_from_url(video_url, temp_dir)
                except Exception as dl_err:
                    yt_id = extract_youtube_id(video_url)
                    if yt_id:
                        fallback_frames = fetch_youtube_fallback_frames(yt_id)
                    elif "tiktok.com" in video_url.lower():
                        target_video_path, fallback_frames = fetch_tiktok_fallback(video_url, temp_dir)

                    if not target_video_path and not fallback_frames:
                        raise dl_err
            else:
                target_video_path = video_file

            context_instruction = (
                f"ユーザーからの状況説明・補足情報：「{user_context}」"
                if user_context
                else "ユーザーからの状況説明・補足情報：なし（メディア内容のみで判断すること）"
            )

            prompt = f"""
            あなたはAI動画鑑識およびファクトチェックの専門家です。提供されたメディアと、ユーザーからの状況説明を照らし合わせて厳格に分析してください。

            【{context_instruction}】

            【絶対厳守の判定ルール】
            1. まず「映像で誰が何をしているか」「音声で誰が何を話しているか」を客観的に事実確認すること。
            2. 項目13（常識・フェイク判定）は、ユーザーからの状況説明と映像・音声の両方を組み合わせて判断すること：
               ・ユーザーから「赤ちゃんが流暢に喋っている」「動物が話す」「〇〇の災害映像という投稿」などの状況説明がある場合、制限により画像のみ（音声なし）の分析であっても、その内容が現実の常識・物理法則・生物学に反する（またはフェイクの疑いがある）場合は、項目13を必ず「あり」と判定すること。
               ・逆にユーザーから「日本のドラマのワンシーン」「映画のVFX」などの正当な実写作品の補足がある場合は、演出や特殊効果を理由に項目13を「あり」にしないこと。
               ・ユーザーからの入力が空欄の場合は、映像・音声そのものから「乳幼児や動物が話す」「あり得ない現象」「有名人の不自然な発言」など常識外・フェイクの要素があれば「あり」と判定すること。
            3. 上記の常識外の言動やリップシンクが認められる場合、ジョークやアフレコであっても項目4（口の動き）および項目13（常識・フェイク判定）は厳格に「あり」とすること。

            余計な前置きや総括は一切不要です。必ず以下の出力形式のみを厳守してください。

            【映像と音声の事実】
            ・（何が映っていて、どんな声・音が流れているかを1〜2行で簡潔に記載）

            1. 文字化け：
            2. 表情変化：
            3. 遠近図法：
            4. おかしな口の動き：
            5. 背景の動き：
            6. AI生成マーク：
            7. 太陽と影：
            8. 瞳の反射光：
            9. 指の数：
            10. きれいすぎる：
            11. 焦点の一致：
            12. 空間のねじれ：
            13. 常識・フェイク判定：

            【引っかかった理由】
            ・（「あり」と判定した項目がある場合のみ、何が不自然か・ユーザーの補足と照らし合わせてどこが常識に反するかを簡潔に箇条書きで記載。すべて「なし」の場合は「なし」とだけ記載）
            """

            if target_video_path:
                mode_label = "【分析モード：動画・音声を直接分析】\n\n"
                media_part, uploaded_remote_file = prepare_video_content(target_video_path)
                contents = [media_part, prompt]
            else:
                mode_label = "【分析モード：画像のみ（制限により音声・動き未取得）】\n\n"
                contents = [prompt] + fallback_frames

            max_retries = 2
            for attempt in range(max_retries):
                try:
                    response = client.models.generate_content(
                        model='gemini-3.5-flash-lite',
                        contents=contents
                    )
                    return mode_label + response.text.strip()
                except Exception as api_err:
                    if "503" in str(api_err) and attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    else:
                        raise api_err

    except Exception as e:
        return f"エラーが発生しました: {str(e)}"
    finally:
        if uploaded_remote_file:
            try:
                client.files.delete(name=uploaded_remote_file.name)
            except Exception:
                pass

with gr.Blocks() as demo:
    gr.Markdown("## AI動画・フェイクチェッカー (動画直接分析 / 状況補足対応)")
    with gr.Row():
        with gr.Column():
            context_input = gr.Textbox(
                label="状況・補足メモ（任意）",
                placeholder="例：赤ちゃんが流暢に喋っている / 日本のドラマのワンシーン / 〇〇の災害という投稿"
            )
            url_input = gr.Textbox(
                label="動画URL (X / TikTok / YouTube)",
                placeholder="https://x.com/... または https://www.tiktok.com/... または https://youtu.be/..."
            )
            video_input = gr.Video(label="または動画を直接アップロード")
            submit_btn = gr.Button("分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=20)

    submit_btn.click(
        fn=analyze_video,
        inputs=[video_input, url_input, context_input],
        outputs=result_output
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
