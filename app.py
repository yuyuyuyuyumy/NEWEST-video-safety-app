import os
import re
import io
import json
import time
import tempfile
import urllib.request
import urllib.parse
import cv2
import gradio as gr
import yt_dlp
from google import genai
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
    """YouTubeのボット制限時に、動画内シーンのフレーム画像を直接取得する"""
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

def fetch_tiktok_fallback_frames(url, temp_dir):
    """TikTokの地域制限(10231)やレート制限時に、外部API経由で動画本体または画像を取得する"""
    frames = []

    # 1. 外部中継API経由で動画MP4（またはカバー画像）を取得して3フレーム抽出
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
                frames = extract_frames(mp4_path)
                if frames:
                    return frames

            # 動画ダウンロードが失敗した場合でもカバー画像があれば取得
            cover_link = data.get("origin_cover") or data.get("cover")
            if cover_link:
                if cover_link.startswith("/"):
                    cover_link = "https://www.tikwm.com" + cover_link
                req_img = urllib.request.Request(cover_link, headers={'User-Agent': BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=8) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    return [pil_img]
    except Exception:
        pass

    # 2. バックアップ：TikTok公式oEmbed APIからサムネイルを取得
    try:
        target_url = url
        if "vt.tiktok.com" in url or "vm.tiktok.com" in url:
            try:
                req_head = urllib.request.Request(url, headers={'User-Agent': BROWSER_UA})
                with urllib.request.urlopen(req_head, timeout=5) as resp:
                    target_url = resp.geturl()
            except Exception:
                pass

        oembed_url = f"https://www.tiktok.com/oembed?url={urllib.parse.quote(target_url, safe='')}"
        req_oembed = urllib.request.Request(oembed_url, headers={'User-Agent': BROWSER_UA})
        with urllib.request.urlopen(req_oembed, timeout=8) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            thumb_url = data.get("thumbnail_url")
            if thumb_url:
                req_img = urllib.request.Request(thumb_url, headers={'User-Agent': BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=8) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    frames.append(pil_img)
    except Exception:
        pass

    return frames

def download_video_from_url(url, temp_dir):
    """X / TikTok / YouTube のURLから動画を軽量MP4で一時保存する"""
    ydl_opts = {
        'format': 'best[ext=mp4][height<=720]/best[ext=mp4]/best',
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

def extract_frames(video_path):
    """動画ファイルから近接2枚(25%, 30%)と後半(70%)の計3枚を抽出"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    
    if total_frames > 0:
        ratios = [0.25, 0.30, 0.70]
        for r in ratios:
            target_frame = int(total_frames * r)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                pil_img.thumbnail((512, 512))
                frames.append(pil_img)
    else:
        count = 0
        while len(frames) < 3 and count < 90:
            ret, frame = cap.read()
            if not ret:
                break
            if count in (10, 15, 45):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                pil_img.thumbnail((512, 512))
                frames.append(pil_img)
            count += 1
            
    cap.release()
    return frames

def analyze_video(video_file, video_url):
    video_url = (video_url or "").strip()
    if not video_file and not video_url:
        return "動画をアップロードするか、URLを入力してください。"
        
    try:
        frames = []
        if video_url:
            with tempfile.TemporaryDirectory() as temp_dir:
                try:
                    downloaded_path = download_video_from_url(video_url, temp_dir)
                    if downloaded_path:
                        frames = extract_frames(downloaded_path)
                except Exception as dl_err:
                    yt_id = extract_youtube_id(video_url)
                    if yt_id:
                        frames = fetch_youtube_fallback_frames(yt_id)
                    elif "tiktok.com" in video_url.lower():
                        frames = fetch_tiktok_fallback_frames(video_url, temp_dir)

                    if not frames:
                        raise dl_err
        else:
            frames = extract_frames(video_file)

        if not frames:
            return "動画から画像を抽出できませんでした。"

        prompt = """
        あなたはAI動画鑑識の専門家です。提供されたフレーム画像を分析し、以下の12項目について生成AIやディープフェイク特有の異変がある場合は「あり」、ない場合は「なし」と判定してください。

        【判定基準】
        ・単なる映画やドラマの色調補正・照明演出・カメラのボケ味は「なし」とする。
        ・AI生成特有の破綻や違和感（文字化け、不自然な表情変化・口の動き・背景の動き、画面端のAI生成マーク、太陽と影の矛盾、瞳の反射光の不自然さ、指の本数異常、過度な肌の平滑さ、焦点の不一致、空間のねじれ）が少しでも確認できる場合は「あり」と判定する。

        理由・解説・総括は一切不要です。以下の形式通りに「あり」または「なし」のみを出力してください。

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
        """
        
        contents = [prompt] + frames
        
        max_retries = 2
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite', 
                    contents=contents
                )
                return response.text.strip()
            except Exception as api_err:
                if "503" in str(api_err) and attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                else:
                    raise api_err
        
    except Exception as e:
        return f"エラーが発生しました: {str(e)}"

with gr.Blocks() as demo:
    gr.Markdown("## AI動画チェッカー (12項目判定 / URL対応)")
    with gr.Row():
        with gr.Column():
            url_input = gr.Textbox(
                label="動画URL (X / TikTok / YouTube)",
                placeholder="https://x.com/... または https://www.tiktok.com/... または https://youtu.be/..."
            )
            video_input = gr.Video(label="または動画を直接アップロード")
            submit_btn = gr.Button("分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=14)
            
    submit_btn.click(fn=analyze_video, inputs=[video_input, url_input], outputs=result_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
