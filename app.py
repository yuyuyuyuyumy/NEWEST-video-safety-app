import os
import re
import io
import json
import time
import shutil
import subprocess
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

class QuietLogger:
    """yt-dlpのエラーログ出力を抑制する"""
    def debug(self, msg):
        pass
    def warning(self, msg):
        pass
    def error(self, msg):
        pass

def extract_youtube_id(url):
    """YouTubeの各種URLから11桁の動画IDを抽出する"""
    pattern = r'(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|\/v\/)([0-9A-Za-z_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def compress_video_for_fast_analysis(input_path, temp_dir):
    """【高速化②】ffmpegが使える場合、冒頭12秒・軽量サイズに高速圧縮して転送と解析を短縮する"""
    if not shutil.which("ffmpeg"):
        return input_path
    try:
        if os.path.getsize(input_path) <= 1.5 * 1024 * 1024:
            return input_path

        output_path = os.path.join(temp_dir, "fast_input.mp4")
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-t", "12",
            "-vf", "scale='min(480,iw)':-2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
            "-c:a", "aac", "-b:a", "64k",
            output_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8, check=True)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return output_path
    except Exception:
        pass
    return input_path

def fetch_youtube_fallback_data(video_id):
    """年齢制限や限定公開などでYouTube直接解析が弾かれた場合のバックアップ取得"""
    frames = []
    meta_info = ""

    try:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(watch_url, safe='')}&format=json"
        req_meta = urllib.request.Request(oembed_url, headers={'User-Agent': BROWSER_UA})
        with urllib.request.urlopen(req_meta, timeout=4) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                title = data.get("title", "")
                author = data.get("author_name", "")
                if title or author:
                    meta_info = f"YouTube動画タイトル：「{title}」 / 投稿者：「{author}」"
    except Exception:
        pass

    candidates = ["maxresdefault", "hqdefault", "1", "2"]
    for name in candidates:
        if len(frames) >= 3:
            break
        img_url = f"https://img.youtube.com/vi/{video_id}/{name}.jpg"
        try:
            req = urllib.request.Request(img_url, headers={'User-Agent': BROWSER_UA})
            with urllib.request.urlopen(req, timeout=4) as resp:
                if resp.status == 200:
                    pil_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                    if pil_img.width >= 120:
                        pil_img.thumbnail((512, 512))
                        frames.append(pil_img)
        except Exception:
            continue

    return frames, meta_info

def fetch_tiktok_fallback(url, temp_dir):
    """【高速化③】TikTokから外部APIおよびoEmbed経由で優先取得する"""
    meta_info = ""

    try:
        post_data = urllib.parse.urlencode({"url": url, "hd": 0}).encode("utf-8")
        req = urllib.request.Request(
            "https://www.tikwm.com/api/",
            data=post_data,
            headers={
                "User-Agent": BROWSER_UA,
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))

        if res_json.get("code") == 0 and isinstance(res_json.get("data"), dict):
            data = res_json["data"]
            title = data.get("title", "")
            author = (data.get("author") or {}).get("nickname", "")
            if title or author:
                meta_info = f"TikTok投稿文：「{title}」 / 投稿者：「{author}」"

            video_link = data.get("play") or data.get("wmplay")
            if video_link:
                if video_link.startswith("/"):
                    video_link = "https://www.tikwm.com" + video_link
                mp4_path = os.path.join(temp_dir, "tiktok_fallback.mp4")
                req_vid = urllib.request.Request(video_link, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_vid, timeout=10) as vid_resp, open(mp4_path, "wb") as f:
                    f.write(vid_resp.read())
                if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
                    return mp4_path, [], meta_info

            cover_link = data.get("origin_cover") or data.get("cover")
            if cover_link:
                if cover_link.startswith("/"):
                    cover_link = "https://www.tikwm.com" + cover_link
                req_img = urllib.request.Request(cover_link, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=6) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    return None, [pil_img], meta_info
    except Exception:
        pass

    try:
        target_url = url.split("?")[0]
        if "vt.tiktok.com" in url or "vm.tiktok.com" in url:
            try:
                req_head = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_head, timeout=4) as resp:
                    target_url = resp.geturl().split("?")[0]
            except Exception:
                pass

        oembed_url = f"https://www.tiktok.com/oembed?url={urllib.parse.quote(target_url, safe='')}"
        req_oembed = urllib.request.Request(oembed_url, headers={"User-Agent": BROWSER_UA})
        with urllib.request.urlopen(req_oembed, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            title = data.get("title", "")
            author = data.get("author_name", "")
            if title or author:
                meta_info = f"TikTok投稿文：「{title}」 / 投稿者：「{author}」"

            thumb_url = data.get("thumbnail_url")
            if thumb_url:
                req_img = urllib.request.Request(thumb_url, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=5) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    return None, [pil_img], meta_info
    except Exception:
        pass

    return None, [], meta_info

def download_video_from_url(url, temp_dir):
    """X / TikTok 等のURLから軽量MP4を一時保存する"""
    ydl_opts = {
        'format': 'worst[ext=mp4][height>=240]/best[ext=mp4][height<=480]/best[ext=mp4]/best',
        'outtmpl': os.path.join(temp_dir, 'video.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'socket_timeout': 5,
        'logger': QuietLogger(),
        'http_headers': {'User-Agent': BROWSER_UA},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filepath = ydl.prepare_filename(info)
        if os.path.exists(filepath):
            return filepath
        files = os.listdir(temp_dir)
        if files:
            return os.path.join(temp_dir, files[0])
    return None

def prepare_video_content(video_path, temp_dir):
    """動画を圧縮したうえでGeminiに直接渡す形式に変換"""
    fast_path = compress_video_for_fast_analysis(video_path, temp_dir)
    file_size = os.path.getsize(fast_path)
    if file_size <= 15 * 1024 * 1024:
        with open(fast_path, "rb") as f:
            video_bytes = f.read()
        return types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"), None
    else:
        uploaded_file = client.files.upload(file=fast_path)
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(0.5)
            uploaded_file = client.files.get(name=uploaded_file.name)
        return uploaded_file, uploaded_file

def build_prompt(user_context, extra_meta_info):
    """補足情報とメタデータを組み込んだ厳格な鑑定プロンプトを作成する"""
    context_parts = []
    if user_context:
        context_parts.append(f"ユーザーからの状況説明・補足情報：「{user_context}」")
    if extra_meta_info:
        context_parts.append(extra_meta_info)

    context_instruction = (
        "\n".join(context_parts)
        if context_parts
        else "ユーザーからの状況説明・補足情報：なし（メディア内容のみで厳格に判断すること）"
    )

    return f"""
    あなたはAI動画鑑識およびディープフェイク検出の専門家です。提供されたメディアをフレーム単位の動き・物理法則・人物の妥当性の観点から極めて厳格に分析してください。

    【補足情報】
    {context_instruction}

    【絶対厳守の判定ルール（甘口判定・見逃し厳禁）】
    1. 疑わしきは「あり」と判定すること。「本人の企画動画かもしれない」「コスプレやモノマネかもしれない」「ジョーク動画だろう」と好意的に解釈して「なし」に倒すことは一切禁止する。
    2. 著名人ディープフェイクの検出（項目2・項目13）：
       ・実在の著名人・実業家・政治家・芸能人（例：堀江貴文など）に似た人物が、「奇妙なダンスを踊る」「野菜や謎の物体を持って踊る」「不自然な発言や奇行をする」映像は、AI生成または顔差し替え（ディープフェイク）として必ず項目13（常識・フェイク判定）を「あり」と判定すること。
       ・顔を動かした際に輪郭やパーツが微妙にモーフィングする・貼り付けたような違和感がある場合は項目2（表情変化）も「あり」とすること。
    3. AI動画特有の物理破綻・小道具の変形（項目9・項目12）：
       ・手に持っている物体（野菜、食べ物、道具など）の形が動いている間に微妙に歪む・溶ける・指や体にめり込む場合は、項目9（指の数）または項目12（空間のねじれ）を「あり」とすること。
       ・関節や体の動きがAI特有の無重力・ぬるぬるとした不自然な動きになっている場合も「あり」と判定すること。
    4. 常識外の言動（項目4・項目13）：
       ・赤ちゃんや動物が流暢に話す、物理法則に反する現象が起きている場合は、アフレコや演出であっても項目4および項目13を「あり」とすること。
       ・例外として、ユーザーから「日本のドラマのワンシーン」「映画のVFX」などの正当な実写作品の補足が明記されている場合のみ、演出を理由に項目13を「あり」にしないこと。

    余計な前置きや総括は一切不要です。必ず以下の出力形式のみを厳守してください。

    【映像と音声の事実】
    ・（誰が何を持ってどんな動き・発言をしているかを1〜2行で客観的に記載）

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
    ・（「あり」と判定した項目がある場合のみ、AI特有のどの違和感・物理破綻・ディープフェイク要素に引っかかったかを簡潔に箇条書きで記載。すべて「なし」の場合は「なし」とだけ記載）
    """

def build_low_res_config():
    """【高速化①】低解像度動画スキャンのみを有効にし、思考時間制限はかけない"""
    try:
        return types.GenerateContentConfig(
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW
        )
    except Exception:
        return None

def call_gemini(contents):
    """低解像度スキャン設定でgemini-3.5-flashを呼び出す"""
    models_to_try = ['gemini-3.5-flash', 'gemini-3.5-flash-lite']
    low_res_config = build_low_res_config()
    last_err = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=low_res_config
                )
                return response.text.strip()
            except Exception as api_err:
                last_err = api_err
                if "config" in str(api_err).lower() or "resolution" in str(api_err).lower():
                    low_res_config = None
                    continue
                if "503" in str(api_err) and attempt == 0:
                    time.sleep(0.5)
                    continue
                break
    raise last_err

def analyze_video(video_file, video_url, user_context):
    video_url = (video_url or "").strip()
    user_context = (user_context or "").strip()

    if not video_file and not video_url:
        return "動画をアップロードするか、URLを入力してください。"

    uploaded_remote_file = None
    try:
        # 1. YouTube URLの場合：Gemini APIへ直接渡す
        if video_url:
            yt_id = extract_youtube_id(video_url)
            if yt_id:
                yt_watch_url = f"https://www.youtube.com/watch?v={yt_id}"
                prompt = build_prompt(user_context, "")
                try:
                    yt_part = types.Part.from_uri(
                        file_uri=yt_watch_url,
                        mime_type="video/mp4",
                    )
                    result_text = call_gemini([yt_part, prompt])
                    return "【分析モード：YouTube動画・音声を直接分析】\n\n" + result_text
                except Exception:
                    fallback_frames, extra_meta_info = fetch_youtube_fallback_data(yt_id)
                    if not fallback_frames:
                        return "YouTube動画を取得できませんでした（非公開・年齢制限・削除済みの可能性があります）。"
                    prompt = build_prompt(user_context, extra_meta_info)
                    result_text = call_gemini([prompt] + fallback_frames)
                    return "【分析モード：画像＋タイトル分析（制限動画のため音声未取得）】\n\n" + result_text

        # 2. TikTok / X / 直接アップロード動画の場合
        target_video_path = None
        fallback_frames = []
        extra_meta_info = ""

        with tempfile.TemporaryDirectory() as temp_dir:
            if video_url:
                is_tiktok = "tiktok.com" in video_url.lower()
                if is_tiktok:
                    # 【高速化③】TikTokは最初からAPIルートを優先してタイムアウト待ちをなくす
                    target_video_path, fallback_frames, extra_meta_info = fetch_tiktok_fallback(video_url, temp_dir)
                    if not target_video_path and not fallback_frames:
                        try:
                            target_video_path = download_video_from_url(video_url, temp_dir)
                        except Exception:
                            return (
                                "TikTokから動画を取得できませんでした（削除・非公開・アクセス制限）。\n"
                                "端末に動画を保存したうえで、下の「動画を直接アップロード」から分析してください。"
                            )
                else:
                    target_video_path = download_video_from_url(video_url, temp_dir)
            else:
                target_video_path = video_file

            prompt = build_prompt(user_context, extra_meta_info)

            if target_video_path:
                mode_label = "【分析モード：動画・音声を直接分析】\n\n"
                media_part, uploaded_remote_file = prepare_video_content(target_video_path, temp_dir)
                result_text = call_gemini([media_part, prompt])
            else:
                mode_label = "【分析モード：画像＋投稿文分析（制限により音声・動き未取得）】\n\n"
                result_text = call_gemini([prompt] + fallback_frames)

            return mode_label + result_text

    except Exception as e:
        return f"エラーが発生しました: {str(e)}"
    finally:
        if uploaded_remote_file:
            try:
                client.files.delete(name=uploaded_remote_file.name)
            except Exception:
                pass

with gr.Blocks() as demo:
    gr.Markdown("## AI動画・フェイクチェッカー (高速Direct解析 / 状況補足対応)")
    with gr.Row():
        with gr.Column():
            context_input = gr.Textbox(
                label="状況・補足メモ（任意）",
                placeholder="例：赤ちゃんが流暢に喋っている / 日本のドラマのワンシーン / 〇〇の災害という投稿"
            )
            url_input = gr.Textbox(
                label="動画URL (YouTube / X / TikTok)",
                placeholder="https://youtu.be/... または https://x.com/... または https://www.tiktok.com/..."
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
