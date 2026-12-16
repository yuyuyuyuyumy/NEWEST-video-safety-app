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
    """YouTubeの各種URL（通常・Shorts・youtu.be等）から11桁の動画IDを抽出する"""
    pattern = r'(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|\/v\/)([0-9A-Za-z_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def is_valid_video_file(file_path):
    """HTMLエラーページや破損ファイルではなく有効な動画ファイルか検証する"""
    if not file_path or not os.path.exists(file_path):
        return False
    if os.path.getsize(file_path) < 1024:
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(64)
        lower_header = header.lower()
        if b"<html" in lower_header or b"<!doctype" in lower_header or header.startswith(b"{"):
            return False
        return True
    except Exception:
        return False

def download_file_with_hard_limit(url, dest_path, max_seconds=8, max_bytes=15 * 1024 * 1024):
    """低速回線での長時間待ちを防ぐため、絶対時間とサイズ上限で強制打ち切りする"""
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    with urllib.request.urlopen(req, timeout=4) as resp, open(dest_path, "wb") as f:
        downloaded = 0
        while True:
            if time.time() - t0 > max_seconds:
                raise TimeoutError("Download hard timeout")
            chunk = resp.read(65536)
            if not chunk:
                break
            downloaded += len(chunk)
            if downloaded > max_bytes:
                raise ValueError("File too large")
            f.write(chunk)

def compress_video_by_mode(input_path, temp_dir, is_standard_scan):
    """10bitカラーや特殊コーデックによる400エラーを防ぐため、確実にGemini互換MP4へ整形する"""
    if not shutil.which("ffmpeg"):
        return input_path
    try:
        output_path = os.path.join(temp_dir, "scan_input.mp4")
        if is_standard_scan:
            # 標準スキャン：冒頭20秒・12fps・横幅480px・8bit標準形式
            cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-t", "20",
                "-r", "12",
                "-vf", "scale='min(480,iw)':-2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "28",
                "-c:a", "aac", "-b:a", "64k",
                "-movflags", "+faststart",
                output_path
            ]
        else:
            # クイックスキャン：冒頭6秒・4fps・横幅256px・8bit標準形式
            cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-t", "6",
                "-r", "4",
                "-vf", "scale='min(256,iw)':-2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "32",
                "-c:a", "aac", "-b:a", "48k",
                "-movflags", "+faststart",
                output_path
            ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=True)
        if is_valid_video_file(output_path):
            return output_path
    except Exception:
        pass
    return input_path

def fetch_youtube_fallback_data(video_id, is_standard_scan):
    """年齢制限や限定公開などでYouTube直接解析が弾かれた場合のバックアップ取得"""
    frames = []
    meta_info = ""

    try:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(watch_url, safe='')}&format=json"
        req_meta = urllib.request.Request(oembed_url, headers={'User-Agent': BROWSER_UA})
        with urllib.request.urlopen(req_meta, timeout=3) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode('utf-8'))
                title = data.get("title", "")
                author = data.get("author_name", "")
                if title or author:
                    meta_info = f"YouTube動画タイトル：「{title}」 / 投稿者：「{author}」"
    except Exception:
        pass

    max_frames = 4 if is_standard_scan else 2
    candidates = ["maxresdefault", "hqdefault", "1", "2"]
    for name in candidates:
        if len(frames) >= max_frames:
            break
        img_url = f"https://img.youtube.com/vi/{video_id}/{name}.jpg"
        try:
            req = urllib.request.Request(img_url, headers={'User-Agent': BROWSER_UA})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    pil_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                    if pil_img.width >= 120:
                        pil_img.thumbnail((512, 512))
                        frames.append(pil_img)
        except Exception:
            continue

    return frames, meta_info

def fetch_tiktok_fast(url, temp_dir, is_standard_scan):
    """TikTokから外部APIおよびoEmbed経由で取得する"""
    meta_info = ""
    cover_link = None
    dl_limit = 9 if is_standard_scan else 5
    fallback_images = []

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
        with urllib.request.urlopen(req, timeout=4) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))

        if res_json.get("code") == 0 and isinstance(res_json.get("data"), dict):
            data = res_json["data"]
            title = data.get("title", "")
            author = (data.get("author") or {}).get("nickname", "")
            if title or author:
                meta_info = f"TikTok投稿文：「{title}」 / 投稿者：「{author}」"

            cover_link = data.get("origin_cover") or data.get("cover")
            if cover_link and cover_link.startswith("/"):
                cover_link = "https://www.tikwm.com" + cover_link

            if cover_link:
                try:
                    req_img = urllib.request.Request(cover_link, headers={"User-Agent": BROWSER_UA})
                    with urllib.request.urlopen(req_img, timeout=3) as img_resp:
                        pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                        pil_img.thumbnail((512, 512))
                        fallback_images = [pil_img]
                except Exception:
                    pass

            video_link = data.get("play") or data.get("wmplay")
            if video_link:
                if video_link.startswith("/"):
                    video_link = "https://www.tikwm.com" + video_link
                mp4_path = os.path.join(temp_dir, "tiktok_fallback.mp4")
                try:
                    download_file_with_hard_limit(video_link, mp4_path, max_seconds=dl_limit)
                    if is_valid_video_file(mp4_path):
                        return mp4_path, fallback_images, meta_info
                except Exception:
                    if os.path.exists(mp4_path):
                        os.remove(mp4_path)

            if fallback_images:
                return None, fallback_images, meta_info
    except Exception:
        pass

    try:
        target_url = url.split("?")[0]
        if "vt.tiktok.com" in url or "vm.tiktok.com" in url:
            try:
                req_head = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_head, timeout=3) as resp:
                    target_url = resp.geturl().split("?")[0]
            except Exception:
                pass

        oembed_url = f"https://www.tiktok.com/oembed?url={urllib.parse.quote(target_url, safe='')}"
        req_oembed = urllib.request.Request(oembed_url, headers={"User-Agent": BROWSER_UA})
        with urllib.request.urlopen(req_oembed, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            title = data.get("title", "")
            author = data.get("author_name", "")
            if title or author:
                meta_info = f"TikTok投稿文：「{title}」 / 投稿者：「{author}」"

            thumb_url = data.get("thumbnail_url")
            if thumb_url:
                req_img = urllib.request.Request(thumb_url, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=3) as img_resp:
                    pil_img = Image.open(io.BytesIO(img_resp.read())).convert("RGB")
                    pil_img.thumbnail((512, 512))
                    return None, [pil_img], meta_info
    except Exception:
        pass

    return None, [], meta_info

def download_video_from_url(url, temp_dir):
    """X等のURLから軽量MP4を一時保存する"""
    ydl_opts = {
        'format': 'worst[ext=mp4][height>=240]/best[ext=mp4][height<=480]/best[ext=mp4]/best',
        'outtmpl': os.path.join(temp_dir, 'video.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'socket_timeout': 4,
        'max_filesize': 15 * 1024 * 1024,
        'logger': QuietLogger(),
        'http_headers': {'User-Agent': BROWSER_UA},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filepath = ydl.prepare_filename(info)
        if is_valid_video_file(filepath):
            return filepath
        files = os.listdir(temp_dir)
        if files:
            candidate = os.path.join(temp_dir, files[0])
            if is_valid_video_file(candidate):
                return candidate
    return None

def prepare_video_content(video_path, temp_dir, is_standard_scan):
    """スキャンモードに合わせて動画をカット・整形しGeminiに渡す形式に変換"""
    fast_path = compress_video_by_mode(video_path, temp_dir, is_standard_scan)
    if not is_valid_video_file(fast_path):
        raise ValueError("動画ファイルの形式が不正または破損しています。")

    file_size = os.path.getsize(fast_path)
    if file_size <= 15 * 1024 * 1024:
        with open(fast_path, "rb") as f:
            video_bytes = f.read()
        return types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"), None
    else:
        uploaded_file = client.files.upload(file=fast_path, config={"mime_type": "video/mp4"})
        wait_start = time.time()
        while uploaded_file.state.name == "PROCESSING":
            if time.time() - wait_start > 15:
                raise TimeoutError("動画サイズが大きすぎて処理に時間がかかっています。短い動画をお試しください。")
            time.sleep(0.5)
            uploaded_file = client.files.get(name=uploaded_file.name)
        if uploaded_file.state.name == "FAILED":
            raise ValueError("サーバー側での動画デコードに失敗しました。")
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
    1. 疑わしきは「あり」と判定すること。「本人の企画動画かもしれない」「飴細工や食品サンプルのネタ動画だろう」「コスプレやモノマネかもしれない」と好意的に解釈して「なし」に倒すことは一切禁止する。
    2. 物理・生理法則に反する行為・AI ASMRの検出（項目10・項目12・項目13）：
       ・溶岩、マグマ、ガラス、宝石、金属、惑星、炎などの「人間が食べられない危険物・非食品」を平然と食べる・噛み切る・飲む映像（AI生成ASMRに多い）は、火傷や物理法則を無視したAI生成動画として必ず項目13（常識・フェイク判定）を「あり」にすること。
       ・口に入れた瞬間に物質が溶ける・形が歪む・歯や唇と不自然に融合する場合は項目12（空間のねじれ）も「あり」、質感が過剰にツヤツヤ・CG的であれば項目10（きれいすぎる）も「あり」とすること。
    3. 著名人ディープフェイクの検出（項目2・項目13）：
       ・実在の著名人・実業家・政治家・芸能人（例：堀江貴文など）に似た人物が、「奇妙なダンスを踊る」「野菜や謎の物体を持って踊る」「不自然な発言や奇行をする」映像は、AI生成または顔差し替え（ディープフェイク）として必ず項目13（常識・フェイク判定）を「あり」と判定すること。
       ・顔を動かした際に輪郭やパーツが微妙にモーフィングする・貼り付けたような違和感がある場合は項目2（表情変化）も「あり」とすること。
    4. AI動画特有の物理破綻・小道具の変形（項目9・項目12）：
       ・手に持っている物体（野菜、食べ物、道具など）の形が動いている間に微妙に歪む・溶ける・指や体にめり込む場合は、項目9（指の数）または項目12（空間のねじれ）を「あり」とすること。
       ・関節や体の動きがAI特有の無重力・ぬるぬるとした不自然な動きになっている場合も「あり」と判定すること。
    5. 常識外の言動（項目4・項目13）：
       ・赤ちゃんや動物が流暢に話す、物理法則に反する現象が起きている場合は、アフレコや演出であっても項目4および項目13を「あり」とすること。
       ・例外として、ユーザーから「日本のドラマのワンシーン」「映画のVFX」などの正当な実写作品の補足が明記されている場合のみ、演出を理由に項目13を「あり」にしないこと。

    余計な前置きや総括は一切不要です。必ず以下の出力形式のみを厳守してください。

    【映像と音声の事実】
    ・（誰が何を持ってどんな動き・行為・発言をしているかを1〜2行で客観的に記載）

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

def build_scan_config(is_standard_scan):
    """400エラーになる0指定を避け、クイック時は最小限の128、標準時は1024を設定"""
    budget = 1024 if is_standard_scan else 128
    try:
        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=budget)
        )
    except Exception:
        return None

def call_gemini(contents, is_standard_scan):
    """400エラー時のconfig解除リトライ付きでgemini-3.5-flashを呼び出す"""
    models_to_try = ['gemini-3.5-flash', 'gemini-3.5-flash-lite']
    scan_config = build_scan_config(is_standard_scan)
    last_err = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=scan_config
                )
                return response.text.strip()
            except Exception as api_err:
                last_err = api_err
                err_str = str(api_err)
                if scan_config is not None and ("400" in err_str or "INVALID_ARGUMENT" in err_str):
                    scan_config = None
                    continue
                if "503" in err_str and attempt == 0:
                    time.sleep(0.5)
                    continue
                break
    raise last_err

def format_final_output(mode_header, result_text, t_start, t_fetched, t_ready, is_standard_scan):
    """判定結果の最後にスキャン種別と3段階の経過時間を付与する"""
    t_end = time.time()
    dl_sec = round(t_fetched - t_start, 1)
    prep_sec = round(t_ready - t_fetched, 1)
    ai_sec = round(t_end - t_ready, 1)
    total_sec = round(t_end - t_start, 1)
    scan_label = "標準スキャン" if is_standard_scan else "クイックスキャン"
    time_footer = f"\n\n【処理時間（{scan_label}）】合計 {total_sec}秒（取得 {dl_sec}秒 / 圧縮・準備 {prep_sec}秒 / AI解析 {ai_sec}秒）"
    return mode_header + result_text + time_footer

def analyze_video(video_file, video_url, user_context, scan_mode):
    video_url = (video_url or "").strip()
    user_context = (user_context or "").strip()
    is_standard_scan = "標準スキャン" in (scan_mode or "")
    scan_tag = "標準スキャン" if is_standard_scan else "クイックスキャン"
    yt_end_offset = "20s" if is_standard_scan else "6s"

    if not video_file and not video_url:
        return "動画をアップロードするか、URLを入力してください。"

    uploaded_remote_file = None
    t_start = time.time()

    try:
        # 1. YouTube URLの場合：モードに応じた秒数指定でGemini APIへ直接渡す
        if video_url:
            yt_id = extract_youtube_id(video_url)
            if yt_id:
                yt_watch_url = f"https://www.youtube.com/watch?v={yt_id}"
                prompt = build_prompt(user_context, "")
                t_fetched = time.time()
                t_ready = t_fetched
                try:
                    try:
                        yt_part = types.Part(
                            file_data=types.FileData(file_uri=yt_watch_url, mime_type="video/mp4"),
                            video_metadata=types.VideoMetadata(start_offset="0s", end_offset=yt_end_offset),
                        )
                        result_text = call_gemini([yt_part, prompt], is_standard_scan)
                    except Exception:
                        yt_part = types.Part.from_uri(
                            file_uri=yt_watch_url,
                            mime_type="video/mp4",
                        )
                        result_text = call_gemini([yt_part, prompt], is_standard_scan)

                    return format_final_output(
                        f"【{scan_tag}｜YouTube動画・音声を直接分析】\n\n",
                        result_text,
                        t_start,
                        t_fetched,
                        t_ready,
                        is_standard_scan
                    )
                except Exception:
                    fallback_frames, extra_meta_info = fetch_youtube_fallback_data(yt_id, is_standard_scan)
                    if not fallback_frames:
                        return "YouTube動画を取得できませんでした（非公開・年齢制限・削除済みの可能性があります）。"
                    t_fetched = time.time()
                    t_ready = t_fetched
                    prompt = build_prompt(user_context, extra_meta_info)
                    result_text = call_gemini([prompt] + fallback_frames, is_standard_scan)
                    return format_final_output(
                        f"【{scan_tag}｜画像＋タイトル分析（制限動画のため音声未取得）】\n\n",
                        result_text,
                        t_start,
                        t_fetched,
                        t_ready,
                        is_standard_scan
                    )

        # 2. TikTok / X / 直接アップロード動画の場合
        target_video_path = None
        fallback_frames = []
        extra_meta_info = ""

        with tempfile.TemporaryDirectory() as temp_dir:
            if video_url:
                if "tiktok.com" in video_url.lower():
                    target_video_path, fallback_frames, extra_meta_info = fetch_tiktok_fast(video_url, temp_dir, is_standard_scan)
                    if not target_video_path and not fallback_frames:
                        return (
                            "TikTokから動画を取得できませんでした（削除・非公開・アクセス制限）。\n"
                            "端末に動画を保存したうえで、下の「動画を直接アップロード」から分析してください。"
                        )
                else:
                    target_video_path = download_video_from_url(video_url, temp_dir)
            else:
                target_video_path = video_file

            t_fetched = time.time()
            prompt = build_prompt(user_context, extra_meta_info)

            if target_video_path:
                try:
                    media_part, uploaded_remote_file = prepare_video_content(target_video_path, temp_dir, is_standard_scan)
                    t_ready = time.time()
                    result_text = call_gemini([media_part, prompt], is_standard_scan)
                    return format_final_output(
                        f"【{scan_tag}｜動画・音声を直接分析】\n\n",
                        result_text,
                        t_start,
                        t_fetched,
                        t_ready,
                        is_standard_scan
                    )
                except Exception as vid_err:
                    # 動画のコーデック破損等で400が出た場合、カバー画像があれば自動で画像分析へ逃がす
                    if fallback_frames:
                        t_ready = time.time()
                        result_text = call_gemini([prompt] + fallback_frames, is_standard_scan)
                        return format_final_output(
                            f"【{scan_tag}｜画像＋投稿文分析（動画データ破損のため静止画で代替）】\n\n",
                            result_text,
                            t_start,
                            t_fetched,
                            t_ready,
                            is_standard_scan
                        )
                    raise vid_err
            else:
                t_ready = t_fetched
                result_text = call_gemini([prompt] + fallback_frames, is_standard_scan)
                return format_final_output(
                    f"【{scan_tag}｜画像＋投稿文分析（制限により音声・動き未取得）】\n\n",
                    result_text,
                    t_start,
                    t_fetched,
                    t_ready,
                    is_standard_scan
                )

    except Exception as e:
        return f"エラーが発生しました: {str(e)}"
    finally:
        if uploaded_remote_file:
            try:
                client.files.delete(name=uploaded_remote_file.name)
            except Exception:
                pass

with gr.Blocks() as demo:
    gr.Markdown("## AI動画・フェイクチェッカー")
    with gr.Row():
        with gr.Column():
            scan_mode_input = gr.Radio(
                choices=[
                    "クイックスキャン（高速・冒頭6秒を軽量チェック）",
                    "標準スキャン（精密・冒頭20秒を高精細に徹底検証）"
                ],
                value="クイックスキャン（高速・冒頭6秒を軽量チェック）",
                label="スキャンモード"
            )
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
            result_output = gr.Textbox(label="判定結果", lines=22)

    submit_btn.click(
        fn=analyze_video,
        inputs=[video_input, url_input, context_input, scan_mode_input],
        outputs=result_output
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
