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

try:
    import c2pa
    C2PA_AVAILABLE = True
except Exception:
    c2pa = None
    C2PA_AVAILABLE = False

# 1. Gemini APIクライアントの初期化
client = genai.Client()

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Geminiへインライン送信する上限（Base64膨張を考慮し10MB以内に抑える）
INLINE_MAX_BYTES = 10 * 1024 * 1024

C2PA_AI_SOURCE_TYPES = {
    "trainedAlgorithmicMedia": "AI生成（学習済みアルゴリズムによるメディア）",
    "compositeWithTrainedAlgorithmicMedia": "AI編集・合成（一部にAI生成素材を含む）",
    "compositeSynthetic": "合成メディア（CG・合成等を含む）",
    "trainedAlgorithmicData": "AI生成データ",
}

C2PA_CAPTURE_SOURCE_TYPES = {
    "digitalCapture": "デジタル撮影（カメラ等）",
    "computationalCapture": "コンピュテーショナル撮影（端末の合成撮影等）",
    "negativeFilm": "フィルム撮影（ネガ）",
    "positiveFilm": "フィルム撮影（ポジ）",
}


class QuietLogger:
    """yt-dlpのエラーログ出力を抑制する"""
    def debug(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


def build_c2pa_context():
    """外部通信を無効化した安全なC2PA検証コンテキストを作成する"""
    if not C2PA_AVAILABLE or not hasattr(c2pa, "Context"):
        return None
    try:
        return c2pa.Context.from_dict({
            "verify": {
                "verify_after_reading": True,
                "remote_manifest_fetch": False,
                "ocsp_fetch": False,
            }
        })
    except Exception:
        return None


C2PA_CONTEXT = build_c2pa_context()


def extract_youtube_id(url):
    """YouTubeの各種URLから11桁の動画IDを抽出する"""
    pattern = r'(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|\/v\/)([0-9A-Za-z_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None


def is_probably_html(file_path):
    """ダウンロード先が制限画面などのHTML/XMLエラーページでないか判定する"""
    try:
        with open(file_path, "rb") as f:
            head = f.read(512).lstrip().lower()
        return head.startswith((b"<html", b"<!doctype", b"<?xml", b"<head"))
    except Exception:
        return True


def probe_video_info(file_path):
    """ffprobeで動画の尺・解像度・コーデック・音声有無を取得する"""
    info = {
        "valid": False,
        "duration": None,
        "width": None,
        "height": None,
        "has_video": False,
        "has_audio": None,
        "codec_name": None,
        "pix_fmt": None,
        "size_bytes": 0,
    }
    try:
        info["size_bytes"] = os.path.getsize(file_path)
    except Exception:
        return info

    if info["size_bytes"] < 1024 or is_probably_html(file_path):
        return info

    if not shutil.which("ffprobe"):
        info["valid"] = True
        return info

    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            file_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        if res.returncode != 0 or not res.stdout.strip():
            return info

        data = json.loads(res.stdout)
        streams = data.get("streams") or []
        fmt = data.get("format") or {}

        has_video = False
        has_audio = False
        for st in streams:
            ctype = st.get("codec_type")
            if ctype == "video" and not has_video:
                has_video = True
                info["width"] = st.get("width")
                info["height"] = st.get("height")
                info["codec_name"] = st.get("codec_name")
                info["pix_fmt"] = st.get("pix_fmt")
                if st.get("duration"):
                    try:
                        info["duration"] = float(st["duration"])
                    except Exception:
                        pass
            elif ctype == "audio":
                has_audio = True

        if info["duration"] is None and fmt.get("duration"):
            try:
                info["duration"] = float(fmt["duration"])
            except Exception:
                pass

        info["has_video"] = has_video
        info["has_audio"] = has_audio
        info["valid"] = has_video
    except Exception:
        info["valid"] = False
    return info


def extract_c2pa_source_types(active_manifest):
    """active_manifestのc2pa.actions系アサーションからdigitalSourceTypeを抽出する"""
    found = []
    for assertion in (active_manifest.get("assertions") or []):
        label = str(assertion.get("label") or "")
        if not label.startswith("c2pa.actions"):
            continue
        data = assertion.get("data")
        if not isinstance(data, dict):
            continue
        for action in (data.get("actions") or []):
            if not isinstance(action, dict):
                continue
            dst = action.get("digitalSourceType")
            if dst:
                key = str(dst).rstrip("/").rsplit("/", 1)[-1]
                if key and key not in found:
                    found.append(key)
    return found


def extract_c2pa_generator(active_manifest):
    """生成ツール・ソフト名を抽出する"""
    cg_info = active_manifest.get("claim_generator_info")
    if isinstance(cg_info, dict):
        cg_info = [cg_info]
    if isinstance(cg_info, list) and cg_info:
        names = []
        for entry in cg_info:
            if isinstance(entry, dict) and entry.get("name"):
                ver = entry.get("version")
                names.append(f"{entry['name']} {ver}".strip() if ver else str(entry["name"]))
        if names:
            return " / ".join(names)
    cg = active_manifest.get("claim_generator")
    return str(cg) if cg else "不明"


def collect_c2pa_failure_codes(store):
    """validation_resultsおよびvalidation_statusから失敗コードを抽出する"""
    codes = []
    vr = store.get("validation_results")
    if isinstance(vr, dict):
        am = vr.get("activeManifest") or {}
        if isinstance(am, dict):
            for item in (am.get("failure") or []):
                if isinstance(item, dict) and item.get("code"):
                    code = str(item["code"])
                    if code not in codes:
                        codes.append(code)
    for item in (store.get("validation_status") or []):
        if isinstance(item, dict) and item.get("code"):
            code = str(item["code"])
            if code not in codes:
                codes.append(code)
    return codes


def inspect_c2pa(file_path, from_sns_url=False):
    """元ファイル（圧縮・トリミング前）からC2PAマニフェストを読み取る"""
    if not C2PA_AVAILABLE:
        return "【C2PA（来歴・電子署名）検証】\n・判定：未実行（c2pa-pythonが未インストールです）"

    if not file_path or not os.path.exists(file_path) or is_probably_html(file_path):
        return "【C2PA（来歴・電子署名）検証】\n・判定：未実行（有効なファイルがありません）"

    reader = None
    try:
        kwargs = {"context": C2PA_CONTEXT} if C2PA_CONTEXT is not None else {}
        if hasattr(c2pa.Reader, "try_create"):
            reader = c2pa.Reader.try_create(file_path, **kwargs)
            if reader is None:
                note = "（SNS経由の取得では再圧縮によりC2PAが削除されていることが一般的です）" if from_sns_url else "（SNS転送や再保存で署名が消去される場合があるため、署名なし＝実写の証明にはなりません）"
                return f"【C2PA（来歴・電子署名）検証】\n・判定：署名なし（ManifestNotFound）\n・補足：{note}"
        else:
            reader = c2pa.Reader(file_path, **kwargs)

        with reader:
            store = json.loads(reader.json())
    except Exception as err:
        err_name = type(err).__name__
        err_msg = str(err)
        err_lower = err_msg.lower()
        if "manifestnotfound" in err_name.lower() or "manifestnotfound" in err_lower or "no jumbf" in err_lower:
            note = "（SNS経由の取得では再圧縮によりC2PAが削除されていることが一般的です）" if from_sns_url else "（SNS転送や再保存で署名が消去される場合があるため、署名なし＝実写の証明にはなりません）"
            return f"【C2PA（来歴・電子署名）検証】\n・判定：署名なし（ManifestNotFound）\n・補足：{note}"
        if "notsupported" in err_name.lower() or "unsupported" in err_lower:
            return f"【C2PA（来歴・電子署名）検証】\n・判定：非対応コンテナ形式（{err_name}）\n・補足：動画形式の都合によりC2PAを読み取れませんでしたが、AI映像解析を続行します。"
        return f"【C2PA（来歴・電子署名）検証】\n・判定：読み取りエラー（{err_name}）\n・詳細：{err_msg[:180]}"

    active_label = store.get("active_manifest")
    manifests = store.get("manifests") or {}
    active_manifest = manifests.get(active_label) or {}
    validation_state = str(store.get("validation_state") or "不明")
    state_lower = validation_state.lower()
    failure_codes = collect_c2pa_failure_codes(store)

    has_tamper_error = any(
        any(k in c.lower() for k in ("mismatch", "invalid", "corrupt", "missing"))
        for c in failure_codes
    )
    only_untrusted = bool(failure_codes) and all("untrusted" in c.lower() for c in failure_codes)

    if state_lower == "trusted":
        state_desc = "Trusted（署名・信頼リストともに有効）"
    elif state_lower == "valid":
        state_desc = "Valid（署名・ハッシュ整合性OK）"
    elif only_untrusted and not has_tamper_error:
        state_desc = f"{validation_state}（改ざんエラーなし・発行元証明書の信頼アンカー未登録）"
    elif has_tamper_error:
        state_desc = f"{validation_state}（ハッシュ不一致または破損エラーあり）"
    else:
        state_desc = validation_state

    source_types = extract_c2pa_source_types(active_manifest)
    ai_hits = [C2PA_AI_SOURCE_TYPES[s] for s in source_types if s in C2PA_AI_SOURCE_TYPES]
    cap_hits = [C2PA_CAPTURE_SOURCE_TYPES[s] for s in source_types if s in C2PA_CAPTURE_SOURCE_TYPES]

    if ai_hits:
        if has_tamper_error:
            headline = "AI生成・編集の申告あり（ただし整合性エラーを検出）"
        else:
            headline = "AI生成・編集の申告あり"
    elif cap_hits:
        if state_lower in ("trusted", "valid"):
            headline = "カメラ撮影等の申告あり（署名有効）"
        else:
            headline = "カメラ撮影等の申告あり（証明書の信頼検証は未完了）"
    else:
        headline = "署名あり（AI生成/撮影を示すdigitalSourceType記載なし）"

    generator = extract_c2pa_generator(active_manifest)
    sig_info = active_manifest.get("signature_info") or {}
    issuer = sig_info.get("issuer") or "不明"
    sign_time = sig_info.get("time") or "記載なし"

    lines = [
        "【C2PA（来歴・電子署名）検証】",
        f"・判定：{headline}",
        f"・検証状態：{state_desc}",
        f"・作成/編集ツール：{generator}",
        f"・署名発行元：{issuer} / 署名時刻：{sign_time}",
    ]
    if source_types:
        lines.append(f"・digitalSourceType：{', '.join(source_types)}")
    if failure_codes:
        lines.append(f"・検証コード：{', '.join(failure_codes[:5])}")
    return "\n".join(lines)


def download_file_with_hard_limit(url, dest_path, max_seconds=8, max_bytes=20 * 1024 * 1024):
    """低速回線での長時間待ちを防ぐため、絶対時間とサイズ上限で打ち切る"""
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    with urllib.request.urlopen(req, timeout=4) as resp, open(dest_path, "wb") as f:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise ValueError("Received HTML instead of video")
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


def resolve_trim_window(duration, target_dur, trim_strategy, custom_start_sec):
    """元動画の長さとユーザー選択に応じて開始秒数・切り出し尺を決める"""
    if duration is None or duration <= 0 or duration <= target_dur:
        return 0.0, target_dur

    strategy = trim_strategy or ""
    if "中盤" in strategy:
        start_sec = max(0.0, (duration - target_dur) / 2.0)
    elif "指定" in strategy:
        try:
            requested = max(0.0, float(custom_start_sec or 0))
        except Exception:
            requested = 0.0
        start_sec = min(requested, max(0.0, duration - 1.0))
    else:
        start_sec = 0.0

    clip_dur = min(target_dur, max(1.0, duration - start_sec))
    return round(start_sec, 2), round(clip_dur, 2)


def run_ffmpeg_encode(input_path, output_path, start_sec, clip_dur, max_width, fps, crf, audio_bitrate, has_audio, timeout_sec):
    """入力シーク(-ssを-iの前)と8bit標準MP4(yuv420p+faststart)で高速変換する"""
    cmd = ["ffmpeg", "-y"]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.2f}"]
    cmd += [
        "-i", input_path,
        "-t", f"{clip_dur:.2f}",
        "-r", str(fps),
        "-vf", f"scale='min({max_width},iw)':-2",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-movflags", "+faststart",
    ]
    if has_audio is False:
        cmd += ["-an"]
    else:
        cmd += ["-c:a", "aac", "-b:a", audio_bitrate, "-ac", "1"]
    cmd += [output_path]

    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout_sec,
        check=True,
    )
    return os.path.exists(output_path) and os.path.getsize(output_path) > 1024


def extract_emergency_frames(input_path, start_sec, clip_dur, temp_dir, num_frames=4):
    """動画圧縮が失敗・超過した場合に指定区間から軽量フレーム画像を抽出する"""
    if not shutil.which("ffmpeg"):
        return []
    frames = []
    span = max(1.0, clip_dur)
    ratios = [0.1, 0.35, 0.6, 0.85][:num_frames]
    for idx, r in enumerate(ratios):
        ts = max(0.0, start_sec + span * r)
        out_jpg = os.path.join(temp_dir, f"emergency_frame_{idx}.jpg")
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{ts:.2f}",
            "-i", input_path,
            "-frames:v", "1",
            "-vf", "scale='min(512,iw)':-2",
            "-q:v", "4",
            out_jpg,
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=6, check=True)
            if os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 0:
                with Image.open(out_jpg) as img:
                    frames.append(img.convert("RGB").copy())
        except Exception:
            continue
    return frames


def format_mb(num_bytes):
    return f"{num_bytes / (1024 * 1024):.2f}MB"


def prepare_video_content(video_path, temp_dir, is_standard_scan, trim_strategy, custom_start_sec):
    """動画をスマートにトリミング・圧縮し、Geminiへ渡すデータ配列と処理メモを返す"""
    probe = probe_video_info(video_path)
    if not probe["valid"]:
        raise ValueError("有効な動画ファイルとして読み取れませんでした。")

    target_dur = 20.0 if is_standard_scan else 6.0
    orig_size = probe["size_bytes"]
    orig_dur = probe["duration"]
    start_sec, clip_dur = resolve_trim_window(orig_dur, target_dur, trim_strategy, custom_start_sec)
    dur_label = f"{orig_dur:.1f}秒" if orig_dur else "長さ不明"

    if not shutil.which("ffmpeg"):
        if orig_size <= INLINE_MAX_BYTES:
            with open(video_path, "rb") as f:
                data = f.read()
            note = f"元動画 {dur_label} / {format_mb(orig_size)}（ffmpeg未導入のため無変換送信）"
            return [types.Part.from_bytes(data=data, mime_type="video/mp4")], False, note, start_sec, clip_dur
        raise RuntimeError("ffmpegが見つからないため大容量動画をトリミングできません。")

    # 第1段階：モードに応じた標準トリミング・圧縮（必ずyuv420p+faststart）
    stage1_path = os.path.join(temp_dir, "scan_stage1.mp4")
    if is_standard_scan:
        s1_params = dict(max_width=480, fps=10, crf=27, audio_bitrate="64k", timeout_sec=25)
    else:
        s1_params = dict(max_width=256, fps=5, crf=31, audio_bitrate="48k", timeout_sec=18)

    try:
        ok = run_ffmpeg_encode(
            video_path, stage1_path, start_sec, clip_dur,
            has_audio=probe["has_audio"], **s1_params
        )
        if ok:
            out_size = os.path.getsize(stage1_path)
            if out_size <= INLINE_MAX_BYTES:
                with open(stage1_path, "rb") as f:
                    data = f.read()
                note = (
                    f"元動画 {dur_label} / {format_mb(orig_size)} -> "
                    f"{start_sec:.1f}秒から{clip_dur:.1f}秒を切り出し・圧縮（{format_mb(out_size)}）"
                )
                return [types.Part.from_bytes(data=data, mime_type="video/mp4")], False, note, start_sec, clip_dur
    except Exception:
        pass

    # 第2段階：タイムアウトまたは10MB超過時の超軽量トリミング（最大8秒・256px・4fps）
    stage2_path = os.path.join(temp_dir, "scan_stage2.mp4")
    s2_dur = min(clip_dur, 8.0 if is_standard_scan else 6.0)
    try:
        ok = run_ffmpeg_encode(
            video_path, stage2_path, start_sec, s2_dur,
            max_width=256, fps=4, crf=34, audio_bitrate="32k",
            has_audio=probe["has_audio"], timeout_sec=20
        )
        if ok:
            out_size = os.path.getsize(stage2_path)
            if out_size <= INLINE_MAX_BYTES:
                with open(stage2_path, "rb") as f:
                    data = f.read()
                note = (
                    f"元動画 {dur_label} / {format_mb(orig_size)} -> "
                    f"自動軽量トリミング {start_sec:.1f}秒から{s2_dur:.1f}秒（{format_mb(out_size)}）"
                )
                return [types.Part.from_bytes(data=data, mime_type="video/mp4")], False, note, start_sec, s2_dur
    except Exception:
        pass

    # 第3段階（最終保険）：元ファイルそのまま送信せず、静止画4枚を抽出して判定
    frames = extract_emergency_frames(video_path, start_sec, clip_dur, temp_dir, num_frames=4)
    if frames:
        note = (
            f"元動画 {dur_label} / {format_mb(orig_size)} -> "
            f"動画圧縮が超過したため {start_sec:.1f}秒付近の静止画{len(frames)}枚に自動切替"
        )
        return frames, True, note, start_sec, clip_dur

    raise RuntimeError("動画のトリミング・軽量化に失敗しました。より短い動画でお試しください。")


def fetch_youtube_fallback_data(video_id, is_standard_scan):
    """制限動画などでYouTube直接解析が弾かれた場合のバックアップ取得"""
    frames = []
    meta_info = ""

    try:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(watch_url, safe='')}&format=json"
        req_meta = urllib.request.Request(oembed_url, headers={"User-Agent": BROWSER_UA})
        with urllib.request.urlopen(req_meta, timeout=3) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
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
            req = urllib.request.Request(img_url, headers={"User-Agent": BROWSER_UA})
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

            video_link = data.get("play") or data.get("wmplay")
            if video_link:
                if video_link.startswith("/"):
                    video_link = "https://www.tikwm.com" + video_link
                mp4_path = os.path.join(temp_dir, "tiktok_dl.mp4")
                try:
                    download_file_with_hard_limit(video_link, mp4_path, max_seconds=dl_limit)
                    if os.path.exists(mp4_path) and not is_probably_html(mp4_path):
                        return mp4_path, [], meta_info
                except Exception:
                    if os.path.exists(mp4_path):
                        os.remove(mp4_path)

            if cover_link:
                req_img = urllib.request.Request(cover_link, headers={"User-Agent": BROWSER_UA})
                with urllib.request.urlopen(req_img, timeout=3) as img_resp:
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
        "format": "worst[ext=mp4][height>=240]/best[ext=mp4][height<=480]/best[ext=mp4]/best",
        "outtmpl": os.path.join(temp_dir, "video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 5,
        "max_filesize": 20 * 1024 * 1024,
        "logger": QuietLogger(),
        "http_headers": {"User-Agent": BROWSER_UA},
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
       ・溶岩、マグマ、ガラス、宝石、金属、惑星、炎などの「人間が食べられない危険物・非食品」を平然と食べる・噛み切る・飲む映像（AI生成ASMRに多い）は、火傷や物理法則を無視したAI生成動画として**必ず項目13（常識・フェイク判定）を「あり」**にすること。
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
    """クイック時は思考オフ(0)、標準時は1024トークンで検証する"""
    budget = 1024 if is_standard_scan else 0
    try:
        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=budget)
        )
    except Exception:
        return None


def call_gemini(contents, is_standard_scan):
    """モード別設定でgemini-3.5-flashを呼び出す（400/503リトライ対応）"""
    models_to_try = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    base_config = build_scan_config(is_standard_scan)
    last_err = None

    for model_name in models_to_try:
        current_config = base_config
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=current_config,
                )
                return (response.text or "").strip()
            except Exception as api_err:
                last_err = api_err
                err_str = str(api_err).lower()
                if current_config is not None and (
                    "thinking" in err_str
                    or "config" in err_str
                    or "invalid argument" in err_str
                    or "400" in err_str
                ):
                    current_config = None
                    continue
                if "503" in err_str and attempt < 2:
                    time.sleep(0.5)
                    continue
                break
    raise last_err


def format_final_output(mode_header, c2pa_report, prep_note, result_text, t_start, t_fetched, t_c2pa, t_ready, is_standard_scan):
    """C2PA結果・前処理情報・13項目判定・4段階処理時間をまとめて返す"""
    t_end = time.time()
    dl_sec = max(0.0, round(t_fetched - t_start, 1))
    c2pa_sec = max(0.0, round(t_c2pa - t_fetched, 1))
    prep_sec = max(0.0, round(t_ready - t_c2pa, 1))
    ai_sec = max(0.0, round(t_end - t_ready, 1))
    total_sec = max(0.0, round(t_end - t_start, 1))
    scan_label = "標準スキャン" if is_standard_scan else "クイックスキャン"

    sections = [mode_header.strip(), c2pa_report.strip()]
    if prep_note:
        sections.append(f"【トリミング・前処理情報】\n・{prep_note}")
    sections.append(result_text.strip())
    sections.append(
        f"【処理時間（{scan_label}）】合計 {total_sec}秒"
        f"（取得 {dl_sec}秒 / C2PA検証 {c2pa_sec}秒 / 圧縮・準備 {prep_sec}秒 / AI解析 {ai_sec}秒）"
    )
    return "\n\n".join(sections)


def analyze_video(video_file, video_url, user_context, scan_mode, trim_strategy, custom_start_sec):
    video_url = (video_url or "").strip()
    user_context = (user_context or "").strip()
    is_standard_scan = "標準スキャン" in (scan_mode or "")
    scan_tag = "標準スキャン" if is_standard_scan else "クイックスキャン"
    target_dur = 20 if is_standard_scan else 6

    if not video_file and not video_url:
        return "動画をアップロードするか、URLを入力してください。"

    t_start = time.time()

    try:
        # 1. YouTube URLの場合：動画本体をDLせずGemini APIへ区間指定で直接渡す
        if video_url:
            yt_id = extract_youtube_id(video_url)
            if yt_id:
                yt_watch_url = f"https://www.youtube.com/watch?v={yt_id}"
                if "指定" in (trim_strategy or ""):
                    yt_start = max(0, int(custom_start_sec or 0))
                else:
                    yt_start = 0
                yt_end = yt_start + target_dur
                prompt = build_prompt(user_context, "")
                c2pa_report = (
                    "【C2PA（来歴・電子署名）検証】\n"
                    "・判定：未検証（YouTube URLの直接解析ではファイル本体を取得しないため、C2PAを読み取れません）"
                )
                prep_note = f"YouTube側で {yt_start}秒〜{yt_end}秒 を区間指定して直接解析"
                t_fetched = time.time()
                t_c2pa = t_fetched
                t_ready = t_fetched

                try:
                    try:
                        yt_part = types.Part(
                            file_data=types.FileData(file_uri=yt_watch_url, mime_type="video/mp4"),
                            video_metadata=types.VideoMetadata(
                                start_offset=f"{yt_start}s",
                                end_offset=f"{yt_end}s",
                            ),
                        )
                        result_text = call_gemini([yt_part, prompt], is_standard_scan)
                    except Exception:
                        yt_part = types.Part.from_uri(
                            file_uri=yt_watch_url,
                            mime_type="video/mp4",
                        )
                        prep_note = "YouTube直接解析（区間指定非対応のためフォールバック送信）"
                        result_text = call_gemini([yt_part, prompt], is_standard_scan)

                    return format_final_output(
                        f"【{scan_tag}｜YouTube動画・音声を直接分析】",
                        c2pa_report,
                        prep_note,
                        result_text,
                        t_start, t_fetched, t_c2pa, t_ready, is_standard_scan
                    )
                except Exception:
                    fallback_frames, extra_meta_info = fetch_youtube_fallback_data(yt_id, is_standard_scan)
                    if not fallback_frames:
                        return "YouTube動画を取得できませんでした（非公開・年齢制限・削除済みの可能性があります）。"
                    t_fetched = time.time()
                    t_c2pa = t_fetched
                    t_ready = t_fetched
                    prompt = build_prompt(user_context, extra_meta_info)
                    result_text = call_gemini([prompt] + fallback_frames, is_standard_scan)
                    return format_final_output(
                        f"【{scan_tag}｜画像＋タイトル分析（制限動画のため音声未取得）】",
                        c2pa_report,
                        f"サムネイル・シーン画像{len(fallback_frames)}枚を使用",
                        result_text,
                        t_start, t_fetched, t_c2pa, t_ready, is_standard_scan
                    )

        # 2. TikTok / X / 直接アップロード動画の場合
        target_video_path = None
        fallback_frames = []
        extra_meta_info = ""
        from_sns_url = bool(video_url)

        with tempfile.TemporaryDirectory() as temp_dir:
            if video_url:
                if "tiktok.com" in video_url.lower():
                    target_video_path, fallback_frames, extra_meta_info = fetch_tiktok_fast(
                        video_url, temp_dir, is_standard_scan
                    )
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

            # 【重要】トリミング・圧縮する前に元ファイルでC2PAを検証する
            if target_video_path:
                c2pa_report = inspect_c2pa(target_video_path, from_sns_url=from_sns_url)
            else:
                c2pa_report = (
                    "【C2PA（来歴・電子署名）検証】\n"
                    "・判定：未検証（動画本体を取得できず、サムネイル画像にフォールバックしました）"
                )
            t_c2pa = time.time()

            prompt = build_prompt(user_context, extra_meta_info)

            if target_video_path:
                media_parts, used_frames, prep_note, used_start, used_dur = prepare_video_content(
                    target_video_path, temp_dir, is_standard_scan, trim_strategy, custom_start_sec
                )
                t_ready = time.time()

                try:
                    contents = ([prompt] + media_parts) if used_frames else (media_parts + [prompt])
                    result_text = call_gemini(contents, is_standard_scan)
                except Exception as gemini_err:
                    err_lower = str(gemini_err).lower()
                    if not used_frames and ("400" in err_lower or "invalid" in err_lower):
                        emergency_frames = extract_emergency_frames(
                            target_video_path, used_start, used_dur, temp_dir, num_frames=4
                        )
                        if not emergency_frames:
                            raise gemini_err
                        used_frames = True
                        prep_note += f" -> API 400エラーのため静止画{len(emergency_frames)}枚に自動切替"
                        result_text = call_gemini([prompt] + emergency_frames, is_standard_scan)
                    else:
                        raise gemini_err

                header = (
                    f"【{scan_tag}｜静止画フォールバック分析（音声未取得）】"
                    if used_frames
                    else f"【{scan_tag}｜動画・音声を直接分析】"
                )
                return format_final_output(
                    header, c2pa_report, prep_note, result_text,
                    t_start, t_fetched, t_c2pa, t_ready, is_standard_scan
                )
            else:
                t_ready = t_c2pa
                result_text = call_gemini([prompt] + fallback_frames, is_standard_scan)
                return format_final_output(
                    f"【{scan_tag}｜画像＋投稿文分析（制限により音声・動き未取得）】",
                    c2pa_report,
                    f"サムネイル画像{len(fallback_frames)}枚を使用",
                    result_text,
                    t_start, t_fetched, t_c2pa, t_ready, is_standard_scan
                )

    except Exception as e:
        return f"エラーが発生しました: {str(e)}"


with gr.Blocks() as demo:
    gr.Markdown("## AI動画・フェイクチェッカー")
    with gr.Row():
        with gr.Column():
            scan_mode_input = gr.Radio(
                choices=[
                    "クイックスキャン（高速・6秒を軽量チェック）",
                    "標準スキャン（精密・20秒を高精細に徹底検証）",
                ],
                value="クイックスキャン（高速・6秒を軽量チェック）",
                label="スキャンモード",
            )
            trim_strategy_input = gr.Radio(
                choices=[
                    "冒頭から（自動）",
                    "中盤から（自動）",
                    "指定秒数から",
                ],
                value="冒頭から（自動）",
                label="長尺動画のトリミング位置",
            )
            custom_start_input = gr.Number(
                value=0,
                minimum=0,
                precision=0,
                label="指定開始秒（「指定秒数から」を選択時のみ有効）",
            )
            context_input = gr.Textbox(
                label="状況・補足メモ（任意）",
                placeholder="例：赤ちゃんが流暢に喋っている / 日本のドラマのワンシーン / 〇〇の災害という投稿",
            )
            url_input = gr.Textbox(
                label="動画URL (YouTube / X / TikTok)",
                placeholder="https://youtu.be/... または https://x.com/... または https://www.tiktok.com/...",
            )
            video_input = gr.Video(
                label="または動画を直接アップロード（C2PA検証は元の動画ファイル推奨）"
            )
            submit_btn = gr.Button("分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=28)

    submit_btn.click(
        fn=analyze_video,
        inputs=[
            video_input,
            url_input,
            context_input,
            scan_mode_input,
            trim_strategy_input,
            custom_start_input,
        ],
        outputs=result_output,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
