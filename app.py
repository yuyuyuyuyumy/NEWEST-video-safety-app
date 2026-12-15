import os
import time
import cv2
import gradio as gr
from google import genai
from PIL import Image

# 1. Gemini APIクライアントの初期化
client = genai.Client()

def extract_frames(video_path, num_frames=2):
    """
    正確性を保ちつつ限界まで高速化するため、
    動画の「開始付近」と「中盤・終盤付近」の2枚だけを精密に抽出する
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    
    if total_frames == 0:
        return frames
        
    # 均等に2箇所（15%地点と75%地点など、不自然さが出やすいポイント）を抽出
    ratios = [0.2, 0.7]
    for r in ratios:
        target_frame = int(total_frames * r)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            # 画像サイズをさらに小さく（280x280）して送信データ量と処理時間を削減
            pil_img.thumbnail((280, 280))
            frames.append(pil_img)
            
    cap.release()
    return frames

def analyze_video(video_file):
    if not video_file:
        return "動画がアップロードされていません。"
        
    try:
        # フレーム数を2枚に絞ることで通信量と推論時間を極限まで削減
        frames = extract_frames(video_file, num_frames=2)
        if not frames:
            return "動画から画像を抽出できませんでした。"

        prompt = """
        あなたはAI動画の鑑識の専門家です。提供された2つのフレーム画像を分析し、
        AI生成やディープフェイク特有の崩れ（形状の不自然さ、光源の矛盾、合成の違和感）がないか、
        主要なポイントにしぼって簡潔に日本語で判定結果を出力してください。
        """
        
        contents = [prompt] + frames
        
        # 最速クラスの高速モデル（gemini-3.5-flash-lite）を指定
        # 混雑時のための軽量リトライ処理
        max_retries = 2
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite', 
                    contents=contents
                )
                return response.text
            except Exception as api_err:
                if "503" in str(api_err) and attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                else:
                    raise api_err
        
    except Exception as e:
        return f"エラーが発生しました: {str(e)}"

# GradioのUI設定
with gr.Blocks() as demo:
    gr.Markdown("## AI動画チェッカー (超高速・最軽量版)")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="判定したい動画をアップロード")
            submit_btn = gr.Button("超高速分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=12)
            
    submit_btn.click(fn=analyze_video, inputs=video_input, outputs=result_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
