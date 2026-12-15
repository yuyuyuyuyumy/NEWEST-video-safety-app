import os
import time
import cv2
import gradio as gr
from google import genai
from PIL import Image

# 1. Gemini APIクライアントの初期化
client = genai.Client()

def extract_frames(video_path, num_frames=2):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    
    if total_frames == 0:
        return frames
        
    ratios = [0.2, 0.7]
    for r in ratios:
        target_frame = int(total_frames * r)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            pil_img.thumbnail((280, 280))
            frames.append(pil_img)
            
    cap.release()
    return frames

def analyze_video(video_file):
    if not video_file:
        return "動画がアップロードされていません。"
        
    try:
        frames = extract_frames(video_file, num_frames=2)
        if not frames:
            return "動画から画像を抽出できませんでした。"

        prompt = """
        提供された2つのフレーム画像を分析し、AI生成動画・ディープフェイクであるかどうかを判定してください。
        「あり」または「なし」のどちらかのみを出力してください。理由やその他の文章は一切不要です。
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
    gr.Markdown("## AI動画チェッカー (判定のみ)")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="判定したい動画をアップロード")
            submit_btn = gr.Button("分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=2)
            
    submit_btn.click(fn=analyze_video, inputs=video_input, outputs=result_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
