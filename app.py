import os
import time
import cv2
import gradio as gr
from google import genai
from PIL import Image

# 1. Gemini APIクライアントの初期化
client = genai.Client()

def extract_frames(video_path, num_frames=3):
    """
    正確性を保ちつつ速度を上げるため、フレーム数を3枚に絞り、
    解像度を少し下げて軽量化する
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    
    if total_frames == 0:
        return frames
        
    step = max(1, total_frames // num_frames)
    
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            # 【高速化】解像度を少し下げてデータ量を削減（画質はAI判定に影響しない範囲で軽くする）
            pil_img.thumbnail((384, 384))
            frames.append(pil_img)
            
    cap.release()
    return frames

def analyze_video(video_file):
    if not video_file:
        return "動画がアップロードされていません。"
        
    try:
        # フレーム数を4枚から3枚にすることで、データ量を減らして高速化
        frames = extract_frames(video_file, num_frames=3)
        if not frames:
            return "動画から画像を抽出できませんでした。"

        prompt = """
        あなたはAIによる動画生成・編集を見破る専門家です。
        提供された動画のフレーム画像を分析し、AI生成・編集の痕跡がないか、以下の主要な観点で簡潔かつ正確にチェックして日本語で出力してください。
        
        【チェック観点】
        1. 物理法則・重力の整合性
        2. 影と光源の一貫性
        3. 顔や手足の形状の崩れ・変形
        4. 背景や文字の不自然さ
        5. 全体的な合成感・違和感
        """
        
        contents = [prompt] + frames
        
        # 503エラー対策のリトライ付きAPI呼び出し
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model='gemini-3.8-flash', 
                    contents=contents
                )
                return response.text
            except Exception as api_err:
                if "503" in str(api_err) and attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                else:
                    raise api_err
        
    except Exception as e:
        return f"エラーが発生しました: {str(e)}"

# GradioのUI設定
with gr.Blocks() as demo:
    gr.Markdown("## AI動画チェッカー (高速・軽量版)")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="判定したい動画をアップロード")
            submit_btn = gr.Button("高速分析開始")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=15)
            
    submit_btn.click(fn=analyze_video, inputs=video_input, outputs=result_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
