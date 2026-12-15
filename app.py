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
        提供された2つのフレーム画像を分析し、AI生成やディープフェイク特有の破綻があるか、以下の12項目について判定してください。
        ※映画やドラマのセット・VFX・照明演出などの実写映像は「なし」と判定してください。
        
        理由・解説・総括は一切不要です。以下の形式通りに「あり」または「なし」のみを出力してください。

        1. 物理法則の破綻：
        2. 影と光源の矛盾：
        3. 画面のちらつき・アーティファクト：
        4. 顔や手足の形状の崩れ・変形：
        5. 背景や文字の不自然な崩れ：
        6. 時系列や連続性の不自然さ：
        7. エッジや境界線の不自然な処理：
        8. ノイズの入り方の偏り：
        9. 色合いやホワイトバランスの急変：
        10. 遠近法（パース）の異常な歪み：
        11. 人物や物体の透明化・すり抜け：
        12. 全体的なAI特有の違和感：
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
    gr.Markdown("## AI動画チェッカー (12項目判定)")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="判定したい動画をアップロード")
            submit_btn = gr.Button("分析スタート")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=14)
            
    submit_btn.click(fn=analyze_video, inputs=video_input, outputs=result_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
