import os
import cv2
import gradio as gr
import google.generativeai as genai
from PIL import Image

# 1. Gemini APIの設定 (Renderの環境変数 GEMINI_API_KEY を読み込む)
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# 軽量で高速、かつ画像認識に優れた Flash モデルを使用
model = genai.GenerativeModel('gemini-1.5-flash')

def extract_frames(video_path, num_frames=4):
    """動画から指定枚数のフレームを均等に切り出し、Pillow画像として返す"""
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
            # BGRからRGBに変換し、Pillow形式にする
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            # 処理を軽くするためリサイズ（Gemini側でも自動処理されますが念のため）
            pil_img.thumbnail((512, 512))
            frames.append(pil_img)
            
    cap.release()
    return frames

def analyze_video(video_file):
    if not video_file:
        return "動画がアップロードされていません。"
        
    try:
        # 動画から画像を4枚抽出
        frames = extract_frames(video_file, num_frames=4)
        if not frames:
            return "動画から画像を抽出できませんでした。"

        # 2. Geminiへの指示（プロンプト）
        prompt = """
        あなたはAIによる動画生成・編集を見破る専門家です。
        提供された動画の複数のフレーム（画像）を順番に分析し、AIによって生成または編集された痕跡がないか、
        以下の12観点でチェックして日本語で詳しく出力してください。
        
        【12のチェック観点】
        （※ご自身で設定していた12観点のテキストをここに貼り付けてください）
        """
        
        # 3. プロンプトと画像リストを一緒にGeminiへ送信
        contents = [prompt] + frames
        response = model.generate_content(contents)
        
        return response.text
        
    except Exception as e:
        return f"エラーが発生しました: {str(e)}"

# GradioのUI設定
with gr.Blocks() as demo:
    gr.Markdown("## AI動画チェッカー (完全無料 Gemini 1.5 Flash版)")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="判定したい動画をアップロード")
            submit_btn = gr.Button("分析開始")
        with gr.Column():
            result_output = gr.Textbox(label="判定結果", lines=15)
            
    submit_btn.click(fn=analyze_video, inputs=video_input, outputs=result_output)

if __name__ == "__main__":
    # Render環境用のポート設定 (これがないとTimeoutエラーになります)
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=3).launch(server_name="0.0.0.0", server_port=port)
