import os
import cv2
import gradio as gr
from google import genai
from PIL import Image

# 1. Gemini APIクライアントの初期化 (Renderの環境変数 GEMINI_API_KEY を自動で読み込みます)
client = genai.Client()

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
            # 処理を軽くするためリサイズ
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

        # 2. AIへの指示（プロンプト）
        prompt = """
        あなたはAIによる動画生成・編集を見破る専門家です。
        提供された動画の複数のフレーム（画像）を順番に分析し、AIによって生成または編集された痕跡がないか、
        以下の12観点でチェックして日本語で詳しく出力してください。
        
        【12のチェック観点】
        1. 物理法則の整合性（重力や慣性の不自然さ）
        2. 影と光源の一貫性
        3. 画面のちらつき・アーティファクト
        4. 顔や手足の形状の崩れ・変形
        5. 背景のテクスチャや文字の不自然さ
        6. 動線の滑らかさと時系列の連続性
        7. エッジや境界線の不自然な処理
        8. ノイズの入り方の偏り
        9. 色合いやホワイトバランスの急激な変化
        10. 物理的なパース（遠近法）の歪み
        11. 人物や物体の透明化・すり抜け
        12. 全体的な合成感・違和感の有無
        """
        
        # 3. プロンプトと画像リストを一緒に結合
        contents = [prompt] + frames
        
        # 4. Gemini 2.0 Flashモデルへ送信して結果を取得
        response = client.models.generate_content(
            model='gemini-2.0-flash', 
            contents=contents
        )
        
        return response.text
        
    except Exception as e:
        return f"エラーが発生しました: {str(e)}"

# GradioのUI設定
with gr.Blocks() as demo:
    gr.Markdown("## AI動画チェッカー (完全無料 Gemini版)")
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
