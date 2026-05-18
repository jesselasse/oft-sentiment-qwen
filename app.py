import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import argparse
import os

# 默认的模型路径，需确保已经先运行过 train_oft.py
MODEL_NAME = "Qwen/Qwen1.5-1.8B"
DEFAULT_ADAPTER_PATH = "./oft_qwen_sst2"
LABEL_MAP = {0: "负面状态 (Negative) 😞", 1: "正面状态 (Positive) 😊"}

# 全局变量来保存加载的模型和分词器
tokenizer = None
model = None

def load_model(adapter_path=DEFAULT_ADAPTER_PATH):
    global tokenizer, model
    
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"未找到微调权重目录: {adapter_path}。请先运行 train_oft.py 训练模型。")
        
    print("⏳ 正在加载分词器和基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print(f"⏳ 正在加载微调适配器 (OFT)... [{adapter_path}]")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    print("✅ 模型加载完成！")

def predict_sentiment(text):
    if not text.strip():
        return "请输入一段文本", {}
        
    inputs = tokenizer(
        [text], 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=128
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
    pred_idx = int(probs.argmax(axis=-1))
    
    label = LABEL_MAP[pred_idx]
    
    # 格式化概率以便给 Gradio 展示
    confidences = {
        LABEL_MAP[0]: float(probs[0]),
        LABEL_MAP[1]: float(probs[1])
    }
    
    return label, confidences

def create_app():
    with gr.Blocks(title="Qwen1.5 OFT 情感分类器", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # 🎭 情感分类器 (Qwen1.5-1.8B + OFT)
            本项目展示了如何使用参数高效的 **Orthogonal Fine-Tuning (OFT)** 微调大语言模型用于 SST-2 情感分析任务。
            """
        )
        
        with gr.Row():
            with gr.Column(scale=2):
                input_text = gr.Textbox(
                    lines=4, 
                    placeholder="在这里输入需要进行情感分析的英文评价内容...",
                    label="输入文本 (Input Text)"
                )
                analyze_btn = gr.Button("🔍 分析情感 (Analyze)", variant="primary")
                
                gr.Examples(
                    examples=[
                        ["The movie was absolutely fantastic, I loved every minute of it!"],
                        ["A complete waste of time, utterly disappointing plot and acting."],
                        ["The acting was okay, but the story felt a bit rushed."],
                    ],
                    inputs=input_text
                )
                
            with gr.Column(scale=1):
                output_label = gr.Textbox(label="预测结果 (Prediction)")
                output_conf = gr.Label(label="置信度分布 (Confidences)")

        analyze_btn.click(fn=predict_sentiment, inputs=input_text, outputs=[output_label, output_conf])

    return app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行情感分类 Web UI")
    parser.add_argument("--adapter_path", type=str, default=DEFAULT_ADAPTER_PATH, help="OFT 权重所在路径")
    parser.add_argument("--share", action="store_true", help="是否创建一个公共分享链接")
    parser.add_argument("--port", type=int, default=7860, help="Gradio 本地端口")
    
    args = parser.parse_args()
    
    try:
        load_model(args.adapter_path)
        app = create_app()
        app.launch(share=args.share, server_port=args.port)
    except FileNotFoundError as e:
        print(f"❌ 错误: {str(e)}")
