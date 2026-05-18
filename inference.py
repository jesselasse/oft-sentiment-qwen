"""
inference.py — Load fine-tuned OFT model and predict sentiment on new sentences.
Usage: python inference.py
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen1.5-1.8B"
ADAPTER_PATH = "./oft_qwen_sst2"
LABEL_MAP = {0: "NEGATIVE 😞", 1: "POSITIVE 😊"}

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

def predict(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
    preds = probs.argmax(axis=-1)
    return preds, probs

# ─── Demo ───
test_sentences = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "The film was a complete waste of time, utterly disappointing.",
    "A mediocre film with some bright moments but ultimately forgettable.",
    "One of the best performances I have ever seen. Truly moving.",
    "Terrible acting and a nonsensical plot. I want my money back.",
]

print("\n" + "=" * 60)
print("Sentiment Prediction Demo")
print("=" * 60)
preds, probs = predict(test_sentences)
for sentence, pred, prob in zip(test_sentences, preds, probs):
    print(f"\nText  : {sentence}")
    print(f"Label : {LABEL_MAP[pred]}  (Neg: {prob[0]:.3f} | Pos: {prob[1]:.3f})")
