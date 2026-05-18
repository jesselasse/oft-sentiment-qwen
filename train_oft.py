"""
OFT Fine-tuning of Qwen1.5-1.8B for Sentiment Classification (SST-2)
======================================================================
Requires: pip install transformers peft datasets accelerate torch scikit-learn matplotlib
Environment: Google Colab T4 (free tier) or any GPU with >=8GB VRAM
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from peft import OFTConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen1.5-1.8B"
DATASET_NAME = "sst2"          # HuggingFace glue/sst2
MAX_LENGTH = 128
NUM_LABELS = 2
OUTPUT_DIR = "./oft_qwen_sst2"
SEED = 42

# OFT hyper-parameters
OFT_BLOCK_SIZE = 32            # must divide hidden dim (1536 for 1.8B); 32 works
OFT_DROPOUT = 0.1
TARGET_MODULES = ["q_proj", "v_proj"]   # apply OFT to attention Q and V projections

# Training hyper-parameters
BATCH_SIZE = 16
GRAD_ACCUM = 2
NUM_EPOCHS = 3
LR = 2e-4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
FP16 = torch.cuda.is_available()


# ─────────────────────────────────────────
# 1. Load tokenizer and dataset
# ─────────────────────────────────────────
print("=" * 60)
print("Step 1: Loading tokenizer and SST-2 dataset")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
# Qwen tokenizer may not have pad token by default
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

raw_datasets = load_dataset("glue", DATASET_NAME)
print(f"Dataset loaded: {raw_datasets}")
print(f"Train size: {len(raw_datasets['train'])}, Validation size: {len(raw_datasets['validation'])}")

# For faster demo, optionally use a subset (comment out to use full dataset)
# raw_datasets["train"] = raw_datasets["train"].select(range(5000))
# raw_datasets["validation"] = raw_datasets["validation"].select(range(1000))


def preprocess(examples):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,   # dynamic padding via DataCollator
    )

tokenized = raw_datasets.map(preprocess, batched=True, remove_columns=["sentence", "idx"])
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print("Tokenization complete.")


# ─────────────────────────────────────────
# 2. Load base model (SequenceClassification head)
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 2: Loading base model")
print("=" * 60)

base_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    torch_dtype=torch.float16 if FP16 else torch.float32,
    device_map="auto",
    trust_remote_code=True,
)
base_model.config.pad_token_id = tokenizer.pad_token_id

# Count parameters before OFT
total_params = sum(p.numel() for p in base_model.parameters())
print(f"Base model total parameters: {total_params:,}")


# ─────────────────────────────────────────
# 3. Apply OFT
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 3: Applying OFT")
print("=" * 60)

oft_config = OFTConfig(
    oft_block_size=OFT_BLOCK_SIZE,
    module_dropout=OFT_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type=TaskType.SEQ_CLS,
    modules_to_save=["score"],   # fine-tune the classification head too
)

model = get_peft_model(base_model, oft_config)
model.print_trainable_parameters()

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params:,}")
print(f"Trainable ratio: {100 * trainable_params / total_params:.4f}%")


# ─────────────────────────────────────────
# 4. Evaluate BEFORE fine-tuning (baseline)
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4: Baseline evaluation (before OFT)")
print("=" * 60)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="binary")
    return {"accuracy": acc, "f1": f1}


eval_args = TrainingArguments(
    output_dir=OUTPUT_DIR + "_baseline",
    per_device_eval_batch_size=BATCH_SIZE * 2,
    report_to="none",
    no_cuda=not torch.cuda.is_available(),
)

baseline_trainer = Trainer(
    model=model,
    args=eval_args,
    eval_dataset=tokenized["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

baseline_results = baseline_trainer.evaluate()
print(f"\nBaseline Results (before OFT):")
print(f"  Accuracy : {baseline_results['eval_accuracy']:.4f}")
print(f"  F1 Score : {baseline_results['eval_f1']:.4f}")


# ─────────────────────────────────────────
# 5. Train with OFT
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 5: Training with OFT")
print("=" * 60)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
    warmup_ratio=WARMUP_RATIO,
    fp16=FP16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=50,
    report_to="none",
    seed=SEED,
    no_cuda=not torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

train_result = trainer.train()
print(f"\nTraining complete.")
print(f"  Total steps: {train_result.global_step}")
print(f"  Final train loss: {train_result.training_loss:.4f}")


# ─────────────────────────────────────────
# 6. Evaluate AFTER fine-tuning
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 6: Final evaluation (after OFT)")
print("=" * 60)

final_results = trainer.evaluate()
print(f"\nFinal Results (after OFT):")
print(f"  Accuracy : {final_results['eval_accuracy']:.4f}")
print(f"  F1 Score : {final_results['eval_f1']:.4f}")

# Detailed classification report
preds_output = trainer.predict(tokenized["validation"])
preds = np.argmax(preds_output.predictions, axis=-1)
labels = preds_output.label_ids
print("\nClassification Report:")
print(classification_report(labels, preds, target_names=["Negative", "Positive"]))


# ─────────────────────────────────────────
# 7. Plot training loss curves
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 7: Plotting training curves")
print("=" * 60)

log_history = trainer.state.log_history

train_steps, train_losses = [], []
eval_epochs, eval_accs = [], []

for entry in log_history:
    if "loss" in entry and "eval_loss" not in entry:
        train_steps.append(entry["step"])
        train_losses.append(entry["loss"])
    if "eval_accuracy" in entry:
        eval_epochs.append(entry["epoch"])
        eval_accs.append(entry["eval_accuracy"])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("OFT Fine-tuning of Qwen1.5-1.8B on SST-2", fontsize=14, fontweight="bold")

# Training loss curve
axes[0].plot(train_steps, train_losses, color="#2563EB", linewidth=2, label="Train Loss")
axes[0].set_xlabel("Training Steps")
axes[0].set_ylabel("Loss")
axes[0].set_title("Training Loss Curve")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Validation accuracy per epoch
axes[1].plot(eval_epochs, eval_accs, color="#16A34A", marker="o", linewidth=2,
             markersize=8, label="Validation Accuracy")
axes[1].axhline(y=baseline_results["eval_accuracy"], color="#DC2626", linestyle="--",
                linewidth=1.5, label=f"Baseline ({baseline_results['eval_accuracy']:.3f})")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Validation Accuracy per Epoch")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0, 1.0)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
plt.show()
print(f"Training curves saved to {OUTPUT_DIR}/training_curves.png")


# ─────────────────────────────────────────
# 8. Save model and results summary
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 8: Saving model and results")
print("=" * 60)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

results_summary = {
    "model": MODEL_NAME,
    "method": "OFT",
    "task": "SST-2 Sentiment Classification",
    "oft_config": {
        "oft_block_size": OFT_BLOCK_SIZE,
        "module_dropout": OFT_DROPOUT,
        "target_modules": TARGET_MODULES,
    },
    "trainable_params": trainable_params,
    "total_params": total_params,
    "trainable_ratio_pct": round(100 * trainable_params / total_params, 4),
    "baseline": {
        "accuracy": round(baseline_results["eval_accuracy"], 4),
        "f1": round(baseline_results["eval_f1"], 4),
    },
    "after_oft": {
        "accuracy": round(final_results["eval_accuracy"], 4),
        "f1": round(final_results["eval_f1"], 4),
    },
    "improvement": {
        "accuracy_delta": round(final_results["eval_accuracy"] - baseline_results["eval_accuracy"], 4),
    },
}

with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w") as f:
    json.dump(results_summary, f, indent=2)

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"Model          : {MODEL_NAME}")
print(f"Method         : OFT (Orthogonal Fine-Tuning)")
print(f"Task           : SST-2 Sentiment Classification")
print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.4f}%)")
print(f"Baseline Accuracy: {baseline_results['eval_accuracy']:.4f}")
print(f"OFT Accuracy   : {final_results['eval_accuracy']:.4f}")
print(f"Improvement    : +{final_results['eval_accuracy'] - baseline_results['eval_accuracy']:.4f}")
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
