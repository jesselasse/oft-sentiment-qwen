# OFT Fine-tuning: Qwen1.5-1.8B for Sentiment Classification

Mini-project for **Parameter-Efficient Fine-Tuning** using **Orthogonal Fine-Tuning (OFT)**.

| Item | Detail |
|---|---|
| Base model | `Qwen/Qwen1.5-1.8B` |
| Method | OFT (via HuggingFace PEFT) |
| Task | SST-2 Binary Sentiment Classification |
| Dataset | [GLUE SST-2](https://huggingface.co/datasets/glue) (~67k train / 872 validation) |
| Required GPU | ≥ 8 GB VRAM (Google Colab T4 free tier works) |

---

## Project Structure

```
oft_sentiment_project/
├── train_oft.py        # Main training script (run this)
├── inference.py        # Load saved model and predict new sentences
├── app.py              # Gradio Web UI for interactive sentiment analysis
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run training
```bash
python train_oft.py
```
Training takes **~30–60 minutes** on a Colab T4 GPU for 3 epochs on the full SST-2 dataset.

Outputs saved to `./oft_qwen_sst2/`:
- OFT adapter weights (`adapter_model.safetensors`)
- `training_curves.png` — loss + accuracy plots
- `results_summary.json` — before/after metrics

### 3. Run inference
You can test the model in the console:
```bash
python inference.py
```

### 4. Run Web UI
To launch an interactive web interface:
```bash
python app.py
```
This will open a local web server (usually at `http://127.0.0.1:7860`) where you can type sentences and see the predicted sentiment and confidence scores.

---

## OFT Configuration

```python
OFTConfig(
    oft_block_size=32,       # block size for orthogonal matrices
    module_dropout=0.1,      # multiplicative dropout during training
    target_modules=["q_proj", "v_proj"],  # apply OFT to Q and V in attention
    bias="none",
    task_type=TaskType.SEQ_CLS,
    modules_to_save=["score"],  # also train the classification head
)
```

**Why OFT?** Unlike LoRA (additive low-rank updates), OFT applies multiplicative orthogonal transformations to weight matrices, preserving the hyperspherical energy of pretrained features. This leads to better preservation of pretraining knowledge while adapting to downstream tasks.

---

## Training Hyperparameters

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Batch size | 16 (+ grad accum × 2) |
| Learning rate | 2e-4 |
| Warmup ratio | 0.1 |
| Weight decay | 0.01 |
| Max sequence length | 128 |
| Precision | FP16 (on GPU) |

---

## Expected Results

| Metric | Before OFT (Baseline) | After OFT |
|---|---|---|
| Accuracy | ~50% (random init head) | ~92–94% |
| F1 Score | ~0.33 | ~0.92+ |
| Trainable params | — | ~0.5% of total |

> Note: Baseline accuracy is low because the classification head is randomly initialized. OFT learns to fine-tune the model while keeping the pretrained backbone largely intact.

---

## Using Google Colab

1. Open [Google Colab](https://colab.research.google.com/) → Runtime → Change runtime type → **T4 GPU**
2. Upload the project files or clone your repo
3. Run in a Colab cell:
```python
!pip install -r requirements.txt
!python train_oft.py
```

---

## References

- [OFT Paper: Controlling Text-to-Image Diffusion by Orthogonal Finetuning (NeurIPS 2023)](https://arxiv.org/abs/2306.07280)
- [BOFT Paper: Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization (ICLR 2024)](https://arxiv.org/abs/2311.06243)
- [HuggingFace PEFT OFT Documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/oft)
- [Qwen1.5 Model Card](https://huggingface.co/Qwen/Qwen1.5-1.8B)
