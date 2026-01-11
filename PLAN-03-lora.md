# Phase 3: LoRA Fine-Tuning

**Prerequisites**: Complete `PLAN-01-data.md` first.

## Overview

```
Training Data → QLoRA Fine-tune → LoRA Adapter
                                      ↓
              Base Model + Adapter → Merged → GGUF → Ollama
```

---

## Training Environment Setup

### 1.1 Create Separate Virtual Environment

LoRA training has different dependencies than RAG inference.

```bash
cd ~/coding/chatbot-persona

# Create training-specific environment
python -m venv lora-env
source lora-env/bin/activate

# Install Unsloth (optimized for consumer GPUs)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps trl peft accelerate bitsandbytes
```

### 1.2 Verify CUDA

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## Training Script

### 2.1 Create lora/train.py

```python
#!/usr/bin/env python3
"""LoRA fine-tuning with Unsloth."""

from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# === Configuration ===
MODEL_NAME = "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"
OUTPUT_DIR = "./persona-lora"
MAX_SEQ_LENGTH = 2048

# LoRA hyperparameters (tuned for ~2K samples)
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# Training hyperparameters
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 4  # Effective batch = 8
LEARNING_RATE = 2e-4

# === Load Model ===
print("Loading base model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

# === Add LoRA Adapters ===
print("Adding LoRA adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)


def format_prompt(example):
    """Convert to Alpaca format."""
    return {"text": f"""### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""}


# === Load Data ===
print("Loading datasets...")
train_ds = load_dataset('json', data_files='./data/train.jsonl', split='train')
val_ds = load_dataset('json', data_files='./data/val.jsonl', split='train')

train_ds = train_ds.map(format_prompt)
val_ds = val_ds.map(format_prompt)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

# === Train ===
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_steps=10,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=True,
        optim="adamw_8bit",
    ),
)

print("\nStarting training...")
trainer.train()

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nAdapter saved to {OUTPUT_DIR}")
```

### 2.2 Run Training

```bash
source lora-env/bin/activate
python lora/train.py
```

**Monitor for overfitting:**
```
Epoch 1: train_loss=1.8, val_loss=1.9  ← Learning
Epoch 2: train_loss=1.2, val_loss=1.5  ← Good
Epoch 3: train_loss=0.5, val_loss=1.6  ← Starting to overfit
```

If val_loss increases while train_loss decreases → stop early, use earlier checkpoint.

---

## Export to GGUF

### 3.1 Create lora/export.py

```python
#!/usr/bin/env python3
"""Export LoRA adapter to GGUF for Ollama."""

from unsloth import FastLanguageModel

ADAPTER_PATH = "./persona-lora"
OUTPUT_PATH = "./persona-gguf"
QUANTIZATION = "q4_k_m"  # Options: q4_k_m, q5_k_m, q8_0

print("Loading adapter...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_PATH,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

print(f"Exporting to GGUF ({QUANTIZATION})...")
model.save_pretrained_gguf(OUTPUT_PATH, tokenizer, quantization_method=QUANTIZATION)

print(f"\nSaved to {OUTPUT_PATH}")
print("\nNext: Create Modelfile and import to Ollama")
```

### 3.2 Run Export

```bash
python lora/export.py
```

---

## Import to Ollama

### 4.1 Create Modelfile

```bash
cat > Modelfile << 'EOF'
FROM ./persona-gguf/unsloth.Q4_K_M.gguf

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_predict 150

SYSTEM "You are [PersonName]. Respond naturally as they would in Discord chat."
EOF
```

**Replace `[PersonName]` with the target persona.**

### 4.2 Create Ollama Model

```bash
ollama create persona-lora -f Modelfile
```

### 4.3 Test

```bash
ollama run persona-lora "hey what's up"
```

---

## LoRA Inference Script

### 5.1 Create lora/chat.py

```python
#!/usr/bin/env python3
"""Chat with fine-tuned LoRA model."""

import ollama

PERSONA_NAME = "TargetPersonName"  # Change this
MODEL = "persona-lora"


def chat(prompt: str) -> str:
    response = ollama.generate(
        model=MODEL,
        prompt=f"""### Instruction:
You are {PERSONA_NAME}. Respond naturally in their voice and style.

### Input:
{prompt}

### Response:
""",
        options={'temperature': 0.7, 'num_predict': 150}
    )
    return response['response'].strip()


if __name__ == '__main__':
    print(f"Chat with {PERSONA_NAME} (LoRA). Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_input or user_input.lower() in ['quit', 'exit']:
            break
        print(f"{PERSONA_NAME}: {chat(user_input)}\n")
```

---

## Hyperparameter Tuning Guide

| Parameter | Small Data (<1K) | Medium (1-3K) | Large (3K+) |
|-----------|------------------|---------------|-------------|
| LORA_R | 8 | 16 | 32 |
| EPOCHS | 2-3 | 3-4 | 3-5 |
| LEARNING_RATE | 1e-4 | 2e-4 | 2e-4 to 5e-4 |
| LORA_DROPOUT | 0.1 | 0.05 | 0 |

---

## Verification Checklist

- [ ] Unsloth environment created and CUDA working
- [ ] Training completes without OOM errors
- [ ] Val loss not significantly increasing (no severe overfit)
- [ ] GGUF export successful
- [ ] Ollama model created (`ollama list` shows it)
- [ ] Model responds to test prompts

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| OOM during training | Reduce BATCH_SIZE to 1, increase GRAD_ACCUM |
| Training too slow | Reduce MAX_SEQ_LENGTH to 1024 |
| Responses are gibberish | Reduce EPOCHS, increase LORA_DROPOUT |
| Too repetitive | Lower temperature, or train more |
| Forgot base knowledge | Lower LORA_R and EPOCHS |
| GGUF export fails | Try q8_0 quantization, check disk space |

---

## Cloud Alternative (Google Colab)

If local training hits memory issues:

```python
# In Colab with T4 GPU (free tier)
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Mount Drive and upload train.jsonl
from google.colab import drive
drive.mount('/content/drive')

# Run training script, download persona-gguf when done
```

Free Colab gives ~4 hours of T4 GPU - enough for LoRA training.

---

## Compare with RAG

After implementing both, test with same prompts:

```python
prompts = ["hey what's up", "wanna play games?", "lol", "what do you think"]

# Test both and compare which:
# - Captures vocabulary better
# - Handles novel topics better (RAG usually wins)
# - Feels more consistent
# - Has the right message length/style
```
