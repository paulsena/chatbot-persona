# Discord Persona Chatbot

A "Turing test" experiment: build a Discord chatbot that mimics a friend's texting style using their chat history.

## What It Does

1. Export Discord chat history via [DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter)
2. Process messages into training data
3. Deploy as chatbot via two different approaches

## Two Approaches

### RAG (Retrieval-Augmented Generation)
Embed chat history in a vector DB. At inference, retrieve similar past conversations as few-shot examples for the LLM.

| Pros | Cons |
|------|------|
| No training required | Requires retrieval pipeline |
| Easy to update (just add new messages) | May miss persona nuances |
| Handles novel topics via base model | Dependent on retrieval quality |
| Fast iteration | Larger inference context |

### LoRA (Low-Rank Adaptation)
Fine-tune a base model on the chat corpus to "bake in" the persona.

| Pros | Cons |
|------|------|
| Persona style embedded in weights | Requires GPU for training |
| Simpler inference (no retrieval) | Harder to update with new data |
| More consistent voice | Risk of overfitting |
| Lower inference latency | Training time investment |

## Learning Objectives

- **Data pipeline**: Discord export parsing, conversation windowing, train/val splits
- **RAG**: Embedding models, vector databases (ChromaDB), few-shot prompting
- **Fine-tuning**: LoRA/QLoRA, Unsloth, hyperparameter tuning, GGUF export
- **LLM inference**: Ollama, prompt engineering, temperature/sampling
- **Evaluation**: Subjective comparison, overfitting detection

## Tech Stack

| Component | Tool |
|-----------|------|
| LLM Inference | Ollama (Mistral 7B 4-bit) |
| Embeddings | all-MiniLM-L6-v2 |
| Vector DB | ChromaDB |
| Fine-tuning | Unsloth |
| UI | Gradio |

## Quick Start

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Parse Discord export
python scripts/parse_discord.py data/discord_export.json "FriendName"

# RAG chatbot
python app.py --persona "FriendName"

# LoRA training (separate env, requires GPU)
source lora-env/bin/activate
python lora/train.py
```

See `PLAN-*.md` files for detailed implementation guides.
