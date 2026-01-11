# Discord Persona Chatbot - Overview

Build a chatbot that mimics a specific person using their Discord chat history.

## Hardware & Requirements

- **GPU**: RTX 3070 8GB VRAM
- **Data**: ~2,000+ messages from Discord group chat
- **Cost**: $0 (all open-source, locally hosted)
- **Goal**: Fun/novelty + learning ML fundamentals

## Two Approaches

| Approach | Pros | Cons |
|----------|------|------|
| **RAG** | No training, easy updates, handles novel topics | Requires retrieval pipeline |
| **LoRA** | Persona "baked in", simpler inference | Training time, harder to update |

**Recommendation**: Implement both and compare results.

## Technology Stack

| Component | Selected | Why |
|-----------|----------|-----|
| Discord Export | [DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter) | Most popular, Docker support |
| LLM Inference | [Ollama](https://ollama.ai/) | Simple setup, perfect for hobby use |
| Base Model | Mistral 7B Instruct (4-bit) | Fits 8GB VRAM, Apache 2.0 |
| Embedding (RAG) | all-MiniLM-L6-v2 | Fast (<30ms), proven |
| Vector DB (RAG) | [ChromaDB](https://www.trychroma.com/) | Simple, sufficient for <10M vectors |
| Training (LoRA) | [Unsloth](https://unsloth.ai/) | 2-5x faster, 80% less VRAM |

## Project Structure

```
chatbot-persona/
├── data/
│   ├── discord_export.json      # Raw Discord export
│   ├── rag_corpus.jsonl         # Processed for RAG
│   ├── train.jsonl              # Processed for LoRA
│   └── val.jsonl                # LoRA validation set
├── scripts/
│   └── parse_discord.py         # Export → corpus
├── rag/                         # RAG implementation
├── lora/                        # LoRA implementation
├── ui/
│   └── gradio_app.py            # Web interface
├── docker-compose.yml
├── requirements.txt
└── app.py                       # CLI entrypoint
```

## Implementation Order

1. **PLAN-01-data.md** - Prerequisites, Discord export, data processing
2. **PLAN-02-rag.md** - RAG implementation (no training required)
3. **PLAN-03-lora.md** - LoRA fine-tuning (requires GPU training)
4. Compare results from both approaches
