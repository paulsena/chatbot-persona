# Phase 1: Prerequisites & Data Pipeline

## Prerequisites

### 1.1 Install Docker
```bash
# macOS
brew install --cask docker

# Linux
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
```

### 1.2 Install Ollama
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### 1.3 Pull Base Model
```bash
ollama pull mistral:7b-instruct-q4_K_M
```

**Verify:**
```bash
ollama run mistral:7b-instruct-q4_K_M "Hello"
```

---

## Project Setup

### 2.1 Create Directory Structure
```bash
mkdir -p ~/coding/chatbot-persona/{data,scripts,rag,lora,ui}
touch ~/coding/chatbot-persona/rag/__init__.py
cd ~/coding/chatbot-persona
```

### 2.2 Create requirements.txt
```
chromadb>=0.5.0
sentence-transformers>=3.0.0
ollama>=0.3.0
gradio>=4.0.0
```

### 2.3 Create Python Environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Discord Data Export

### 3.1 Get Discord Token

1. Open Discord in browser (discord.com)
2. Open Developer Tools (F12)
3. Go to Network tab
4. Send a message in any channel
5. Find request to `discord.com/api`
6. Look for `Authorization` header - that's your token

**Important**: Keep your token confidential. Using automation is against Discord TOS.

### 3.2 Get Channel ID

1. Enable Developer Mode: User Settings → Advanced → Developer Mode
2. Right-click the channel → Copy Channel ID

### 3.3 Export with DiscordChatExporter

```bash
docker run --rm -v $(pwd)/data:/out tyrrrz/discordchatexporter \
  export \
  -t "YOUR_TOKEN_HERE" \
  -c YOUR_CHANNEL_ID \
  -f Json \
  --include-threads \
  -o /out/discord_export.json
```

**Verify:**
```bash
python -c "import json; d=json.load(open('data/discord_export.json')); print(f'{len(d[\"messages\"])} messages')"
```

---

## Data Processing

### 4.1 Create scripts/parse_discord.py

```python
#!/usr/bin/env python3
"""Parse Discord JSON export into training format."""

import json
import argparse
import random
from pathlib import Path


def parse_discord_export(
    export_path: str,
    target_username: str,
    context_window: int = 5,
    min_response_length: int = 3
) -> list[dict]:
    """Extract conversation windows from Discord JSON export."""
    with open(export_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages = data.get('messages', [])
    corpus = []

    for i, msg in enumerate(messages):
        author = msg.get('author', {}).get('name', '')
        if author != target_username:
            continue

        content = msg.get('content', '').strip()

        # Filter criteria
        if not content or len(content.split()) < min_response_length:
            continue
        if content.startswith('http') or content.startswith('<'):
            continue

        # Get preceding context
        start_idx = max(0, i - context_window)
        context_msgs = messages[start_idx:i]

        context_lines = []
        for ctx_msg in context_msgs:
            ctx_author = ctx_msg.get('author', {}).get('name', 'Unknown')
            ctx_content = ctx_msg.get('content', '').strip()
            if ctx_content and not ctx_content.startswith('http'):
                context_lines.append(f"{ctx_author}: {ctx_content}")

        if context_lines:
            corpus.append({
                'context': '\n'.join(context_lines),
                'response': content,
                'timestamp': msg.get('timestamp', ''),
                'author': target_username
            })

    return corpus


def save_rag_corpus(corpus: list[dict], output_path: str) -> None:
    """Save corpus as JSONL for RAG."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in corpus:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved {len(corpus)} windows to {output_path}")


def save_lora_dataset(corpus: list[dict], target: str, train_path: str, val_path: str) -> None:
    """Convert to LoRA format and split."""
    pairs = [{
        "instruction": f"You are {target}. Respond naturally in their voice and style.",
        "input": item['context'],
        "output": item['response']
    } for item in corpus]

    random.shuffle(pairs)
    split_idx = int(len(pairs) * 0.9)

    with open(train_path, 'w') as f:
        for p in pairs[:split_idx]:
            f.write(json.dumps(p) + '\n')

    with open(val_path, 'w') as f:
        for p in pairs[split_idx:]:
            f.write(json.dumps(p) + '\n')

    print(f"Saved {split_idx} train, {len(pairs)-split_idx} val pairs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('export_path', help='Discord JSON export path')
    parser.add_argument('target_username', help='Username to mimic')
    parser.add_argument('--output-dir', '-o', default='./data')
    parser.add_argument('--context-window', '-c', type=int, default=5)
    args = parser.parse_args()

    corpus = parse_discord_export(
        args.export_path, args.target_username, args.context_window
    )

    if not corpus:
        print(f"ERROR: No data found for '{args.target_username}'")
        return

    print(f"\nFound {len(corpus)} conversation windows")
    avg_len = sum(len(c['response'].split()) for c in corpus) / len(corpus)
    print(f"Avg response: {avg_len:.1f} words")

    out = Path(args.output_dir)
    out.mkdir(exist_ok=True)

    save_rag_corpus(corpus, str(out / 'rag_corpus.jsonl'))
    save_lora_dataset(corpus, args.target_username,
                      str(out / 'train.jsonl'), str(out / 'val.jsonl'))


if __name__ == '__main__':
    main()
```

### 4.2 Run Parser

```bash
python scripts/parse_discord.py data/discord_export.json "TargetPersonName"
```

**Verify:**
```bash
wc -l data/rag_corpus.jsonl   # Should show 500+ lines
head -1 data/rag_corpus.jsonl | python -m json.tool  # Preview
```

---

## Verification Checklist

- [ ] Docker installed and running
- [ ] Ollama installed, Mistral model pulled
- [ ] Python venv created, dependencies installed
- [ ] Discord export successful (JSON file exists)
- [ ] Parser creates rag_corpus.jsonl, train.jsonl, val.jsonl
- [ ] At least 500 conversation windows extracted

---

## Next Steps

- **For RAG approach**: Continue to `PLAN-02-rag.md`
- **For LoRA approach**: Continue to `PLAN-03-lora.md`
