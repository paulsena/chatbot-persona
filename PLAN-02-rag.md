# Phase 2: RAG Implementation

**Prerequisites**: Complete `PLAN-01-data.md` first.

## Overview

```
User Input → Embed → Search ChromaDB → Retrieve similar contexts
                                              ↓
                        Few-shot prompt + Mistral 7B → Response
```

---

## Setup ChromaDB

### 1.1 Create docker-compose.yml

```yaml
version: '3.8'

services:
  chromadb:
    image: chromadb/chroma:latest
    container_name: persona-chromadb
    ports:
      - "8000:8000"
    volumes:
      - ./chroma_data:/chroma/chroma
    environment:
      - ANONYMIZED_TELEMETRY=False
    restart: unless-stopped
```

### 1.2 Start ChromaDB

```bash
docker compose up -d
```

**Verify:**
```bash
curl http://localhost:8000/api/v1/heartbeat
```

---

## Vector Store Module

### 2.1 Create rag/vector_store.py

```python
"""ChromaDB vector store for persona contexts."""

import json
import chromadb
from sentence_transformers import SentenceTransformer


class PersonaVectorStore:
    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "persona",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = SentenceTransformer(embedding_model)

    def add_corpus(self, corpus_path: str) -> None:
        """Ingest JSONL corpus into vector store."""
        contexts, responses, ids = [], [], []

        with open(corpus_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                item = json.loads(line)
                contexts.append(item['context'])
                responses.append(item['response'])
                ids.append(f"conv_{i}")

        print(f"Embedding {len(contexts)} contexts...")
        embeddings = self.embedder.encode(
            contexts, show_progress_bar=True, convert_to_numpy=True
        ).tolist()

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contexts,
            metadatas=[{"response": r} for r in responses]
        )
        print(f"Added {len(contexts)} items")

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Retrieve similar contexts."""
        query_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(query_embeddings=query_emb, n_results=k)

        return [{
            'context': results['documents'][0][i],
            'response': results['metadatas'][0][i]['response'],
            'distance': results['distances'][0][i] if 'distances' in results else None
        } for i in range(len(results['ids'][0]))]

    def count(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name="persona", metadata={"hnsw:space": "cosine"}
        )
```

---

## Chatbot Module

### 3.1 Create rag/chatbot.py

```python
"""RAG-powered persona chatbot."""

import ollama


class PersonaChatbot:
    def __init__(
        self,
        persona_name: str,
        vector_store,
        model: str = "mistral:7b-instruct-q4_K_M",
        num_examples: int = 3,
        temperature: float = 0.7
    ):
        self.persona_name = persona_name
        self.store = vector_store
        self.model = model
        self.num_examples = num_examples
        self.temperature = temperature

    def _build_prompt(self, user_input: str, examples: list[dict]) -> str:
        example_text = ""
        for i, ex in enumerate(examples, 1):
            example_text += f"\n[Example {i}]\nContext:\n{ex['context']}\n"
            example_text += f"{self.persona_name}: {ex['response']}\n"

        return f"""You are {self.persona_name}. Respond exactly as they would.

Match their style:
- Use their vocabulary, slang, expressions
- Match their message length and punctuation
- Use emojis only if they do
{example_text}

Now respond as {self.persona_name}:
{user_input}

{self.persona_name}:"""

    def chat(self, user_input: str) -> str:
        examples = self.store.search(user_input, k=self.num_examples)
        prompt = self._build_prompt(user_input, examples)

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={
                'temperature': self.temperature,
                'top_p': 0.9,
                'num_predict': 150,
                'stop': ['\n\n', 'User:', '[Example']
            }
        )
        return response['response'].strip()
```

---

## CLI Application

### 4.1 Create app.py

```python
#!/usr/bin/env python3
"""CLI for persona chatbot."""

import argparse
from rag.vector_store import PersonaVectorStore
from rag.chatbot import PersonaChatbot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--persona', '-p', required=True)
    parser.add_argument('--corpus', '-c', default='./data/rag_corpus.jsonl')
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--model', '-m', default='mistral:7b-instruct-q4_K_M')
    args = parser.parse_args()

    print("Loading vector store...")
    store = PersonaVectorStore()

    if args.rebuild or store.count() == 0:
        if args.rebuild:
            store.clear()
        print("Building from corpus...")
        store.add_corpus(args.corpus)

    print(f"Store has {store.count()} items")

    bot = PersonaChatbot(args.persona, store, model=args.model)
    print(f"\nChat with {bot.persona_name}! (type 'quit' to exit)\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_input or user_input.lower() in ['quit', 'exit', 'q']:
            break
        print(f"{bot.persona_name}: {bot.chat(user_input)}\n")


if __name__ == '__main__':
    main()
```

---

## Web UI

### 5.1 Create ui/gradio_app.py

```python
#!/usr/bin/env python3
"""Gradio web interface."""

import argparse
import gradio as gr
from rag.vector_store import PersonaVectorStore
from rag.chatbot import PersonaChatbot


def create_app(persona_name: str, corpus_path: str, model: str):
    store = PersonaVectorStore()
    if store.count() == 0:
        store.add_corpus(corpus_path)

    bot = PersonaChatbot(persona_name, store, model=model)

    def respond(message: str, history: list) -> str:
        return bot.chat(message)

    return gr.ChatInterface(
        fn=respond,
        title=f"Chat with {persona_name}",
        description="RAG-powered persona chatbot",
        examples=["hey what's up", "wanna hang out?", "what do you think?"],
        theme=gr.themes.Soft()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--persona', '-p', required=True)
    parser.add_argument('--corpus', '-c', default='./data/rag_corpus.jsonl')
    parser.add_argument('--model', '-m', default='mistral:7b-instruct-q4_K_M')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()

    demo = create_app(args.persona, args.corpus, args.model)
    demo.launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == '__main__':
    main()
```

---

## Run RAG Chatbot

```bash
# Activate environment
source venv/bin/activate

# CLI mode (first run builds vector store)
python app.py --persona "TargetPersonName" --rebuild

# Web UI mode
python ui/gradio_app.py --persona "TargetPersonName"
# Open http://localhost:7860
```

---

## Verification Checklist

- [ ] ChromaDB container running (`docker ps`)
- [ ] Vector store populated with embeddings
- [ ] CLI chatbot responds to prompts
- [ ] Web UI launches and works
- [ ] Responses capture some of the persona's style

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| ChromaDB connection refused | `docker compose up -d` |
| Ollama not responding | `ollama serve` |
| Slow first response | Embedding model downloading |
| Generic responses | Try more examples (`num_examples=5`) |

---

## Next Steps

- Compare with LoRA approach: `PLAN-03-lora.md`
- Tune `num_examples` and `temperature` for better results
- Try different embedding models (bge-m3 for better quality)
