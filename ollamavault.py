#!/usr/bin/env python3
"""OllamaVault - Minimal local RAG Q&A CLI for Markdown and text folders using Ollama."""

import argparse
import json
import math
import os
import re
import urllib.request
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9åäöÅÄÖ_]{2,}", text.lower())


def load_chunks(root: str, chunk_size: int = 800) -> list[dict]:
    chunks = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith((".md", ".txt")):
                continue
            path = os.path.join(dirpath, fn)
            try:
                text = open(path, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for i in range(0, len(text), chunk_size):
                part = text[i : i + chunk_size].strip()
                if part:
                    chunks.append({"source": os.path.relpath(path, root), "text": part, "tokens": tokenize(part)})
    return chunks


def rank_chunks(query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    q_tokens = Counter(tokenize(query))
    if not q_tokens or not chunks:
        return chunks[:top_k]
    n_docs = len(chunks)
    df = Counter()
    for ch in chunks:
        for t in set(ch["tokens"]):
            df[t] += 1
    scored = []
    for ch in chunks:
        tf = Counter(ch["tokens"])
        score = sum(q_tokens[t] * tf[t] * math.log((n_docs + 1) / (df[t] + 1)) for t in q_tokens if t in tf)
        scored.append((score, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def ask_ollama(endpoint: str, model: str, prompt: str) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8")).get("response", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="OllamaVault - Offline Local RAG CLI")
    ap.add_argument("question", help="Question to ask about your local docs")
    ap.add_argument("--docs", default=".", help="Folder with .md/.txt files")
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model name")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11434", help="Ollama URL")
    args = ap.parse_args()

    chunks = load_chunks(args.docs)
    top = rank_chunks(args.question, chunks)
    context = "\n\n---\n\n".join(f"[{c['source']}]\n{c['text']}" for c in top)
    prompt = f"Answer concisely using only the context below.\n\nContext:\n{context}\n\nQuestion: {args.question}"
    print(ask_ollama(args.endpoint, args.model, prompt))


if __name__ == "__main__":
    main()
