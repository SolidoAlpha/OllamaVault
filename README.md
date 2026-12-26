# OllamaVault

[![CI](https://github.com/SolidoAlpha/OllamaVault/actions/workflows/ci.yml/badge.svg)](https://github.com/SolidoAlpha/OllamaVault/actions/workflows/ci.yml)

Minimal, privacy-first **local RAG (Retrieval-Augmented Generation)** CLI for querying Markdown and text notes using **Ollama** — 100% offline, zero external vector DB required.

## Features
- **Pure Python Stdlib:** Fast TF-IDF chunk scoring with zero heavy dependencies.
- **Private by Design:** Documents and prompts stay on your local machine.
- **Model Agnostic:** Works with any local Ollama model (`qwen2.5`, `llama3.1`, `mistral`).

## Quick Start
```bash
python ollamavault.py --docs ./notes --model qwen2.5:7b "Summarize our deployment checklist"
```
