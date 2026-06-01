# Production-Ready RAG Context Engine

> **A zero-cost, fully local Retrieval-Augmented Generation pipeline: enterprise documents → HuggingFace embeddings → ChromaDB vector store → semantic search with anti-hallucination threshold gating — now with a full chat UI. No API keys. No cloud costs. No data leaves your server.**

---

## Table of Contents

1. [Executive Overview](#1-executive-overview)
2. [System Architecture Topology](#2-system-architecture-topology)
3. [Financial & Business Outcome Impacts](#3-financial--business-outcome-impacts)
4. [Local Verification Runbook](#4-local-verification-runbook)
5. [Chat UI Guide](#5-chat-ui-guide)
6. [Query Reference](#6-query-reference)
7. [Configuration Reference](#7-configuration-reference)
8. [Extending the Engine](#8-extending-the-engine)

---

## 1. Executive Overview

### The $4.4 Billion Problem with Enterprise AI

Every major enterprise AI initiative faces the same fundamental tension: LLMs are extraordinarily capable, but they do not know your business. They do not know your Q4 revenue figures, your data retention policy, your security incident procedures, or your current product roadmap. The standard solution — fine-tuning a model on proprietary data — costs between $500K and $5M in compute, requires months of ML engineering effort, and produces a model that is already outdated by the time it ships.

Hallucination compounds this. A fine-tuned model confidently generating an incorrect retention period in a GDPR compliance response, or fabricating a financial figure in an investor inquiry, creates legal and reputational exposure that no business can afford.

### The RAG Solution: Ground Intelligence in Reality

Retrieval-Augmented Generation (RAG) solves both problems simultaneously. Instead of teaching the model your documents, you retrieve the relevant documents at query time and present them as verified context. The model's response is grounded in real, sourced text — not generated from statistical patterns.

The anti-hallucination gate is the engineering innovation that makes this safe for enterprise use. Every query result carries a cosine similarity score. If the best available match scores below the configured threshold, the engine returns a deterministic fallback — "Context Not Found in Enterprise Repositories" — rather than generating a creative answer from insufficient context.

### Why Local Matters for Enterprise

Every competitor's RAG product sends your documents to a cloud API for embedding. This means your Q4 financial projections, unreleased product roadmaps, legal contracts, and HIPAA-protected data transit through a third-party infrastructure. This engine eliminates that exposure entirely: the HuggingFace embedding model runs on your CPU, ChromaDB stores vectors on your disk, and your documents never leave your network perimeter.

---

## 2. System Architecture Topology

```
═══════════════════════════════════════════════════════════════════════════
                    RAG CONTEXT ENGINE — DATA PIPELINE
═══════════════════════════════════════════════════════════════════════════

INGESTION PIPELINE (ingest.py)
═══════════════════════════════

  data/raw/*.txt *.pdf *.docx *.csv *.json
         │
         ▼
  Text extraction → Sliding window chunker (500 tokens, 50 overlap)
         │
         ▼
  Metadata enrichment (source, category, date, chunk index)
         │
         ▼
  HuggingFace all-MiniLM-L6-v2 → 384-dim vectors (CPU, zero cost)
         │
         ▼
  ChromaDB persistent store (HNSW index, local disk)


QUERY PIPELINE (query.py / app.py)
════════════════════════════════════

  User query (CLI or Chat UI)
         │
         ▼
  Query embedding → ChromaDB nearest neighbor search
         │
         ▼
  ⚡ Anti-hallucination threshold gate
         │
  similarity >= threshold?
  YES → Structured results with source attribution
  NO  → "Context Not Found in Enterprise Repositories"


CHAT UI (app.py → http://localhost:8080)
══════════════════════════════════════════

  Browser → FastAPI backend → RAGQueryEngine → ChromaDB
         ↑
  Category filter + threshold slider + top-k selector
```

---

## 3. Financial & Business Outcome Impacts

| Business Outcome | Performance Target | Engineering Mechanism |
|---|---|---|
| **Data Privacy & Cost Security** | Sensitive documents never exit internal servers | HuggingFace model runs on CPU. ChromaDB persists to local disk. Zero network calls during embedding or retrieval. |
| **Hallucination Elimination** | 0% unauthorized hallucinated outputs below confidence gate | Cosine similarity threshold returns hardcoded fallback for low-confidence matches. No LLM creativity applied to insufficient context. |
| **Operational Knowledge Discovery** | Hyper-specific document references within seconds | HNSW index enables sub-100ms semantic search. Results carry exact source file, chunk position, and last-modified date. |
| **Fine-Tuning Cost Elimination** | Eliminates $500K-$5M model fine-tuning cost | New documents ingested in seconds — no retraining. Re-run `python ingest.py --file newdoc.pdf` and it is instantly searchable. |
| **Token Cost Elimination** | $0.00 embedding cost vs $2.00/1M tokens via OpenAI | `all-MiniLM-L6-v2` processes 2,000 tokens/second on CPU at zero cost. |

---

## 4. Local Verification Runbook

### Prerequisites

- Python 3.11+ installed
- ~2GB disk space (model cache + ChromaDB)
- No API keys required

### Step 1 — Install dependencies

```bash
cd rag-engine
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

pip install sentence-transformers chromadb langchain langchain-community \
  langchain-chroma langchain-huggingface langchain-text-splitters \
  pypdf python-docx tiktoken rich pydantic python-dotenv tqdm numpy \
  fastapi uvicorn
```

### Step 2 — Ingest documents

```bash
python ingest.py
```

Expected output:
```
✅ Ingestion Complete
   Documents processed : 5
   Total chunks stored : 21
   Collection size     : 21 vectors
   Processing time     : ~1s
```

### Step 3 — Launch the Chat UI

```bash
python app.py
```

Open **http://localhost:8080** in your browser.

### Step 4 — Test queries via CLI

```bash
python query.py "What is the data retention period for customer PII under GDPR?"
python query.py "What was Q4 2024 revenue and 2025 forecast?"
python query.py "What are the parental leave benefits?"
python query.py "What is the P1 incident escalation procedure?"
python query.py "What is the price of bananas on Mars?"   # Tests fallback gate
```

### Step 5 — Add your own documents

```bash
cp /path/to/your/document.pdf data/raw/
python ingest.py --file document.pdf
```

---

## 5. Chat UI Guide

Launch with `python app.py` then open **http://localhost:8080**.

### Left Sidebar

| Control | Description |
|---|---|
| Category filter | Scope queries to policy, finance, HR, security, or product documents only |
| Similarity threshold slider | Adjust the anti-hallucination gate (0.10 = loose, 0.90 = very strict) |
| Top-k selector | How many result chunks to retrieve (3, 5, or 10) |
| Suggested queries | Click any suggestion to fire it instantly |

### Chat Window

- Type any question and press **Enter** to search
- Results appear as cards showing: source file, category, similarity score, and text excerpt
- Queries below threshold show the yellow **"Context Not Found"** panel
- Query time is displayed on every response

### Threshold Calibration

| Threshold | Behaviour |
|---|---|
| 0.20 - 0.30 | Loose — returns loosely related content |
| 0.35 | Recommended default for structured enterprise documents |
| 0.50 - 0.65 | Strict — high confidence matches only |
| 0.70+ | Very strict — near-exact matches only |

> The `all-MiniLM-L6-v2` model scores structured documents (with headers and section numbers) at 35-65% similarity. Setting threshold above 0.65 will cause many valid queries to return the fallback response.

---

## 6. Query Reference

```bash
# Basic query
python query.py "your question here"

# Scoped to a category
python query.py "GDPR retention requirements" --category policy

# Adjust threshold
python query.py "revenue forecast" --threshold 0.35

# More results
python query.py "incident response" --top-k 10

# Full document text
python query.py "parental leave policy" --verbose

# JSON output for API integration
python query.py "data retention" --json

# Interactive REPL
python query.py --interactive

# Benchmark all test queries
python query.py --benchmark
```

---

## 7. Configuration Reference

All settings in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model name |
| `CHUNK_SIZE` | `500` | Tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap tokens between chunks |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine similarity to return result |
| `TOP_K` | `5` | Maximum results per query |
| `COLLECTION_NAME` | `enterprise_knowledge_base` | ChromaDB collection |

---

## 8. Extending the Engine

### Connect to a real LLM for generative answers

```python
from query import RAGQueryEngine

engine = RAGQueryEngine()
result = engine.search("What is our data retention policy?")

if result.found:
    context = "\n\n".join([r["document"] for r in result.results])
    prompt  = f"Based only on this context:\n{context}\n\nAnswer: {result.query}"
    # Pass prompt to OpenAI, Anthropic, or local Ollama
```

### Deploy as a REST API

The `app.py` FastAPI server already exposes:
- `POST /api/query` — semantic search endpoint
- `GET /api/stats` — collection statistics
- `GET /` — Chat UI

### Use a higher-accuracy model

In `config.py`:
```python
model_name: str = "sentence-transformers/all-mpnet-base-v2"
```
Then re-ingest: `python ingest.py --reset`

---

*Built with LangChain · HuggingFace Transformers · ChromaDB · FastAPI · sentence-transformers · Python 3.11*
