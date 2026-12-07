# Speculative Binary-Quantized RAG Server (`speculative-binary-rag`)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Framework-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

FastAPI Retrieval-Augmented Generation (RAG) server combining local ONNX MiniLM embeddings (`Xenova/all-MiniLM-L6-v2`), 1-bit FAISS binary vector indexing (`faiss.IndexBinaryFlat`), Unicode NFC normalization, speculative partial-query prefetching, and Groq inference (`llama3-8b-8192`).

---

## Architecture & Engineering Design

### 1. Offline Indexing & 1-Bit Binary Vector Compression (`backend/ingest.py`)
- **Embedding Model:** Local ONNX Runtime inference (`Xenova/all-MiniLM-L6-v2` with explicit `CPUExecutionProvider`) computing attention-masked mean pooling and $L_2$ normalization (`max_length=256`).
- **Unicode Normalization:** Applies `unicodedata.normalize('NFC', ...)` prior to tokenization to prevent diacritic and character-composition mismatches.
- **1-Bit Binary Quantization (`32x` vector compression):** Thresholds 384-D FP32 embeddings via `(emb > 0).astype(np.uint8)` and `np.packbits(..., axis=1)` into 48-byte binary codes indexed in **`faiss.IndexBinaryFlat(384)`**, paired with `orjson`-serialized metadata (`metadata.json`).
- **Dataset Hook:** Designed for 1,000-passage MS MARCO indexing (`backend/ingest.py` streams `ai4bharat/MSMARCO-XI`; note that Hugging Face Hub now exposes `ai4bharat/MSMARCO-XI` under `'default'` with Indic translation parquet splits rather than `'en'`).

### 2. Asynchronous Inference & Speculative Prefetch (`backend/server.py`)
- **Warmup Lifecycle:** Uses FastAPI `lifespan` management to preload ONNX Runtime sessions, `faiss_index.bin`, and a shared HTTP/2 `httpx.AsyncClient` connection pool (`winloop` supported when available).
- **Speculative Partial-Query Retrieval:** Supports `is_partial` streaming context prefetch alongside STT hallucination filtering (`[music]`, `[silence]`, short-utterance guards).
- **Parallel Safety & Timeout Circuit Breaker:** Dispatches `asyncio.create_task(check_toxicity(...))` concurrently with query embedding and FAISS Hamming search, calls Groq (`llama3-8b-8192`) via `GROQ_API_KEY`, and enforces a 2.0-second timeout fallback.

---

## Measured Local Benchmark (Retrieval-Only)

Measured locally on CPU (`ONNX Runtime CPUExecutionProvider` + `faiss.IndexBinaryFlat(384)`, excluding external Groq LLM network generation) over 1,000 English passages and 100 real queries streamed from `microsoft/ms_marco` (`v1.1`, `validation` split, `k=3`, 5 warmup queries):

| Metric | Measured Value |
| :--- | :--- |
| **Index Build Time (1,000 passages, batch size 32)** | `17.45 s` (`17.448 s`) |
| **Raw FP32 Vector Storage (`1000 x 384 x 4` bytes)** | `1,536,000 bytes` (`1,500.00 KiB`) |
| **Raw 1-Bit Binary Storage (`1000 x 48` bytes)** | `48,000 bytes` (`46.88 KiB`, `32.00x` compression) |
| **Serialized `faiss_index.bin` Disk Size** | `48,033 bytes` (`46.91 KiB`) |
| **End-to-End Retrieval Throughput (Embed + Pack + FAISS)** | `44.84 QPS` (`2.2301 s` for 100 queries) |
| **Retrieval Latency (Mean / p50 / p95)** | `22.28 ms` / `19.84 ms` / `37.03 ms` |
| **Recall@3 (100 MS MARCO Queries)** | `64 / 100` (`64.0%`) |

> **Scope Note:** This lightweight prototype indexes 1,000 passages with 1-bit `IndexBinaryFlat` and focuses on speculative partial-query prefetching. For full-scale hybrid retrieval experiments across 50,000 MS MARCO passages, a separate PyTorch/ONNX FP32 FAISS + SQLite BM25 pipeline is maintained separately.

---

## Project Structure

```plaintext
speculative-binary-rag/
├── backend/
│   ├── ingest.py         # ONNX embedding, NFC normalization & 1-bit FAISS binary indexer
│   ├── server.py         # FastAPI lifespan server, speculative prefetch & async toxicity/circuit-breaker
│   ├── main.py           # Service entrypoint (/health)
│   └── requirements.txt  # Python runtime dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/ahkharsha/speculative-binary-rag.git
cd speculative-binary-rag/backend
pip install -r requirements.txt
pip install datasets tokenizers huggingface_hub numpy

# 1. Build 1-bit binary FAISS index
python ingest.py

# 2. Configure Groq API key and start server
export GROQ_API_KEY="your_key_here"
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## License

Released under the [MIT License](./LICENSE).
