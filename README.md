# 🏥 MMIR — Healthcare Multimodal Information Retrieval

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-00a393.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B.svg)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg)](https://www.docker.com/)

**MMIR** is a highly optimized, hybrid multimodal search engine designed for healthcare domains. It retrieves contextually relevant medical literature (from PubMed Central) and matching clinical radiographs (NIH chest X-rays) based on natural language queries. 

Simply type a clinical question (e.g., *"EGFR inhibitor toxicity"*), and the system returns the most relevant research papers alongside corresponding X-ray imagery in a single, unified search experience.

---

## ✨ Features & Architecture

This repository encapsulates the complete pipeline for ingesting, indexing, and retrieving multimodal data, featuring the winning approaches from our extensive model bake-off:

*   **Advanced Text Retrieval**: Two-stage retrieval using **BM25** (lexical exact-match) followed by a **Cross-Encoder** for deep semantic re-ranking.
*   **Cross-Modal Image Search**: Uses **CLIP** to map natural language queries directly to visual radiology features.
*   **True Multimodal Fusion**: A `fused` mode that ranks each PMC paper using both text **and** caption-side CLIP signal (calibrated, per-document late fusion).
*   **Medical-Domain Model Swap**: Flip one env var to swap in **S-PubMedBERT**, **MedCPT-Cross-Encoder**, and **BiomedCLIP** — all loaded behind the same interface (via `open_clip` for BiomedCLIP).
*   **Production Infrastructure**: Async FastAPI · Redis-backed result cache · Qdrant vector DB option · Prometheus telemetry on every stage · Score calibration (z-score / Platt scaling) instead of raw min-max.
*   **Multimodal RAG**: A `/summarize` endpoint that pipes retrieved papers + chest-X-ray images into **Claude** for a grounded answer with inline citations.
*   **Multi-Interface Support**: Streamlit chat UI · FastAPI REST API · Python CLI — all containerised.

---

## 🛠 Prerequisites & Data Setup

To run the application from scratch, you first need to download the raw datasets (PubMed Central XMLs and NIH Chest X-rays) and build the cache indexes. 

1. **Download the Data**: We provide an automated script that uses `kagglehub` to download the entire NIH dataset and scrapes the NCBI FTP for the PMC papers. Run:
   ```bash
   pip install kagglehub pandas
   python download_data.py
   ```
   *(This will automatically populate the `pmc_data/` and `nih_data/` directories. Note: the NIH dataset is ~40GB).*

2. **Build the Indexes**: Once the raw data is downloaded, generate the vector embeddings and BM25 indexes by running:
   ```bash
   python -m mmir.build
   ```
   *(This takes ~20 minutes on a standard CPU).*

*Note: The project's `.venv` already contains all required backend dependencies.*

---

## 🚀 Usage Guide

You can run MMIR in three different ways depending on your needs.

### 1. Chat UI (Recommended)
An interactive web interface featuring a chat thread, expandable paper cards, and X-ray thumbnail grids.

```bash
# Start the Streamlit UI
.venv/bin/mmir ui                    # opens http://localhost:8501
.venv/bin/mmir ui --port 9000        # run on a custom port
```

### 2. HTTP REST API
A FastAPI-powered backend for integration into other applications.

```bash
# Start the API server
.venv/bin/mmir serve                 # runs on http://localhost:8000
```
*API Documentation available at: `http://localhost:8000/docs`*

**Example API Request:**
```bash
curl -s -X POST http://localhost:8000/search \
    -H 'content-type: application/json' \
    -d '{"query":"chest x-ray cardiomegaly","k_papers":5,"k_images":5}' | jq
```

### 3. Command Line Interface (CLI)
For quick terminal-based searches and health checks.

```bash
.venv/bin/mmir search "chest x-ray pneumonia"
.venv/bin/mmir search "EGFR inhibitor lung cancer" --mode text --no-rerank
.venv/bin/mmir search "cardiomegaly" --mode fused --alpha 0.6 -k 5 -i 5
.venv/bin/mmir summarize "Does pleural effusion in elderly indicate heart failure?"
.venv/bin/mmir models                # show effective + domain + fallback models
.venv/bin/mmir health
```
*(Search modes supported: `text`, `dense`, `image`, `hybrid`, `fused`)*

---

## 🐳 Docker Deployment

The entire stack (API and UI) is containerized. Model weights and NLTK data are pre-fetched during the build process to eliminate cold-start downloads.

```bash
# 1. Build the images (~5-10 mins initial build)
docker compose build                 

# 2. Run the services
docker compose up ui                 # Start Chat UI only (http://localhost:8501)
docker compose up api                # Start API only (http://localhost:8000)
docker compose up                    # Start both services
```
*Note: The container bind-mounts the `data/cache/` and `nih_data/` directories from your host machine.*

---

## ⚙️ Configuration Variables

You can customize the application behavior by overriding these environment variables (or placing them in a `.env` file):

| Variable | Default Value | Description |
|---|---|---|
| `MMIR_CACHE_DIR` | `./data/cache` | Path to index caches |
| `MMIR_NIH_ROOT`  | `./nih_data` | Path to raw NIH images |
| `MMIR_SBERT_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Dense text embeddings |
| `MMIR_CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Text re-ranker |
| `MMIR_CLIP_MODEL` | `clip-ViT-B-32` | Cross-modal image embeddings |
| `MMIR_DEVICE` | `cpu` | Compute device (`cpu`, `cuda`, `mps`) |
| `MMIR_RERANK_CANDIDATES` | `50` | Top-K documents to pass to cross-encoder |

---

## 📂 Repository Structure

```text
mmir/
├── corpus/      # Data loaders (PMC XML parser + NIH image ingestor)
├── indexes/     # Vector & Sparse Indexes (BM25, SBERT, CLIP)
├── retrieval/   # Search pipelines (Text, Image, Late Fusion)
├── service.py   # Core MMIRService entry point
├── cli.py       # Terminal interface
├── api.py       # FastAPI application
└── ui.py        # Streamlit interface

tests/                      # Pytest suite (preprocessing + schema contracts)
MMIR_Assignment.ipynb       # Original research, model bake-offs, & analysis
Dockerfile / docker-compose # Containerization configuration
```

### 🧪 Running Tests
To verify data preprocessing and schema contracts:
```bash
.venv/bin/pytest -q
```
