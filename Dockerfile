# syntax=docker/dockerfile:1.7
#
# Multi-stage build for the MMIR application.
#   stage 1 (builder)  — install Python deps, pre-fetch model + NLTK data
#   stage 2 (runtime)  — minimal slim image with only what's needed to serve
#
# Build:        docker build -t mmir:latest .
# Run UI:       docker run --rm -p 8501:8501 \
#                   -v "$PWD/data/cache:/app/data/cache:ro" \
#                   -v "$PWD/nih_data:/app/nih_data:ro" mmir:latest
# Run API:      docker run --rm -p 8000:8000 \
#                   -v "$PWD/data/cache:/app/data/cache:ro" \
#                   -v "$PWD/nih_data:/app/nih_data:ro" \
#                   mmir:latest mmir serve --host 0.0.0.0 --port 8000

# ============================================================================
# Stage 1 — builder
# ============================================================================
FROM python:3.13-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    NLTK_DATA=/opt/nltk-data

WORKDIR /app

# Compilers + git for any wheel that needs to build from source.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Copy source + metadata, then install. We copy the full package because
# setuptools' package discovery (`packages.find` in pyproject) needs to see
# every subpackage on the filesystem to register them as importable.
COPY pyproject.toml README.md ./
COPY mmir/ ./mmir/
RUN pip install .

# Pre-fetch model weights and NLTK corpora into the image so the first request
# doesn't pay the cold-start download.
RUN python - <<'PY'
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
SentenceTransformer("clip-ViT-B-32")
import nltk
for pkg in ("punkt_tab", "stopwords", "wordnet"):
    nltk.download(pkg, download_dir="/opt/nltk-data", quiet=True)
PY


# ============================================================================
# Stage 2 — runtime
# ============================================================================
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    NLTK_DATA=/opt/nltk-data \
    # Mirror the defaults from mmir._runtime so spawned subprocesses see them.
    KMP_DUPLICATE_LIB_OK=TRUE \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    # mmir.config (MMIR_* env vars) — match the directory layout we mount
    MMIR_PROJECT_ROOT=/app \
    MMIR_DATA_DIR=/app/data \
    MMIR_CACHE_DIR=/app/data/cache \
    MMIR_NIH_ROOT=/app/nih_data \
    MMIR_DEVICE=cpu \
    MMIR_API_HOST=0.0.0.0 \
    MMIR_API_PORT=8000

# Runtime-only system libs. libgomp1 = OpenMP runtime, curl for HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed deps + model/NLTK caches from the builder stage.
COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /opt/hf-cache /opt/hf-cache
COPY --from=builder /opt/nltk-data /opt/nltk-data

# Non-root user for runtime.
RUN useradd --create-home --uid 1000 mmir
WORKDIR /app

# Application source (already pip-installed in builder; copy for editable view).
COPY --chown=mmir:mmir pyproject.toml README.md ./
COPY --chown=mmir:mmir mmir/ ./mmir/

# Editable re-registration so /app/mmir is the canonical source.
RUN pip install --no-deps -e . \
    && mkdir -p /app/data/cache /app/nih_data \
    && chown -R mmir:mmir /app

USER mmir

EXPOSE 8000 8501

# Streamlit chat UI is the default. Override at `docker run` to switch:
#   docker run ... mmir:latest mmir serve --host 0.0.0.0 --port 8000
CMD ["mmir", "ui", "--host", "0.0.0.0", "--port", "8501"]
