# MMIR — Detailed Project Documentation

A complete walkthrough of the system: what every module does, how every
pipeline works end-to-end, why each design call was made, and how to operate
the application in production.

Remains as the experimental log; the modular Python package (`mmir/`) is the
production artefact.

---

## Contents

1. [What this is and why](#1-what-this-is-and-why)
2. [High-level architecture](#2-high-level-architecture)
3. [Data + control flow](#3-data--control-flow)
4. [Module reference](#4-module-reference)
5. [Pipeline deep dives](#5-pipeline-deep-dives)
6. [Production engineering](#6-production-engineering)
7. [Key design decisions and trade-offs](#7-key-design-decisions-and-trade-offs)
8. [Operating the system](#8-operating-the-system)
9. [Failure modes and recovery](#9-failure-modes-and-recovery)
10. [Roadmap](#10-roadmap)

---

## 1. What this is and why

**MMIR (Multimodal Information Retrieval)** is a hybrid search engine over two
heterogeneous medical corpora:

| Corpus | Size | Content | Identifier |
|---|---|---|---|
| **PubMed Central (PMC)** | ~30,500 articles | Title + abstract + figure captions | PMC ID |
| **NIH Chest X-ray** | ~35,000 PNGs | Chest radiographs + 14-class finding labels | Filename |

A clinician asks one natural-language question and the system returns:

- The most relevant **research papers** from PMC, and
- The most relevant **chest X-ray images** from the NIH dataset,
- Optionally **synthesised together** into a grounded answer with citations
  (multimodal RAG).

The original assignment built this in a notebook. This repo extracts the
winning approaches from that bake-off (BM25 → CrossEncoder for text, CLIP for
cross-modal images), drops the alternatives that lost, and re-implements the
result as a modular Python application with three transports (CLI, FastAPI,
Streamlit), production-grade infrastructure (Redis, Qdrant, Prometheus,
async), and a multimodal RAG endpoint backed by Claude.

---

## 2. High-level architecture

```
                                ┌──────────────────────────┐
                                │       Transports          │
                                │  ┌───────┐  ┌────────┐  ┌──────────┐
                                │  │  CLI  │  │ FastAPI│  │ Streamlit│
                                │  └───┬───┘  └────┬───┘  └────┬─────┘
                                │      │           │           │
                                └──────┼───────────┼───────────┼────────┘
                                       │           │           │
                                       ▼           ▼           ▼
                                  ┌─────────────────────────────────┐
                                  │           MMIRService           │
                                  │  search() · asearch() · health  │
                                  │       · summarize() (RAG)       │
                                  └──────┬──────────────┬───────────┘
                                         │              │
                            ┌────────────▼─────┐   ┌────▼──────────┐
                            │   Retrieval      │   │  RAG (Claude)  │
                            │  ┌────────────┐  │   │                │
                            │  │ TextRetr.  │  │   │ vision-language│
                            │  │ ImageRetr. │  │   │  synthesis     │
                            │  │ Multimodal │  │   └────────────────┘
                            │  └─────┬──────┘  │
                            │        │         │
                            │   Calibration    │
                            │  ┌────────────┐  │
                            │  │ z-score /  │  │
                            │  │   Platt    │  │
                            │  └────────────┘  │
                            └────────┬─────────┘
                                     │
              ┌──────────────────────┼───────────────────────────┐
              │                      ▼                           │
              │              ┌───────────────┐                   │
              │              │ VectorStore   │                   │
              │              │  (interface)  │                   │
              │              └───┬───────┬───┘                   │
              │                  │       │                       │
              │       ┌──────────▼──┐ ┌──▼─────────────┐         │
              │       │ FAISSStore  │ │ QdrantStore    │         │
              │       │ (in-process)│ │ (remote vec DB)│         │
              │       └──────┬──────┘ └────────┬───────┘         │
              │              │                 │                 │
              │ ┌────────────▼─────────────────▼────────────┐    │
              │ │           Indexes (4 modalities)           │    │
              │ │  Sparse · Dense · Image · Captions         │    │
              │ └────────────────────┬───────────────────────┘    │
              │                      │                            │
              │              ┌───────▼────────┐                   │
              │              │     Cache      │                   │
              │              │ Redis ↔ LRU    │                   │
              │              └────────────────┘                   │
              │                                                   │
              │       Telemetry (Prometheus) — every stage        │
              └───────────────────────────────────────────────────┘
                                     │
                          ┌──────────▼──────────┐
                          │   Source corpora    │
                          │  PMC XML · NIH PNG  │
                          └─────────────────────┘
```

Three architectural promises hold across every layer:

1. **Every transport routes through `MMIRService`.** No business logic lives
   in CLI / FastAPI / Streamlit — they're just adapters.
2. **Every modality goes through `VectorStore`.** Retrieval code never
   imports `faiss` or `qdrant_client` directly; swapping backends is a config
   change.
3. **Every external dep is optional.** Redis missing? Fall back to LRU. Qdrant
   missing? Fall back to FAISS. Anthropic key missing? Disable `/summarize`.
   The default install has zero external runtime dependencies beyond the
   model weights.

---

## 3. Data + control flow

### 3.1 Offline (build-time)

```
PMC XMLs ─┐
          │  ingest_pmc_corpus()
          ▼
   corpus.jsonl ──► tokenise ──► BM25 (bm25.pkl)
          │
          ├──► SBERT.encode ──► sbert_embeddings.npy
          │
          └──► extract figure captions ──► CLIP.encode ──► clip_caption_embeddings.npy

NIH PNGs ──► load_nih_index + CLIP.encode ──► clip_image_embeddings.npy
                                                                       │
                                                                       ▼
                                                        calibration.json (z-score)
```

Every step is **idempotent**: each writes a single artefact under
`data/cache/` and is skipped if that artefact already exists. Re-running
`mmir.build` after adding new data only re-encodes what's missing.

### 3.2 Online (query-time)

```
                        ┌────────── search ──────────┐
user query ─────►  ┌────┴────┐                  ┌────┴────┐
                   │  cache  │── hit ──► result │ cache.set
                   │  (Redis)│                  └────┬────┘
                   └────┬────┘                       │
                        │ miss                       │
                        ▼                            │
                  ┌─────────────┐                    │
                  │ TextRetriev.│ ─► BM25/Dense ─►   │
                  │  ↳ CrossEnc │                    │
                  └──────┬──────┘                    │
                         │                           │
                  ┌──────▼──────┐                    │
                  │ ImageRetrv. │ ─► CLIP ────►      │
                  └──────┬──────┘                    │
                         │                           │
                  ┌──────▼──────┐                    │
                  │  Multimodal │ ─► per-doc fusion  │
                  │  (FUSED)    │   text + caption   │
                  └──────┬──────┘                    │
                         ▼                           │
                  ┌─────────────┐                    │
                  │  Calibrate  │ z-score / Platt    │
                  └──────┬──────┘                    │
                         │                           │
                         ▼                           │
                  SearchResult ──────────────────────┘
                         │
                  (optional)
                         ▼
                  ┌──────────────┐
                  │ RAG (Claude) │ ─► answer + citations
                  └──────────────┘
```

Every stage observes a Prometheus histogram so we can see exactly where the
latency went.

---

## 4. Module reference

The package is split along a clean boundary: corpus → indexes → retrieval →
service → transport. Each module has one responsibility.

### 4.1 `mmir._runtime` — environment setup

The first thing the package imports. Sets `KMP_DUPLICATE_LIB_OK=TRUE`, pins
`OMP_NUM_THREADS=1` across MKL / VECLIB / NUMEXPR, and globally enters the
joblib threading backend. **Why this matters:** without these, `SBERT.encode`
deadlocks the first time it's called after a FAISS index is built on macOS —
two OpenMP runtimes in the same process race for the same thread pool and
neither makes progress. This was the most painful bug of the project to find.

### 4.2 `mmir.config` — typed settings

A pydantic `BaseSettings` class. Every knob the application has — paths,
model names, vector store backend, Redis URL, Anthropic key, fusion alpha,
calibration mode — is a field here, overridable by `MMIR_*` env vars. Other
modules import `settings` directly so test code can monkey-patch it without
threading it through constructors.

Notable enums:
- `VectorStoreBackend` — `FAISS` or `QDRANT`
- `NormalizationMode` — `NONE` / `MINMAX` / `ZSCORE` / `PLATT`

### 4.3 `mmir.logging_config` — structured logs

Configures the root logger once. Quiets `httpx`, `urllib3`, `transformers`,
and friends to WARNING so the relevant signal isn't drowned. Idempotent —
safe to call from every entry point.

### 4.4 `mmir.exceptions` — domain errors

Three exception types: `MMIRError` (base), `IndexNotBuiltError` (cache
missing), `CorpusNotFoundError` (raw data missing). FastAPI exception
handlers map these to specific HTTP status codes (503 for "build first", 500
for everything else).

### 4.5 `mmir.schemas` — public API contract

Pydantic v2 models for every payload that crosses a process boundary:

| Schema | Direction | Used by |
|---|---|---|
| `SearchRequest` / `SearchResult` | input / output | `/search`, CLI, UI |
| `RAGRequest` / `RAGResponse` | input / output | `/summarize` |
| `RAGCitation` | nested in response | LLM-cited sources |
| `PaperHit`, `ImageHit` | nested | result items |
| `HealthResponse` | output | `/health` |
| `SearchMode` enum | input | `text`, `dense`, `image`, `hybrid`, `fused` |

These are the contract — they show up in the auto-generated OpenAPI docs and
must stay backwards-compatible.

### 4.6 `mmir.preprocessing` — tokenisation

`Preprocessor.tokenize(text)`: lowercase → regex extract → drop length-1
tokens → drop NLTK English stopwords + biomedical extras (`fig`, `et`, `al`,
`patient`, …) → WordNet lemmatize. Lemmatising (not stemming) keeps drug
names intact while folding "studies → study". The biomedical stoplist is
hand-curated from notebook experiments where common boilerplate dominated
the IDF.

### 4.7 `mmir.models` — singleton loaders

Three `@lru_cache(maxsize=1)` factories: `sbert()`, `cross_encoder()`,
`clip()`. They respect `settings.effective_sbert_model` and
`effective_clip_model`, which switch to medical-domain models when
`MMIR_USE_DOMAIN_MODELS=true`:

| Default (general) | Domain (medical) |
|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `pritamdeka/S-PubMedBert-MS-MARCO` |
| `clip-ViT-B-32` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |

Falls back gracefully to the general models if the domain weights can't be
loaded — the production path keeps working while a model migration happens.

### 4.8 `mmir.corpus.pmc` — PMC ingest

`parse_pmc_xml(path)` uses `lxml`/stdlib `xml.etree` to extract title,
abstract, journal, year, and every `<fig>` with its caption. Tables, math
elements, and reference markers are stripped. Output is a stable `Document`
dataclass.

`ingest_pmc_corpus(dirs, out_jsonl)` walks the configured PMC directories,
parses each file, and writes one JSON record per line — append-only so a
crash mid-build doesn't lose progress. `load_corpus(jsonl_path)` re-hydrates
the same objects on the way back in.

### 4.9 `mmir.corpus.nih` — NIH X-ray index

Builds a `{filename → NIHImage}` map by reading `Data_Entry_2017.csv` and
intersecting it with the PNGs actually present in the configured folders.
Each `NIHImage` carries `filename`, `path`, and `frozenset[str]` of NIH
finding labels — those labels are the ground truth for the image-retrieval
evaluation. Frozenset lets the type hash for downstream caching.

### 4.10 `mmir.indexes.vector_store` — backend abstraction

The most important new abstraction in this revision. `VectorStore` is an ABC
with three methods: `search(query, k, filter) → list[VectorHit]`, `count()`,
`is_ready()`.

- **`FAISSStore`** — embeddings in a `IndexFlatIP` (cosine via L2-normalised
  vectors + inner product). Persists `{prefix}_embeddings.npy` and
  `{prefix}_ids.json` (or `_keys.json` for legacy compat). Trades horizontal
  scale for sub-millisecond latency and zero network hops.

- **`QdrantStore`** — pushes vectors to a Qdrant collection, talks to the
  server for retrieval. Lazy-imports `qdrant_client` so the package works
  without it.

The factory `make_store(prefix, name, qdrant_collection, cache_dir)` returns
whichever backend `settings.vector_store` selects. **Every index module
(`dense.py`, `image.py`, `caption.py`) consumes only the `VectorStore`
interface** — they never know which backend they're hitting.

### 4.11 `mmir.indexes.sparse` — BM25

Wraps `rank_bm25.BM25Okapi` with cache I/O. Tokenises documents through the
same `Preprocessor` that handles queries, so the vocabulary matches exactly.

### 4.12 `mmir.indexes.dense` — SBERT + FAISS/Qdrant

Builds (encode → L2-normalise → store) and loads via `make_store`. The cosine
search is an inner-product search on unit vectors — equivalent and slightly
faster than wrapping `IndexFlatL2`.

### 4.13 `mmir.indexes.image` — CLIP cross-modal images

Same shape as `dense.py` but encodes images with CLIP's image tower. The id
space is filenames (PNG basename), which is also the join key in
`mmir.corpus.nih`.

### 4.14 `mmir.indexes.caption` — CLIP figure captions *(new)*

The other half of true multimodal fusion. Each PMC paper has zero or more
figure captions. We encode every caption with CLIP's text tower and store
them with id `{pmcid}::{fig_idx}`. At query time:

- `search(query, k)` returns `(pmcid, fig_idx, score)` triples.
- `best_score_per_doc(query, candidate_pmcids)` pools the top-k captions,
  groups by pmcid, returns the max per paper.

That per-paper max becomes the *image-side* score in the fused ranking. It's
fast (one CLIP encode + a FAISS top-k) and grounded — the score reflects
whether the paper has a figure caption that semantically matches the query.

### 4.15 `mmir.retrieval.reranker` — cross-encoder

Stateless wrapper around the `CrossEncoder.predict` call. Takes
`[(Document, score), ...]` and produces `[(Document, ce_score), ...]` sorted
descending. The cross-encoder re-reads the query+doc jointly, catching the
"lexically on-topic but semantically off-target" docs that BM25 lets through.

### 4.16 `mmir.retrieval.text` — two-stage text pipeline

`TextRetriever.retrieve(query, k, candidates=50, rerank=True, use_dense=False)`:

1. First stage — BM25 (or SBERT if `use_dense=True`) → top-`candidates`.
2. Resolve PMC IDs to `Document` objects.
3. If `rerank=True`, second stage — cross-encoder over the top-`candidates`,
   keep top-k.

The "retriever label" returned alongside each hit (`"BM25→CE"`, `"Dense"`,
…) flows through to the `PaperHit.retriever` field so the UI can show
provenance per result.

### 4.17 `mmir.retrieval.image` — cross-modal image search

`ImageRetriever.retrieve(query, k)`: thin wrapper around `ImageIndex.search`
that resolves filename → `NIHImage` so the labels travel with the result.

### 4.18 `mmir.retrieval.multimodal` — two fusion strategies

Two distinct methods:

- **`per_document_fusion(query, k, candidates, rerank, alpha)`** — the
  production *true late fusion* path. For each text-stage candidate, computes
  both `text_score` (from BM25→CE) and `image_score` (from the caption index
  via `best_score_per_doc`). Both are calibrated to [0, 1] (z-score) and
  linearly combined: `fused = α · text + (1 - α) · image`. Result: a single
  unified ranking where the top docs are simultaneously textually relevant
  AND visually relevant.

- **`parallel_modalities(query, k_papers, k_images, rerank)`** — the
  dashboard view. Returns separate text and image result lists with no score
  reconciliation. Useful when the user really does want two independent
  result panes (the default UI hybrid mode).

### 4.19 `mmir.retrieval.normalization` — score calibration

Why we left batch min-max behind: a query that returns 10 all-bad docs
(raw scores 0.10–0.12) gets min-maxed to [0, 1] — the user sees a perfect
score for a terrible match. The replacements:

- **`ZScoreParams`** — global mean/std fitted at build time from a sample of
  the corpus's own self-similarity scores. Apply at query time:
  `σ((raw - μ) / σ)`. Stable across queries.
- **`PlattParams`** — `σ(a · raw + b)` with `a, b` fit by logistic regression
  on a labelled `(raw, relevance)` set. The gold standard when labels exist.

`CalibrationRegistry` persists per-retriever calibration in
`calibration.json`. `normalize_batch(scores, retriever, registry)` picks the
right calibrator based on `settings.normalization` and falls back to min-max
when no calibration is on disk yet — the app stays usable on a fresh install.

### 4.20 `mmir.retrieval.rag` — multimodal RAG synthesis

The synthesiser:
1. Builds a structured prompt with the top-k papers (title + abstract) and
   top-k images (filename + NIH labels), instructing Claude to cite every
   claim with `[PMCxxxx]` or `[img:filename]`.
2. Optionally attaches up to 2 actual images as base64 vision blocks so the
   VLM can reason on pixels, not just labels.
3. Calls Claude via the Anthropic SDK (`anthropic.Anthropic.messages.create`).
4. Parses citations back out of the response with regex; cross-references
   the IDs against the original retrieved list so hallucinated citations are
   silently dropped.

Three failure modes:
- No `ANTHROPIC_API_KEY` → `RAGUnavailable` → HTTP 503.
- Anthropic API error → `RAGError` → HTTP 502.
- No retrieved evidence → returns a stub "no evidence" answer (status 200).

### 4.21 `mmir.cache` — Redis + LRU

`Cache` exposes async `get_json/set_json` and `get_pickle/set_pickle`. Backend
selection is automatic:

1. If `MMIR_REDIS_URL` is set → `_RedisBackend` (async Redis client).
2. Else → `_LRUBackend` (in-process OrderedDict, bounded at 4096 entries).
3. Redis errors at runtime → log warning, degrade to no-cache (never raise).

Keys are SHA1 of the supplied parts so collisions are vanishingly unlikely
and key length stays bounded. `cache_lookups` counter labels every call by
`(namespace, hit|miss)` so we can see hit rates in Prometheus.

`get_sync/set_sync` wrap the async path in `asyncio.run` for CLI usage.

### 4.22 `mmir.telemetry` — Prometheus

Defines counters (`search_requests_total`, `cache_lookups_total`,
`rag_requests_total`, `errors_total`), histograms (`search_latency_seconds`,
`stage_latency_seconds`, `rag_latency_seconds`) and a gauge
(`indexed_documents`). All metrics are no-ops when `MMIR_ENABLE_METRICS=false`
or when the metric was already registered (idempotent re-import). The
`timer(metric, **labels)` context manager wraps any block in a histogram
observation.

The FastAPI app exposes `/metrics` in Prometheus exposition format; the
`infra/prometheus.yml` scrape config picks it up every 15s.

### 4.23 `mmir.service` — orchestrator

The only class that touches every other layer. Highlights:

- **Lazy loading.** `load_text()` and `load_images()` are idempotent — first
  call loads the relevant indexes, subsequent calls no-op. The Streamlit UI
  loads both eagerly at startup; the FastAPI app does the same in its
  `lifespan` handler so the first HTTP request isn't slow.
- **Cache-first.** Both `search` and `asearch` check the cache before doing
  any work. The cache key includes mode + k_papers + k_images + rerank +
  alpha so a settings change misses.
- **Mode dispatch.** A single `_search_impl` handles text / dense / image /
  hybrid / fused via straightforward branches and routes through the
  appropriate retriever.
- **Telemetry hooks.** Every modality stage and the overall search are
  wrapped in `timer(...)` blocks.
- **Async surface.** `asearch` wraps `_search_impl` in `asyncio.to_thread`
  so FastAPI's event loop never blocks during CPU-heavy inference.

### 4.24 `mmir.api` — async FastAPI

Endpoints:

| Method | Path | Body | Returns | Notes |
|---|---|---|---|---|
| GET | `/health`   | — | `HealthResponse` | index + cache + RAG flags |
| POST | `/search`  | `SearchRequest` | `SearchResult` | runs `asearch` |
| POST | `/summarize` | `RAGRequest` | `RAGResponse` | calls Claude |
| GET | `/image/{filename}` | — | PNG | inline image bytes |
| GET | `/metrics` | — | text/plain | Prometheus exposition |

Lifespan handler initialises `MMIRService` once, warms both text and image
indexes, and tears down cleanly. Exception handlers convert domain errors to
the right HTTP status. CORS is intentionally not enabled — turn it on at the
edge (nginx / cloud LB) for production.

### 4.25 `mmir.cli` — terminal

Subcommands:

- `mmir search "<query>"` — `-k`, `-i`, `--mode`, `--alpha`, `--no-rerank`,
  `--format human|json`.
- `mmir summarize "<query>"` — RAG synthesis path.
- `mmir health` — JSON dump of service state.
- `mmir serve` — boots uvicorn.
- `mmir ui` — boots Streamlit. Writes `~/.streamlit/credentials.toml` to
  suppress the first-run interactive email prompt.

### 4.26 `mmir.ui` — Streamlit chat

A chat thread with a sidebar of settings (mode, top-k, rerank, fusion α,
optional RAG toggle, starter queries, clear chat). The assistant message
renders paper cards (PMC ID, retriever, score, calibrated text/image
sub-scores when in FUSED mode, expandable abstract) and an X-ray thumbnail
grid (filename, score, NIH labels). When RAG is enabled, the synthesised
answer appears below the search results with inline citations.

### 4.27 `mmir.build` — one-shot index builder

A script with optional flags:

- `--skip-images` — skip CLIP image encoding (~10 min).
- `--skip-captions` — skip CLIP caption encoding (~5 min).
- `--skip-calibration` — skip z-score fitting.
- `--push-qdrant` — push every FAISS cache to a Qdrant collection.

Each stage checks for its output artefact and skips when present. Calibration
uses a self-similarity sample of the corpus's own embeddings as a
no-supervision-needed approximation of the expected score distribution.

---

## 5. Pipeline deep dives

### 5.1 Ingestion pipeline

```
PMC dir ─► glob("*.xml") ─► parse_pmc_xml() ─► Document ─► JSON line ─► corpus.jsonl
```

Stable, deterministic, append-only. Failures are logged at debug and the file
is skipped — one malformed XML doesn't kill the build. The output is the
single source of truth that every other index reads from.

### 5.2 Sparse (BM25) pipeline

```
corpus.jsonl ─► Document ─► preprocess(title + abstract) ─► tokens ─► BM25Okapi(k1, b) ─► bm25.pkl
```

`BM25Okapi` keeps the per-document term frequencies and IDF tables. At query
time, `BM25.get_scores(preprocess(query))` returns a numpy array of scores
across the full corpus; we keep the top-k via `np.argpartition`. Sub-second
latency on 30K docs.

### 5.3 Dense (SBERT) pipeline

```
title + abstract ─► SBERT.encode (batch=32) ─► L2-normalise ─► FAISS IndexFlatIP
                                                          │
                                                          └─► sbert_embeddings.npy
                                                                          │
                                                                          └─► (Qdrant push, optional)
```

Encoding ~30K docs takes ~3 min on CPU. The L2 normalisation makes inner
product equivalent to cosine. We store the normalised embeddings on disk so
loading is a single `np.load` — no re-normalisation needed.

### 5.4 Image (CLIP) pipeline

```
PNG ─► PIL.open + RGB convert ─► CLIP.encode (batch=16) ─► L2-norm ─► FAISS IndexFlatIP
                                                                  │
                                                                  └─► clip_image_embeddings.npy
```

CLIP image encoding is the heaviest step (~8 min for 35K X-rays on CPU).
We close PIL handles aggressively after each batch — without that, memory
balloons to ~6 GB.

### 5.5 Caption (CLIP-text) pipeline

```
Document.figures ─► (pmcid, fig_idx, caption[:250]) (capped at 4 per doc)
                                  │
                                  ▼
                            CLIP.encode (text tower)
                                  │
                                  ▼
                       FAISS IndexFlatIP, id = "{pmcid}::{fig_idx}"
```

Same model that encodes images encodes captions — that's the whole point of
CLIP's shared text/image space. At query time we encode the *query* with the
same model and search the caption index. Hits group back to papers via the
prefix in the id.

### 5.6 Calibration pipeline

```
sbert_embeddings.npy ─► sample 2000 vecs ─► self-similarity matrix
                                                       │
                                                       ▼
                                            upper triangle = score distribution
                                                       │
                                                       ▼
                                                ZScoreParams(mean, std)
                                                       │
                                                       └─► calibration.json
```

We use the corpus's own self-similarity as a proxy for "what scores look like
in this embedding space." The same procedure runs for caption embeddings.
This is a coarse approximation — a real production setup would fit Platt
scaling on a held-out labelled set — but it's stable and unsupervised.

### 5.7 Search pipeline (text mode)

```
query ─► preprocess ─► BM25.get_scores ─► top-50 ─► doc lookup ─► [Document, score]
                                                                       │
                                                                       ▼
                                                              CrossEncoder.predict
                                                                       │
                                                                       ▼
                                                                top-10 sorted ─► PaperHit[]
```

Cache key includes mode, k, rerank flag. Cache hit returns instantly with
`cache_hit=True`.

### 5.8 Search pipeline (image mode)

```
query ─► CLIP.encode (text) ─► FAISS top-k ─► filename ─► NIHImage(path, labels) ─► ImageHit[]
```

### 5.9 Search pipeline (fused mode)

```
       query
         │
  ┌──────┴───────────┐
  │                  │
  ▼                  ▼
TextRetriever  CaptionIndex.search(pool=200)
  (BM25→CE)         │
  candidates=50     │
  │                 │
  │      group by pmcid → max → best_score_per_doc
  │                                    │
  ▼                                    ▼
text_raw[]                       image_raw[]   (0 for missing)
  │                                    │
  ▼                                    ▼
z-score normalise              z-score normalise
  │                                    │
  └──────────────┬─────────────────────┘
                 │
                 ▼
       fused = α·text + (1-α)·image     ◄── one ranking per document
                 │
                 ▼
              top-k ─► PaperHit (with text_score + image_score)
```

The UI shows the calibrated sub-scores next to the fused score so users can
see WHY a paper ranked where it did.

### 5.10 RAG pipeline

```
query ─► svc.search(mode=HYBRID, k_papers=5, k_images=3)
                                │
                                ▼
                  papers + images + timings
                                │
                                ▼
              build_text_prompt(papers, images)
                                │
                                ▼
              attach top-2 images as base64 vision blocks
                                │
                                ▼
              Anthropic.messages.create(
                  system=_SYSTEM_PROMPT,
                  messages=[{"role": "user", "content": blocks}]
              )
                                │
                                ▼
                  ANSWER: ... [PMCxxxx]
                  USED_SOURCES: ...
                                │
                                ▼
              regex-parse [PMCxxx], [img:filename]
                                │
                                ▼
              cross-reference against retrieved list (drop hallucinated)
                                │
                                ▼
                          RAGResponse
```

The `temperature=0.0` default plus the strict "if the evidence doesn't answer
the question, say so" instruction make grounding fairly tight. We never let
the model invent paper IDs that weren't in the retrieved set.

---

## 6. Production engineering

### 6.1 Caching

A two-tier cache (`Cache` class). The cache key for search results is a SHA1
of `(query, mode, k_papers, k_images, rerank, alpha)` — the cache stores the
complete rendered `SearchResult` so a hit skips both retrieval AND model
inference. TTL defaults to 6 hours.

Why it matters: medical queries follow a power-law distribution (many doctors
hit the same common queries). Caching the result, not just the query
embedding, gives 50× speedup on cache hits.

### 6.2 Vector store abstraction

`make_store(prefix, name, qdrant_collection, cache_dir)` picks the backend
configured by `MMIR_VECTOR_STORE`. The retrieval code (`dense.py`,
`image.py`, `caption.py`) consumes only the `VectorStore` interface. Adding
a new backend (Milvus, Pinecone, pgvector) is one new class implementing
three methods.

### 6.3 Async I/O

`MMIRService.asearch` runs the CPU-heavy work in `asyncio.to_thread` so
FastAPI's event loop stays free to accept new connections. The Redis client
is `redis.asyncio` — non-blocking. Anthropic calls are run in a thread for
the same reason (the sync SDK is the simplest path; the call is dominated
by network latency anyway).

### 6.4 Telemetry

Five metrics families instrument every hot path:

- `mmir_search_requests_total{mode}` — request count.
- `mmir_search_latency_seconds{mode}` — end-to-end histogram.
- `mmir_stage_latency_seconds{stage}` — per-stage histograms
  (`text`, `image`, `fusion`).
- `mmir_cache_lookups_total{op,hit}` — cache hit rate per op.
- `mmir_rag_latency_seconds{model}` — RAG synthesis latency.

`docker compose --profile telemetry up` brings up Prometheus (scrapes the
API every 15s) and Grafana (anonymous editor for quick dashboards).

### 6.5 Configuration & secrets

Twelve-factor: every knob is an env var. `.env` at the project root works
for local dev (pydantic-settings auto-loads it). For production, mount
secrets (Anthropic key, Qdrant key) into the container at runtime, not into
the image.

### 6.6 Docker

Multi-stage:
1. **builder** — installs deps, pre-fetches model weights (~600 MB) and NLTK
   data into `/opt/hf-cache` and `/opt/nltk-data`.
2. **runtime** — python:3.13-slim, copies the installed site-packages and
   caches, drops to a non-root `mmir` user (UID 1000). Bind-mount the
   `data/cache/` and `nih_data/` volumes for read-only data access.

`docker-compose.yml` ships five services:
- `ui` (Streamlit), `api` (FastAPI), `redis`, `qdrant`, optional
  `prometheus` + `grafana` behind a `telemetry` profile, plus a `build`
  service behind a `build` profile for re-ingesting.

---

## 7. Key design decisions and trade-offs

### 7.1 BM25 → CrossEncoder for text (not pure dense)

Dense retrieval misses rare biomedical exact-match terms (`EGFR`, drug
acronyms, accession numbers). BM25 doesn't. The cross-encoder then rescues
the precision at the top of the list. Trading 30ms for a notable MAP
improvement is a good deal.

### 7.2 CLIP for cross-modal images (not caption-only)

Caption-only "multimodal" is really text-text retrieval — CLIP encoding the
image directly is what makes it cross-modal. Even on radiologist vocabulary
that CLIP doesn't handle well (cardiomegaly, atelectasis), the architecture
is sound; a domain-specific BioMedCLIP swap is a one-config change.

### 7.3 Late, not early, fusion

SBERT (384-d) and CLIP (512-d) live in different embedding spaces. Early
fusion (concatenate) would require a learnt projection layer to align them —
extra training, extra latency. Late fusion (calibrate then linearly combine)
gets most of the benefit without any of the training cost.

### 7.4 Z-score, not min-max, normalisation

Batch min-max distorts when query results are uniformly bad. Z-score uses
corpus statistics that don't depend on the current query, so a poor result
genuinely looks like a poor result. Platt scaling is even better when
labelled data is available — we expose it as a config option.

### 7.5 Per-document fusion as a *mode*, not the default

`HYBRID` (parallel) returns separate paper and X-ray lists — what most
clinicians actually want for an evidence dashboard. `FUSED` returns one
unified list — better for "rank papers by how relevant they are overall".
Both have a use case; we ship both.

### 7.6 Vector store as an interface, not a coupling

FAISS is fast and right for single-replica deployments. Qdrant is right for
multi-replica deployments. By making the retrieval code consume an interface,
neither choice is permanent.

### 7.7 Graceful degradation

Every external dependency is optional. The base install (no Redis, no
Qdrant, no Anthropic) works end-to-end with in-process caches, FAISS, and
disabled RAG. Each integration is a config flip away.

### 7.8 Async FastAPI, sync everything else

FastAPI is async because that's where concurrent client connections land.
Everything below it stays sync because the bottleneck is CPU-bound model
inference, not I/O — async-coloring all the way down would just add
overhead. The `asyncio.to_thread` bridge keeps the event loop responsive.

### 7.9 Streamlit, not a custom React SPA

For an internal medical research tool, Streamlit gets us a usable chat UI
in 200 lines. A SPA is a bigger engineering project than the search itself.
If we ever need that, the FastAPI API is already there to consume.

---

## 8. Operating the system

### 8.1 First-time setup

```bash
# Install
.venv/bin/pip install -e ".[dev]"

# Build indexes (one-time, ~25 min on CPU; idempotent)
.venv/bin/python -m mmir.build
```

### 8.2 Run locally

```bash
.venv/bin/mmir ui          # Streamlit chat on :8501
.venv/bin/mmir serve       # FastAPI on :8000
.venv/bin/mmir search "chest x-ray cardiomegaly" -k 5 -i 5
.venv/bin/mmir summarize "Does pleural effusion in elderly patients indicate heart failure?"
.venv/bin/mmir health
```

### 8.3 Run with Docker

```bash
docker compose build
docker compose up                  # ui + api + redis + qdrant
docker compose --profile telemetry up  # adds prometheus + grafana
docker compose --profile build run --rm build  # rebuild indexes
```

### 8.4 Switch backends

```bash
# Use Qdrant instead of FAISS
export MMIR_VECTOR_STORE=qdrant
export MMIR_QDRANT_URL=http://localhost:6333
.venv/bin/python -m mmir.build --push-qdrant
.venv/bin/mmir serve

# Use Redis cache instead of in-process LRU
export MMIR_REDIS_URL=redis://localhost:6379/0
.venv/bin/mmir serve

# Enable RAG
export MMIR_ANTHROPIC_API_KEY=sk-ant-...
.venv/bin/mmir summarize "..."

# Switch to medical-domain models
export MMIR_USE_DOMAIN_MODELS=true
.venv/bin/python -m mmir.build      # re-encode with the new model
.venv/bin/mmir serve
```

### 8.5 Monitor

- `http://localhost:9090` — Prometheus UI (query `mmir_search_latency_seconds`).
- `http://localhost:3000` — Grafana (anonymous editor).
- `curl localhost:8000/metrics` — raw exposition.
- `curl localhost:8000/health | jq` — index + cache + RAG status.

### 8.6 Tests

```bash
.venv/bin/pytest -q
```

22 unit tests cover preprocessing determinism, schema contracts, the
calibration math, the cache contract, and the FAISS store. Integration tests
that exercise the full model stack are skipped by default — they require the
cache to be built.

---

## 9. Failure modes and recovery

| Symptom | Likely cause | Recovery |
|---|---|---|
| `IndexNotBuiltError` on startup | `data/cache/` missing | Run `mmir build` |
| `RAGUnavailable` from `/summarize` | No `MMIR_ANTHROPIC_API_KEY` | Set the env var |
| SBERT.encode hangs forever (macOS) | OpenMP runtime conflict | `_runtime.py` should prevent this; verify env vars at process start |
| FAISS load fails on legacy ids file | Naming mismatch `_keys.json` vs `_ids.json` | Already handled; report as bug if it recurs |
| Redis connection refused | Redis down | Cache silently degrades to LRU; check logs |
| Qdrant collection empty | Forgot `--push-qdrant` | Rerun build with that flag |
| Cache returns stale results after settings change | Cache TTL not yet expired | Bump `MMIR_CACHE_NAMESPACE` or call FLUSHDB |
| First search request is slow (~10s) | Cold model load | Set `eager=True` (already the default) or call `/health` to warm up |

---

## 10. Roadmap

What's already real:

- ✅ Hybrid BM25 → CrossEncoder + CLIP cross-modal retrieval.
- ✅ True per-document text+caption late fusion (`FUSED` mode).
- ✅ Async FastAPI, Redis-backed cache, Prometheus telemetry.
- ✅ Vector store abstraction (FAISS + Qdrant).
- ✅ Multimodal RAG with Claude (text + image vision input, cited citations).
- ✅ Three transports (CLI, FastAPI, Streamlit), fully Docker-composable.

What's intentionally left for a follow-up:

- **Domain models** — BioMedCLIP and S-PubMedBERT are config-swappable but
  haven't been benchmarked on this corpus yet. Expected lift: large on
  radiologist-vocabulary queries, modest on general queries.
- **ONNX / Triton** — model export script + Triton client adapter would
  drop inference latency by 3–5×. The model singletons in `mmir.models` are
  the only file that would change.
- **Platt scaling with real labels** — the current z-score calibration is
  unsupervised. With a few hundred labelled `(query, doc, relevance)`
  triples we could fit a proper logistic calibrator per retriever.
- **Document-level grounding for RAG** — currently we hand Claude the
  abstract; richer grounding would chunk full bodies and embed each chunk.
- **Cross-modal fusion for NIH X-rays too** — right now X-rays are a
  parallel modality; we could attach them to their parent PMC papers when
  PMC figures look semantically similar to NIH images.
- **Auth** — service trusts its clients. In a real deployment, terminate
  TLS + JWT at an ingress and have FastAPI consume a Bearer header.

---

## Appendix A — file map

```
mmir/
├── __init__.py              # version, _runtime import
├── _runtime.py              # env vars + joblib (must import first)
├── config.py                # all settings
├── exceptions.py            # MMIRError, IndexNotBuiltError, CorpusNotFoundError
├── schemas.py               # public Pydantic models
├── logging_config.py        # structured logging
├── preprocessing.py         # tokeniser
├── models.py                # SBERT / CrossEncoder / CLIP singletons
├── cache.py                 # Redis + LRU
├── telemetry.py             # Prometheus
├── service.py               # MMIRService orchestrator
├── build.py                 # ingest + indexes (idempotent)
├── cli.py                   # `mmir search/summarize/health/serve/ui`
├── api.py                   # async FastAPI
├── ui.py                    # Streamlit chat
├── corpus/
│   ├── pmc.py               # PMC XML → Document
│   └── nih.py               # NIH X-ray index
├── indexes/
│   ├── vector_store.py      # interface + FAISS + Qdrant
│   ├── sparse.py            # BM25
│   ├── dense.py             # SBERT
│   ├── image.py             # CLIP image
│   └── caption.py           # CLIP captions (for fused mode)
└── retrieval/
    ├── reranker.py
    ├── text.py
    ├── image.py
    ├── multimodal.py        # parallel + per-doc fusion
    ├── normalization.py     # z-score + Platt
    └── rag.py               # Claude synthesis

infra/
└── prometheus.yml           # scrape config

tests/                       # pytest suite (22 tests)
Dockerfile                   # multi-stage build
docker-compose.yml           # ui, api, redis, qdrant, prometheus, grafana
MMIR_Assignment.ipynb        # original experimental log (kept verbatim)
README.md                    # quick-start
detailed_explaination.md     # THIS file
```

## Appendix B — env var reference

| Variable | Default | Purpose |
|---|---|---|
| `MMIR_PROJECT_ROOT` | `cwd` | Base path |
| `MMIR_DATA_DIR` | `./data` | Top-level data dir |
| `MMIR_CACHE_DIR` | `./data/cache` | Where index artefacts live |
| `MMIR_NIH_ROOT` | `./nih_data` | NIH X-ray root |
| `MMIR_SBERT_MODEL` | `…/all-MiniLM-L6-v2` | Generic SBERT model |
| `MMIR_CROSS_ENCODER_MODEL` | `…/ms-marco-MiniLM-L-6-v2` | Reranker |
| `MMIR_CLIP_MODEL` | `clip-ViT-B-32` | Generic CLIP |
| `MMIR_USE_DOMAIN_MODELS` | `false` | Switch to medical models |
| `MMIR_DOMAIN_TEXT_MODEL` | `…/S-PubMedBert-MS-MARCO` | Medical SBERT |
| `MMIR_DOMAIN_CLIP_MODEL` | `…/BiomedCLIP-…` | Medical CLIP |
| `MMIR_DEVICE` | `cpu` | `cpu` / `cuda` / `mps` |
| `MMIR_FUSION_ALPHA` | `0.5` | Default text weight |
| `MMIR_NORMALIZATION` | `zscore` | `none` / `minmax` / `zscore` / `platt` |
| `MMIR_RERANK_CANDIDATES` | `50` | Cross-encoder pool size |
| `MMIR_CAPTION_TOP_PER_DOC` | `4` | Captions kept per paper |
| `MMIR_VECTOR_STORE` | `faiss` | `faiss` / `qdrant` |
| `MMIR_QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `MMIR_QDRANT_API_KEY` | — | Optional |
| `MMIR_REDIS_URL` | unset | Redis endpoint; unset = LRU fallback |
| `MMIR_CACHE_TTL_SECONDS` | `21600` | 6h |
| `MMIR_CACHE_NAMESPACE` | `mmir` | Cache key prefix |
| `MMIR_ENABLE_METRICS` | `true` | Prometheus on/off |
| `MMIR_METRICS_NAMESPACE` | `mmir` | Metric prefix |
| `MMIR_ANTHROPIC_API_KEY` | unset | RAG synthesis credentials |
| `MMIR_RAG_MODEL` | `claude-haiku-4-5` | LLM for synthesis |
| `MMIR_RAG_MAX_TOKENS` | `1024` | Max response length |
| `MMIR_RAG_TEMPERATURE` | `0.0` | Sampling temperature |
| `MMIR_API_HOST` | `127.0.0.1` | FastAPI bind host |
| `MMIR_API_PORT` | `8000` | FastAPI bind port |
