"""Process-level runtime configuration.

Importing this module sets environment variables and joblib defaults that **must**
be in place before numpy / torch / sentence-transformers / faiss are imported.
Without these the SBERT / CLIP encoders deadlock on macOS the first time
`.encode()` is called after a FAISS index is built (two OpenMP runtimes in the
same process). Import order in this package is arranged so this runs first.
"""

from __future__ import annotations

import os

_env_defaults = {
    "KMP_DUPLICATE_LIB_OK":   "TRUE",   # tolerate multiple OpenMP runtimes
    "TOKENIZERS_PARALLELISM": "false",  # HF tokenizers fork warning + lock
    "OMP_NUM_THREADS":        "1",
    "MKL_NUM_THREADS":        "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS":    "1",
}
for _k, _v in _env_defaults.items():
    os.environ.setdefault(_k, _v)

import joblib  # noqa: E402

# Enter the threading-backend context globally so loky never forks a worker that
# can race torch's threadpool. Process exit cleans this up.
_joblib_ctx = joblib.parallel_config(backend="threading")
_joblib_ctx.__enter__()
