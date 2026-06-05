"""Text preprocessing: tokenize → lowercase → drop punct/short → stopword → lemmatize."""

from __future__ import annotations

import re
from functools import cached_property

import nltk
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")

_DOMAIN_STOPWORDS = {
    "fig", "figure", "et", "al", "table", "ref", "supplementary",
    "introduction", "method", "methods", "result", "results",
    "discussion", "conclusion", "study", "paper", "show", "shown",
    "using", "used", "thus", "also", "however", "therefore",
    "data", "analysis", "one", "two", "may", "could", "would",
}


def _ensure_nltk_data() -> None:
    """Download NLTK data once if missing. Cheap no-op when present."""
    for pkg in ("stopwords", "wordnet", "punkt_tab"):
        try:
            path = f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}"
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


class Preprocessor:
    """Tokenize biomedical text. Reuses a single lemmatizer + stopword set."""

    def __init__(self) -> None:
        _ensure_nltk_data()
        self._lemm = WordNetLemmatizer()
        self._stopwords = set(nltk_stopwords.words("english")) | _DOMAIN_STOPWORDS

    @cached_property
    def stopwords(self) -> frozenset[str]:
        return frozenset(self._stopwords)

    def tokenize(self, text: str | None) -> list[str]:
        if not text:
            return []
        out: list[str] = []
        for tok in _TOKEN_RE.findall(text.lower()):
            if len(tok) <= 1 or tok in self._stopwords:
                continue
            out.append(self._lemm.lemmatize(tok))
        return out
