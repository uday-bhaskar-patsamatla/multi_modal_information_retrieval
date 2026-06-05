"""Domain exceptions."""

from __future__ import annotations


class MMIRError(Exception):
    """Base for all MMIR errors."""


class IndexNotBuiltError(MMIRError):
    """A cached artefact is missing — run `mmir build` first."""


class CorpusNotFoundError(MMIRError):
    """Source corpus (PMC XMLs or NIH images) is missing on disk."""
