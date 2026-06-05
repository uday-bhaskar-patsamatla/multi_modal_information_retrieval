"""Multimodal Retrieval-Augmented Generation.

Takes the top-k papers + top-k chest X-rays from a hybrid search, packs them
into a prompt, and asks Claude to synthesise a grounded answer with citations.
Returns the answer plus the structured list of sources actually cited.

Graceful degradation:
- No `ANTHROPIC_API_KEY` → raises `RAGUnavailable` (caller returns HTTP 503).
- `anthropic` package missing → raised at import time.
- Anthropic API errors → wrapped in `RAGError`.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import settings
from ..exceptions import MMIRError
from ..logging_config import get_logger
from ..schemas import ImageHit, PaperHit, RAGCitation, RAGResponse
from ..telemetry import rag_latency, rag_requests, timer

log = get_logger(__name__)


class RAGUnavailable(MMIRError):
    """No Anthropic credentials configured."""


class RAGError(MMIRError):
    """An error returned by the upstream LLM."""


_SYSTEM_PROMPT = """You are a careful medical research assistant. You will be given:
- A clinician's question.
- A small set of retrieved PubMed abstracts (with PMC IDs).
- A small set of retrieved chest-X-ray images (with disease labels from the NIH dataset).

Your job:
1. Write a concise, factually-grounded answer in plain clinical language (3–6 sentences).
2. Cite *every* claim with the source — paper as `[PMCxxxx]`, image as `[img:filename]`.
3. If the retrieved evidence does not directly answer the question, say so plainly.
4. Do NOT invent statistics, drug names, or findings that are not in the sources.

Output structure:
ANSWER:
<your answer with inline citations>

USED_SOURCES:
- PMC...: <one short line on what this source contributed>
- img:...: <one short line on what this image contributed>
"""

_CITE_PAPER_RE = re.compile(r"\[(PMC\d+)\]")
_CITE_IMAGE_RE = re.compile(r"\[img:([A-Za-z0-9_.\-]+)\]")


@dataclass(slots=True)
class RAGSynthesizer:
    """Stateless wrapper around the Anthropic client."""

    def __post_init__(self) -> None:
        if not settings.anthropic_api_key:
            raise RAGUnavailable(
                "Set MMIR_ANTHROPIC_API_KEY to enable the RAG endpoint."
            )
        try:
            import anthropic  # local import — only when RAG is configured
        except ImportError as e:  # pragma: no cover
            raise RAGUnavailable(
                "Install the `anthropic` package to enable the RAG endpoint."
            ) from e
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._anthropic = anthropic

    # ------------------------------------------------------------ public

    def synthesize(self, query: str, papers: list[PaperHit],
                   images: list[ImageHit], *,
                   include_images: bool = True) -> RAGResponse:
        """Call Claude with the retrieved context. Returns a structured response."""
        if not papers and not images:
            rag_requests.labels(status="empty").inc()
            return RAGResponse(query=query, answer="No retrieved evidence to ground an answer.",
                               citations=[], model=settings.rag_model)

        user_blocks: list[dict] = [{
            "type": "text",
            "text": self._build_text_prompt(query, papers, images),
        }]
        # Optionally attach 1–2 images as actual visual evidence so the VLM
        # can reason on pixels, not just labels.
        if include_images:
            for img in images[:2]:
                b = _load_image_b64(img.path)
                if b is not None:
                    user_blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b,
                        },
                    })

        try:
            with timer(rag_latency, model=settings.rag_model):
                msg = self._client.messages.create(
                    model=settings.rag_model,
                    max_tokens=settings.rag_max_tokens,
                    temperature=settings.rag_temperature,
                    system=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_blocks}],
                )
        except self._anthropic.APIError as e:
            rag_requests.labels(status="api_error").inc()
            raise RAGError(f"Anthropic API error: {e}") from e

        text = "".join(block.text for block in msg.content if hasattr(block, "text"))
        citations = _parse_citations(text, papers, images)
        rag_requests.labels(status="ok").inc()
        return RAGResponse(query=query, answer=text.strip(),
                           citations=citations, model=settings.rag_model)

    # ----------------------------------------------------------- internals

    def _build_text_prompt(self, query: str, papers: list[PaperHit],
                           images: list[ImageHit]) -> str:
        parts = [f"CLINICIAN'S QUESTION:\n{query}\n"]
        if papers:
            parts.append("\nRETRIEVED PAPERS:")
            for p in papers:
                abstract = (p.abstract or "")[:1200].replace("\n", " ")
                parts.append(
                    f"\n[{p.pmcid}] {p.title}\n"
                    f"  Journal: {p.journal} ({p.year})\n"
                    f"  Abstract: {abstract}"
                )
        if images:
            parts.append("\nRETRIEVED CHEST X-RAYS:")
            for im in images:
                labels = ", ".join(im.labels) if im.labels else "no findings labelled"
                parts.append(f"  [img:{im.filename}] — labels: {labels}")
        parts.append(
            "\nWrite the answer now. Cite every claim with [PMCxxxx] or [img:filename]. "
            "If the evidence doesn't address the question, say so plainly."
        )
        return "\n".join(parts)


# ------------------------------------------------------------ helpers


def _load_image_b64(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return base64.b64encode(p.read_bytes()).decode("ascii")
    except OSError as e:
        log.warning("could not read image for RAG: %s (%s)", p, e)
        return None


def _parse_citations(text: str, papers: list[PaperHit],
                     images: list[ImageHit]) -> list[RAGCitation]:
    """Extract `[PMCxxx]` and `[img:filename]` mentions from the LLM output."""
    paper_lookup = {p.pmcid: p for p in papers}
    image_lookup = {i.filename: i for i in images}
    out: list[RAGCitation] = []
    seen: set[str] = set()

    for pmcid in _CITE_PAPER_RE.findall(text):
        if pmcid in seen:
            continue
        seen.add(pmcid)
        paper = paper_lookup.get(pmcid)
        if paper is None:
            continue
        out.append(RAGCitation(kind="paper", id=pmcid, title=paper.title))

    for fname in _CITE_IMAGE_RE.findall(text):
        key = f"img:{fname}"
        if key in seen:
            continue
        seen.add(key)
        image = image_lookup.get(fname)
        if image is None:
            continue
        out.append(RAGCitation(kind="image", id=fname, title="|".join(image.labels) or fname))

    return out
