"""Streamlit chat UI for MMIR.

Run with:
    mmir ui                  # via the installed console script
    streamlit run mmir/ui.py # directly

Features:
- Side-by-side chat history.
- Modes: text / dense / image / hybrid / **fused** (per-document late fusion).
- Optional RAG synthesis: the assistant follows up the search with a Claude-
  generated answer cited inline.
"""

from __future__ import annotations

from typing import Any

from PIL import Image
import streamlit as st

# Streamlit runs this as a top-level script — use absolute imports.
from mmir import _runtime  # noqa: F401

from mmir.config import settings
from mmir.logging_config import configure_logging
from mmir.retrieval.rag import RAGError, RAGUnavailable
from mmir.schemas import (
    PaperHit,
    RAGRequest,
    RAGResponse,
    SearchMode,
    SearchRequest,
    SearchResult,
)
from mmir.service import MMIRService


# ---------------------------------------------------------- service bootstrap


@st.cache_resource(show_spinner="Loading indexes and models…")
def get_service() -> MMIRService:
    configure_logging()
    svc = MMIRService.create(eager=True)
    svc.load_images()
    return svc


# ---------------------------------------------------------- rendering helpers


def _render_papers(papers: list[PaperHit]) -> None:
    if not papers:
        return
    st.markdown(f"**📄 Papers** ({len(papers)})")
    for i, p in enumerate(papers, 1):
        label = f"{i}. **{p.pmcid}** · {p.title[:110]}"
        with st.expander(label, expanded=(i == 1)):
            meta_parts = [f"`{p.retriever}`", f"score `{p.score:+.3f}`"]
            if p.text_score is not None and p.image_score is not None:
                meta_parts.append(f"text `{p.text_score:.3f}`")
                meta_parts.append(f"image `{p.image_score:.3f}`")
            if p.journal or p.year:
                meta_parts.append(f"_{p.journal} ({p.year})_")
            st.markdown(" · ".join(meta_parts))
            st.markdown(p.abstract or "_no abstract available_")


def _render_images(result: SearchResult) -> None:
    if not result.images:
        return
    st.markdown(f"**🖼️ Chest X-rays** ({len(result.images)})")
    n_cols = min(5, len(result.images))
    cols = st.columns(n_cols)
    for idx, hit in enumerate(result.images):
        with cols[idx % n_cols]:
            try:
                img = Image.open(hit.path)
                labels = " · ".join(hit.labels) if hit.labels else "—"
                st.image(img, use_container_width=True,
                         caption=f"{hit.filename}\nscore {hit.score:.3f}\n{labels}")
            except Exception as e:  # noqa: BLE001
                st.caption(f"{hit.filename} (could not open: {e})")


def _render_timings(result: SearchResult) -> None:
    t = result.timings_ms
    tag = " · 💾 cache" if result.cache_hit else ""
    st.caption(
        f"⏱ text={t.get('text_ms', 0):.0f}ms · image={t.get('image_ms', 0):.0f}ms · "
        f"total={t.get('total_ms', 0):.0f}ms · mode `{result.mode.value}`{tag}"
    )


def _render_rag(response: RAGResponse) -> None:
    st.markdown(f"### 🧠 Synthesised answer  _`{response.model}`_")
    st.markdown(response.answer)
    if response.citations:
        st.markdown("**Cited sources:**")
        for c in response.citations:
            icon = "📄" if c.kind == "paper" else "🩻"
            st.markdown(f"- {icon} **{c.id}** — {c.title[:120]}")


def _render_result(result: SearchResult, rag: RAGResponse | None = None) -> None:
    if not result.papers and not result.images:
        st.info("No matching papers or images found.")
        return
    _render_papers(result.papers)
    if result.papers and result.images:
        st.divider()
    _render_images(result)
    _render_timings(result)
    if rag is not None:
        st.divider()
        _render_rag(rag)


# ---------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="MMIR Healthcare Search",
                       page_icon="🩻", layout="wide")
    svc = get_service()
    health = svc.health()

    with st.sidebar:
        st.markdown("## 🩻 MMIR")
        st.caption("Multimodal information retrieval over PubMed Central papers "
                   "and NIH chest X-rays.")

        st.markdown("### Settings")
        mode = st.selectbox(
            "Mode",
            options=[m.value for m in SearchMode],
            index=[m.value for m in SearchMode].index(SearchMode.HYBRID.value),
            format_func=lambda v: {
                "text": "Text (BM25 + rerank)",
                "dense": "Dense (SBERT)",
                "image": "Image (CLIP)",
                "hybrid": "Hybrid — text + image parallel",
                "fused": "Fused — per-doc text + caption fusion",
            }[v],
        )
        k_papers = st.slider("Top papers", 0, 20, 5)
        k_images = st.slider("Top images", 0, 20, 5)
        rerank = st.checkbox("Cross-encoder rerank", value=True)
        alpha_default = float(settings.fusion_alpha)
        alpha = st.slider("Fusion α (text weight)", 0.0, 1.0, alpha_default, 0.05,
                          help="Only used in FUSED mode.")
        use_rag = st.checkbox("Run RAG synthesis on assistant reply",
                              value=False,
                              help="Calls Claude over the retrieved sources to write "
                                   "a grounded answer with inline citations.")
        if use_rag and not health.rag_enabled:
            st.warning("Set `MMIR_ANTHROPIC_API_KEY` to enable RAG.")

        st.markdown("### Index status")
        st.markdown(
            f"- Papers: **{health.n_papers:,}**\n"
            f"- Images: **{health.n_images:,}**\n"
            f"- Captions: **{health.n_captions:,}**\n"
            f"- Vector store: `{health.vector_store}`\n"
            f"- Cache: `{health.cache}`\n"
            f"- RAG: {'✅' if health.rag_enabled else '❌'}\n"
            f"- Version: `{health.version}`"
        )

        st.markdown("### Examples")
        starters = [
            "chest x-ray pneumonia",
            "EGFR inhibitor side effects in lung cancer",
            "non small cell lung cancer immunotherapy",
            "cardiomegaly clinical features",
            "pleural effusion radiology",
            "lung tumor progression with radiology evidence",
        ]
        for s in starters:
            if st.button(s, key=f"starter_{s}", use_container_width=True):
                st.session_state["_pending_query"] = s
                st.rerun()

        st.markdown("---")
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("💬 MMIR Healthcare Search")
    st.caption("Ask a clinical question. The system retrieves relevant research "
               "papers and matching chest X-ray images, and (optionally) "
               "synthesises a grounded answer with citations.")

    if "messages" not in st.session_state:
        st.session_state.messages: list[dict[str, Any]] = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_result(msg["result"], msg.get("rag"))

    prompt = st.session_state.pop("_pending_query", None) or st.chat_input(
        "Ask about a condition, study, or radiological finding…"
    )
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching corpus…"):
            result = svc.search(SearchRequest(
                query=prompt, k_papers=k_papers, k_images=k_images,
                mode=SearchMode(mode), rerank=rerank, alpha=alpha,
            ))
        rag: RAGResponse | None = None
        if use_rag and health.rag_enabled and (result.papers or result.images):
            with st.spinner("Synthesising answer with Claude…"):
                try:
                    rag = svc.summarize(RAGRequest(
                        query=prompt, k_papers=min(k_papers, 5),
                        k_images=min(k_images, 3), rerank=rerank,
                    ))
                except (RAGUnavailable, RAGError) as e:
                    st.warning(f"RAG synthesis unavailable: {e}")
        _render_result(result, rag)

    st.session_state.messages.append({
        "role": "assistant", "result": result, "rag": rag,
    })


main()
