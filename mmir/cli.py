"""Command-line entry: `python -m mmir.cli ...` or installed as `mmir`."""

from __future__ import annotations

import argparse
import json
import sys

from . import _runtime  # noqa: F401

from . import __version__
from .logging_config import configure_logging, get_logger
from .schemas import RAGRequest, SearchMode, SearchRequest, SearchResult
from .service import MMIRService

log = get_logger(__name__)


def _render_search_human(result: SearchResult) -> str:
    lines = [
        f"Query : {result.query}",
        f"Mode  : {result.mode.value}",
        f"Took  : text={result.timings_ms.get('text_ms', 0):.0f}ms  "
        f"image={result.timings_ms.get('image_ms', 0):.0f}ms  "
        f"total={result.timings_ms.get('total_ms', 0):.0f}ms"
        f"{' · cache' if result.cache_hit else ''}",
    ]
    if result.papers:
        lines.append("\nPapers:")
        for i, p in enumerate(result.papers, 1):
            lines.append(f"  {i:2d}. {p.pmcid}  [{p.retriever}] score={p.score:+.3f}")
            if p.text_score is not None and p.image_score is not None:
                lines.append(f"      text={p.text_score:.3f}  image={p.image_score:.3f}")
            lines.append(f"      {p.title[:120]}")
    if result.images:
        lines.append("\nImages:")
        for i, im in enumerate(result.images, 1):
            labels = "|".join(im.labels) if im.labels else "-"
            lines.append(f"  {i:2d}. {im.filename}  score={im.score:.3f}  [{labels}]")
    if not result.papers and not result.images:
        lines.append("\n(no results)")
    return "\n".join(lines)


# --------------------------------------------------------------- subcommands


def cmd_search(args: argparse.Namespace) -> int:
    svc = MMIRService.create()
    request = SearchRequest(
        query=args.query,
        k_papers=args.k_papers,
        k_images=args.k_images,
        mode=SearchMode(args.mode),
        rerank=not args.no_rerank,
        alpha=args.alpha,
    )
    result = svc.search(request)
    if args.format == "json":
        print(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        print(_render_search_human(result))
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    svc = MMIRService.create()
    request = RAGRequest(
        query=args.query,
        k_papers=args.k_papers,
        k_images=args.k_images,
        rerank=not args.no_rerank,
        include_images=not args.text_only,
    )
    response = svc.summarize(request)
    if args.format == "json":
        print(json.dumps(response.model_dump(mode="json"), indent=2))
    else:
        print(f"Query: {response.query}\n")
        print(f"--- ANSWER ({response.model}) ---")
        print(response.answer)
        print("\n--- CITATIONS ---")
        for c in response.citations:
            print(f"  [{c.kind}] {c.id}  — {c.title[:100]}")
    return 0


def cmd_health(args: argparse.Namespace) -> int:
    svc = MMIRService.create(eager=False)
    svc.load_text()
    svc.load_images()
    print(json.dumps(svc.health().model_dump(mode="json"), indent=2))
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    """Show which models will load given the current configuration."""
    from .config import settings
    from .models import effective_models

    info = {
        "use_domain_models": settings.use_domain_models,
        "device": settings.device,
        "effective": effective_models(),
        "generic_fallbacks": {
            "sbert": settings.sbert_model,
            "cross_encoder": settings.cross_encoder_model,
            "clip": settings.clip_model,
        },
        "domain_models": {
            "sbert": settings.domain_text_model,
            "cross_encoder": settings.domain_cross_encoder_model,
            "clip": settings.domain_clip_model,
        },
    }
    if args.load:
        # Actually try to load each model so we surface any issues now,
        # not on the first user request.
        from .models import clip, cross_encoder, sbert
        loaded: dict[str, str] = {}
        for name, fn in (("sbert", sbert), ("cross_encoder", cross_encoder), ("clip", clip)):
            try:
                obj = fn()
                loaded[name] = type(obj).__name__
            except Exception as e:  # noqa: BLE001
                loaded[name] = f"FAILED: {e}"
        info["loaded"] = loaded
    print(json.dumps(info, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # local import — only when serving
    uvicorn.run("mmir.api:app", host=args.host, port=args.port,
                log_level="info", reload=False)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the Streamlit chat UI."""
    import sys as _sys
    from pathlib import Path as _Path

    creds = _Path.home() / ".streamlit" / "credentials.toml"
    if not creds.exists():
        creds.parent.mkdir(parents=True, exist_ok=True)
        creds.write_text('[general]\nemail = ""\n')

    from streamlit.web import cli as stcli

    ui_path = _Path(__file__).with_name("ui.py")
    _sys.argv = [
        "streamlit", "run", str(ui_path),
        "--server.port", str(args.port),
        "--server.address", args.host,
        "--browser.gatherUsageStats", "false",
    ]
    return stcli.main()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mmir", description="MMIR — multimodal IR over PMC + NIH X-rays")
    ap.add_argument("--version", action="version", version=f"mmir {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("search", help="Run a search query.")
    p.add_argument("query")
    p.add_argument("-k", "--k-papers", type=int, default=10)
    p.add_argument("-i", "--k-images", type=int, default=10)
    p.add_argument("-m", "--mode", default="hybrid",
                   choices=[m.value for m in SearchMode])
    p.add_argument("--alpha", type=float, default=None,
                   help="Text/image fusion weight for `fused` mode (0–1).")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--format", default="human", choices=["human", "json"])
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("summarize", help="Run RAG synthesis (requires MMIR_ANTHROPIC_API_KEY).")
    p.add_argument("query")
    p.add_argument("-k", "--k-papers", type=int, default=5)
    p.add_argument("-i", "--k-images", type=int, default=3)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--text-only", action="store_true",
                   help="Don't attach images to the LLM call (faster, cheaper).")
    p.add_argument("--format", default="human", choices=["human", "json"])
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("health", help="Service health and index status as JSON.")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("models", help="Show which models will load (effective / domain / fallback).")
    p.add_argument("--load", action="store_true",
                   help="Actually load each model to verify it works.")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("serve", help="Run the FastAPI HTTP server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ui", help="Launch the Streamlit chat UI.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=cmd_ui)

    return ap


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
