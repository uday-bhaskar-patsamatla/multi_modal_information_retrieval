"""PubMed Central Open Access XML → clean Document records."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..exceptions import CorpusNotFoundError
from ..logging_config import get_logger
from ..schemas import Figure

log = get_logger(__name__)

_SKIP_TAGS = {"table-wrap", "table", "inline-formula", "disp-formula", "tex-math", "mml:math"}
_WS_RE = re.compile(r"\s+")


@dataclass(slots=True)
class Document:
    pmcid: str
    title: str
    abstract: str = ""
    journal: str = ""
    year: str = ""
    figures: list[Figure] = field(default_factory=list)

    @classmethod
    def from_json(cls, obj: dict) -> "Document":
        figs = [Figure(**f) if not isinstance(f, Figure) else f for f in obj.get("figures", [])]
        return cls(
            pmcid=obj["pmcid"],
            title=obj.get("title", ""),
            abstract=obj.get("abstract", ""),
            journal=obj.get("journal", ""),
            year=obj.get("year", ""),
            figures=figs,
        )

    def to_dict(self) -> dict:
        return {
            "pmcid": self.pmcid,
            "title": self.title,
            "abstract": self.abstract,
            "journal": self.journal,
            "year": self.year,
            "figures": [f.model_dump() for f in self.figures],
        }


def _flatten(node: ET.Element | None) -> str:
    if node is None:
        return ""
    tag = node.tag.split("}", 1)[-1] if "}" in node.tag else node.tag
    if tag in _SKIP_TAGS:
        return ""
    parts = [node.text or ""]
    for child in node:
        parts.append(_flatten(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def parse_pmc_xml(path: Path) -> Document | None:
    """Parse one PMC XML article. Returns None on malformed XML or missing title."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        log.debug("XML parse failed for %s: %s", path.name, e)
        return None

    pmcid_node = root.find('.//article-id[@pub-id-type="pmc"]')
    pmcid = (pmcid_node.text or "").strip() if pmcid_node is not None else path.stem
    if not pmcid.startswith("PMC"):
        pmcid = f"PMC{pmcid}"

    title = _flatten(root.find(".//title-group/article-title")).strip()
    if not title:
        return None

    abstract = " ".join(_flatten(a) for a in root.findall(".//abstract")).strip()
    abstract = _WS_RE.sub(" ", abstract)

    journal = _flatten(root.find(".//journal-title")).strip()
    yn = root.find(".//pub-date/year")
    year = (yn.text or "").strip() if yn is not None and yn.text else ""

    figures: list[Figure] = []
    for fig in root.findall(".//fig"):
        cap = _flatten(fig.find("caption")).strip()
        if cap:
            figures.append(Figure(fig_id=fig.attrib.get("id", ""), caption=cap))

    return Document(pmcid=pmcid, title=title, abstract=abstract,
                    journal=journal, year=year, figures=figures)


def _iter_xmls(pmc_dirs: Iterable[Path]) -> list[Path]:
    paths: list[Path] = []
    for d in pmc_dirs:
        if not d.exists():
            raise CorpusNotFoundError(f"PMC directory not found: {d}")
        paths.extend(sorted(d.glob("*.xml")))
    return paths


def ingest_pmc_corpus(pmc_dirs: Iterable[Path], out_jsonl: Path,
                      progress_every: int = 5000) -> list[Document]:
    """Parse every XML under `pmc_dirs` and persist as JSONL. Returns parsed docs."""
    xml_paths = _iter_xmls(pmc_dirs)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    log.info("Parsing %d PMC XML files → %s", len(xml_paths), out_jsonl)

    docs: list[Document] = []
    skipped = 0
    t0 = time.time()
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, p in enumerate(xml_paths, 1):
            doc = parse_pmc_xml(p)
            if doc is None:
                skipped += 1
                continue
            f.write(json.dumps(doc.to_dict()) + "\n")
            docs.append(doc)
            if i % progress_every == 0:
                log.info("  %d / %d parsed (%.0fs)", i, len(xml_paths), time.time() - t0)

    log.info("Done: %d parsed, %d skipped in %.0fs", len(docs), skipped, time.time() - t0)
    return docs


def load_corpus(jsonl_path: Path) -> list[Document]:
    """Load a previously-ingested corpus.jsonl."""
    if not jsonl_path.exists():
        raise CorpusNotFoundError(f"Corpus not found: {jsonl_path}. Run `mmir build` first.")
    return [Document.from_json(json.loads(line)) for line in jsonl_path.open()]
