"""Parse Official Journal XHTML into citable units (articles, recitals, annexes).

IDs (art_17, rct_65, anx_III) are identical across languages, so the same ID is the
ground-truth key for cross-lingual retrieval evaluation.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ROOT = Path(__file__).resolve().parents[3]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
UNIT_RE = re.compile(r"^(art_\d+|rct_\d+|anx_[A-Z]+)$")


@dataclass
class Unit:
    uid: str        # e.g. gdpr:art_17 (language independent)
    reg: str        # gdpr | ai_act
    kind: str       # article | recital | annex
    ref: str        # art_17
    lang: str       # en | sv | fi
    title: str
    text: str


def _clean(s: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", s)).strip()


def parse_file(path: Path) -> list[Unit]:
    reg, lang = path.stem.rsplit("_", 1)
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    units: list[Unit] = []
    for div in soup.find_all("div", id=UNIT_RE):
        ref = div["id"]
        kind = {"art": "article", "rct": "recital", "anx": "annex"}[ref.split("_")[0]]
        title_el = div.find(class_=re.compile(r"oj-sti-art|oj-doc-ti"))
        title = _clean(title_el.get_text(" ")) if title_el else ""
        # recitals/annexes: keep header-less body; articles: drop the "Article N" caption
        for cap in div.find_all(class_="oj-ti-art"):
            cap.decompose()
        text = _clean(div.get_text("\n"))
        if len(text) < 20:
            continue
        units.append(Unit(f"{reg}:{ref}", reg, kind, ref, lang, title, text))
    return units


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    allu: list[Unit] = []
    for p in sorted(RAW.glob("*.xhtml")):
        us = parse_file(p)
        print(p.name, len(us), {k: sum(u.kind == k for u in us) for k in ("article", "recital", "annex")})
        allu += us
    with open(OUT / "units.jsonl", "w", encoding="utf-8") as f:
        for u in allu:
            f.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
    print("wrote", len(allu), "units")


if __name__ == "__main__":
    main()
