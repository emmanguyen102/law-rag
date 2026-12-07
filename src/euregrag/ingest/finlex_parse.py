"""Turn the downloaded consolidated versions into a per-section history.

For each section we emit one record per distinct text, with the date range in which that
text was in force. A section that disappears gets valid_to set to the date it was removed.
A record with valid_to=None is the currently valid text, which is what the chatbot
should prefer.

    uv run python -m euregrag.ingest.finlex_parse
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
AKN = "http://docs.oasis-open.org/legaldocml/ns/akn/3.0"
FX = "http://data.finlex.fi/schema/finlex"
NS = {"a": AKN}
EID_VER = re.compile(r"v\d{8}")  # eIds carry the amending-statute id: sec_17cv20230216
LANG_CODE = {"fin": "fi", "swe": "sv"}
REPEALED = re.compile(r"\b(kumottu|upph[äa]v(?:d|ts|t)\w*)\b", re.I)


def _q(tag: str) -> str:
    return f"{{{AKN}}}{tag}"


def _chapter_key(chap_no: str) -> str:
    """'9 luku' and '9 kap.' -> '9'; '2 a luku' -> '2a'. Language-independent, so ids match across languages."""
    m = re.match(r"\s*(\d+)\s*([a-zA-Z]?)\b", chap_no)
    return f"{m.group(1)}{m.group(2).lower()}" if m else "x"


def _stable(eid: str) -> str:
    return EID_VER.sub("", eid)


def _section_text(sec) -> tuple[str, str]:
    """(title, body) with moment/paragraph numbers kept so citations can be checked."""
    title = " ".join(sec.xpath("string(a:heading)", namespaces=NS).split())
    lines: list[str] = []
    for node in sec.iter(_q("subsection")):
        n = re.search(r"subsec_(\d+)", _stable(node.get("eId", "")))
        prefix = f"{n.group(1)} mom. " if n else ""
        parts = []
        for p in node.iter(_q("p")):
            text = " ".join("".join(p.itertext()).split())
            if not text:
                continue
            par = p.getparent().getparent()
            if par is not None and par.tag in (_q("paragraph"), _q("subparagraph")):
                num = " ".join(par.xpath("string(a:num)", namespaces=NS).split())
                if num and par.xpath("(.//a:p)[1]", namespaces=NS)[0] is p:
                    text = f"{num} {text}"
            parts.append(text)
        if parts:
            lines.append(prefix + " ".join(parts))
    if not lines:  # e.g. repealed sections: "183 § on kumottu ..." directly under <content>
        lines = [" ".join("".join(p.itertext()).split()) for p in sec.iter(_q("p"))]
    return title, "\n".join(line for line in lines if line)


def parse_version(path: Path) -> dict[str, dict]:
    tree = etree.parse(str(path))
    out: dict[str, dict] = {}
    for chap in tree.xpath("//a:chapter", namespaces=NS):
        chap_no = " ".join(chap.xpath("string(a:num)", namespaces=NS).split())
        chap_title = " ".join(chap.xpath("string(a:heading)", namespaces=NS).split())
        for sec in chap.xpath("a:section|a:hcontainer//a:section", namespaces=NS):
            num = " ".join(sec.xpath("string(a:num)", namespaces=NS).split())  # "17 c §"
            key = re.sub(r"[\s§]+", "", num)
            title, body = _section_text(sec)
            ver = (sec.get(f"{{{FX}}}originalVersion") or "").lstrip("@")
            out[f"{_chapter_key(chap_no)}:{key}"] = {
                "chapter": chap_no, "chapter_title": chap_title, "section": num,
                "title": title, "text": body, "changed_by": ver,
                "repealed": bool(REPEALED.search(body[:200])) and len(body) < 200,
            }
    return out


def build(name: str = "aliens_act") -> None:
    root = ROOT / "data" / "finlex" / name
    manifest = json.loads((root / "manifest.json").read_text())["versions"]
    today = date.today().isoformat()
    for lang, code in LANG_CODE.items():
        versions = sorted(k.split("@")[1] for k, v in manifest.items()
                          if k.startswith(lang) and v["status"] == "ok")
        open_rec: dict[str, dict] = {}  # sec key -> currently open record
        done: list[dict] = []
        prev_date = None
        for v in versions:
            d = manifest[f"{lang}@{v}"]["date"]
            estimated = d > today  # placeholder date such as 2100-01-01
            if estimated:
                d = prev_date or d
            prev_date = d
            cur = parse_version(root / lang / f"{v}.xml")
            for key, sec in cur.items():
                h = hashlib.sha256(sec["text"].encode()).hexdigest()[:16]
                rec = open_rec.get(key)
                if rec and rec["text_hash"] == h and rec["title"] == sec["title"]:
                    continue
                if rec:
                    rec["valid_to"] = d
                    if rec["valid_from"] != d:  # skip texts replaced the same day: never in force
                        done.append(rec)
                open_rec[key] = {
                    "uid": f"fi_{name}:{key}", "doc": name, "country": "FI", "lang": code,
                    **sec, "text_hash": h, "version": v, "valid_from": d,
                    "valid_from_estimated": estimated, "valid_to": None,
                }
            for key in [k for k in open_rec if k not in cur]:  # section removed
                rec = open_rec.pop(key)
                rec["valid_to"] = d
                if rec["valid_from"] != d:
                    done.append(rec)
        records = done + list(open_rec.values())
        records.sort(key=lambda r: (r["uid"], r["valid_from"]))
        path = root / f"sections_{code}.jsonl"
        with path.open("w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cur_n = sum(r["valid_to"] is None for r in records)
        print(f"{code}: {len(records)} section-versions, {cur_n} currently valid -> {path.name}")


if __name__ == "__main__":
    build()
