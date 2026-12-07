"""Version history of a section as explicit changes.

Asking a model to spot what changed across 5 to 10 near-identical legal texts makes it skip amendments.
Here the first version is shown in full and every later version as the sentences removed and added.
"""
from __future__ import annotations

import difflib
import re
from collections import OrderedDict

MAX_LINE = 500  # characters per removed/added line, to keep the tool output small


def _iso(ymd: int) -> str:
    s = str(ymd)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _statute(version: str) -> str:
    return f"{int(version[4:])}/{version[:4]}"


def _versions(chunks: list[dict]) -> "OrderedDict[tuple, dict]":
    """Group a section's chunks into one record per version: (valid_from, version) -> title, body."""
    groups: "OrderedDict[tuple, list]" = OrderedDict()
    for c in sorted(chunks, key=lambda c: (c["valid_from"], c["id"].rsplit("|", 1)[0], int(c["id"].rsplit("|", 1)[1]))):
        groups.setdefault((c["valid_from"], c["valid_to"], c["version"]), []).append(c)
    out: "OrderedDict[tuple, dict]" = OrderedDict()
    for key, cs in groups.items():
        header = cs[0]["text"].split("\n", 1)[0]  # "<chapter> | <section> <title>"
        body = "\n".join(c["text"].split("\n", 1)[1] if "\n" in c["text"] else "" for c in cs)
        out[key] = {"header": header, "body": body, "repealed": cs[0]["repealed"]}
    return out


def _sentences(body: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;:])\s+|\n", body) if s.strip()]


def _clip(s: str) -> str:
    return s if len(s) <= MAX_LINE else s[:MAX_LINE] + " ..."


def format_history(chunks: list[dict], open_end: int = 99991231) -> str:
    vs = _versions(chunks)
    if not vs:
        return ""
    first = next(iter(chunks))
    head = first["text"].split("\n", 1)[0].split("|", 1)[-1].strip()
    sec = (re.match(r"\d+\s?[a-z]?\s?§", head) or re.match(r"", head)).group(0).strip()
    lines = [f"[{head} | {len(vs)} versions, listed oldest first. Each version below is a separate amendment "
             f"and every one must be reported when the user asks how the section changed. Cite each version "
             f"you mention in the exact form given on its line, e.g. [Ulkomaalaislaki {sec}, in force ..., "
             f"amendment ...]]"]
    prev = None
    for n, ((vf, vt, version), v) in enumerate(vs.items(), 1):
        end = "present" if vt == open_end else _iso(vt)
        flag = " [REPEALED]" if v["repealed"] else ""
        lines.append(f"\nVersion {n}: [Ulkomaalaislaki {sec}, in force {_iso(vf)} to {end}, "
                     f"amendment {_statute(version)}]{flag}")
        if prev is None:
            lines.append("FULL TEXT:\n" + v["body"])
        else:
            if v["header"] != prev["header"]:
                lines.append(f"HEADING CHANGED: {prev['header']} -> {v['header']}")
            a, b = _sentences(prev["body"]), _sentences(v["body"])
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if op == "equal":
                    continue
                lines += [f"REMOVED: {_clip(s)}" for s in a[i1:i2]]
                lines += [f"ADDED: {_clip(s)}" for s in b[j1:j2]]
        prev = v
    return "\n".join(lines)
