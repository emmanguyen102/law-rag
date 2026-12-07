"""Turn the citations in a chatbot answer into verifiable source passages.

The chatbot cites as [Ulkomaalaislaki 17 c §, in force 2023-02-16 to 2024-05-03, amendment 216/2023].
Each distinct (section, start date) becomes a source: the statute text of that section as it was in force then.
"""
from __future__ import annotations

import re

BRACKET = re.compile(r"\[[^\]]*§[^\]]*\]")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# a section number: digits plus an optional letter, followed by a section sign or by "and"/"ja"/"och" + another number
SECTION = re.compile(r"(?<![\d/.\-])(\d{1,3})\s?([a-z])?(?=\s*§|\s+(?:ja|och|and)\s+\d)")
STATUTE = re.compile(r"ulkomaalaislaki|utlänningslagen|aliens act", re.I)


def extract_citations(answer: str) -> list[dict]:
    """Distinct cited (section, since) pairs, in order of first appearance.

    The model's citation format varies (English, Finnish or Swedish wording, section first or statute name first,
    several sections in one bracket), so a bracket counts if it has a section sign and either a date or the
    statute name. Every section in it is cited; `since` is its first ISO date (None = current text).
    """
    seen, out = set(), []
    for bracket in BRACKET.findall(answer):
        date = DATE.search(bracket)
        if not (date or STATUTE.search(bracket)):
            continue  # e.g. "[see 5 §]"
        since = date.group(0) if date else None
        for num, letter in SECTION.findall(bracket):
            key = (f"{num} {letter} §" if letter else f"{num} §", since)
            if key not in seen:
                seen.add(key)
                out.append({"section": key[0], "since": since})
    return out


def source_passage(section: str, since: str | None, lang: str = "fi") -> dict | None:
    """The stored text of `section` in force on `since`, or None if the database has no such section."""
    from ..rag import store

    rows = store.get_section(section, lang=lang, as_of=since)
    if not rows:
        return None
    first = rows[0]
    header = first["text"].split("\n", 1)[0]
    body = "\n".join(r["text"].split("\n", 1)[1] if "\n" in r["text"] else "" for r in rows)
    t = str(first["valid_to"])
    to = "present" if first["valid_to"] == store.OPEN_END else f"{t[:4]}-{t[4:6]}-{t[6:]}"
    return {"header": header, "body": body, "section": section, "since": since, "until": to,
            "amendment": first["version"], "repealed": first["repealed"]}
