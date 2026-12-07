"""Download the regulation texts (EN + SV + FI) from the EU Publications Office open-data endpoint.

EUR-Lex itself blocks scripted requests; publications.europa.eu serves the same
Official Journal texts through content negotiation and is intended for programmatic use.
"""
from pathlib import Path

import httpx

REGS = {"gdpr": "32016R0679", "ai_act": "32024R1689"}
LANGS = {"en": "eng", "sv": "swe", "fi": "fin"}
RAW = Path(__file__).resolve().parents[3] / "data" / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for reg, celex in REGS.items():
            for lang, accept_lang in LANGS.items():
                out = RAW / f"{reg}_{lang}.xhtml"
                if out.exists():
                    print("have", out.name)
                    continue
                r = client.get(
                    f"http://publications.europa.eu/resource/celex/{celex}",
                    headers={"Accept": "application/xhtml+xml", "Accept-Language": accept_lang},
                )
                r.raise_for_status()
                out.write_bytes(r.content)
                print("saved", out.name, len(r.content))


if __name__ == "__main__":
    main()
