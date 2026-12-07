# Project notes for Claude

Showcase project for employers: a RAG chatbot over Finnish migration law, with an update job.

## Always, before committing
- **Update README.md** to match the change: roadmap status and measured numbers, quickstart, project layout, limitations.
  A change is not done until the README says so. Keep it honest: measured results only, caveats included.
- Run `uv run ruff check .` and `uv run pytest -q`.

## Conventions
- Never print or commit secrets (`.env`, API keys). `data/` is git-ignored and rebuildable.
- Retrieval or prompt changes: measure with `python -m euregrag.evaluate`, record the result in the README.
- When a new law version appears, `docs/law_updates.md` is written by `euregrag.update` (do not hand-edit); review the
  eval questions that cite the changed sections.
