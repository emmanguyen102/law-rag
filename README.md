# Law RAG: a chatbot for Finnish migration law that stays current

A retrieval-augmented chatbot that answers questions about **Finland's Aliens Act (Ulkomaalaislaki 301/2004)**
using only text retrieved from a vector database, cites the exact section and the dates it was in force, and
is kept up to date by an automated update job. It also answers **"how has this changed?"** questions, because
every amendment since 2015 is stored as a dated version.

**[Try the live demo](https://law-rag-xofmrt8itu8rasxjsappwlk.streamlit.app/)** (free hosting; limited to 8 questions per visitor)

![Demo: one question, a cited answer, and the statute text behind a citation](docs/demo/demo.gif)

*18 seconds: an English question about deportation grounds, a cited answer, and a click on a citation to open the
statute text behind it. [MP4 version](docs/demo/demo.mp4).*

> **Status:** working and deployed. Ingestion, indexing, the tool-using chatbot, the daily update job, CI with a
> retrieval quality gate and a hosted demo are done. Still open: a genuinely new amendment has not yet passed
> through the update job, the Swedish questions are unreviewed, and Sweden's law is not added. Details in the
> [roadmap](#roadmap).

**Scope:** one statute, the Finnish Aliens Act, in Finnish and Swedish, queried in English, Finnish or Swedish.
The GDPR and EU AI Act are indexed only as a second corpus for benchmarking retrieval techniques.

## Results at a glance

All numbers are measured on my own hand-reviewed question sets (45 questions for retrieval, 51 EN/FI questions for
answers). Questions are written close to section titles, so treat them as optimistic. Single runs of a
non-deterministic model; differences of a few points are noise. Method and caveats are in the [roadmap](#roadmap).

| What | Result |
|---|---|
| Retrieval, naive baseline (local multilingual-e5-large) | gold section in top 5 for **84%**, MRR 0.84 |
| Retrieval, with cross-encoder reranking (top 30) | top 5 **93%**, MRR **0.89** (best technique; about +3.6 s per query on a laptop CPU) |
| Retrieval, hosted config (OpenAI `text-embedding-3-large`) | top 5 91%, MRR 0.85, matching the local model |
| Hybrid BM25 search | **no gain, not adopted** (MRR fell from 0.84 to 0.71 to 0.75) |
| Answers: citations backed by retrieved text | **45 / 45** |
| Answers: gold section cited | 86% |
| Answers: out-of-scope questions refused | 6 / 6 |
| "What changed" questions: amendments covered | 0.87 baseline, **0.93** with version diffs and citation enforcement |
| Cost per "what changed" question | input tokens **14.1k to 7.6k**, about 43% cheaper with version diffs |

Known weak spots: "was this in force on date X" questions about repealed text (50% hit@5), and Finnish "what
changed" questions on sections with many amendments.

## Purpose

Language models make up legal details, and laws change often. This project tackles both problems:

1. **No invented law:** answers are grounded in retrieved passages with citations. If the database has no
   answer, the bot says so.
2. **No stale law:** an update job polls the official source, and only changed sections are re-processed and
   re-embedded.
3. **Measured, not assumed:** retrieval techniques (hybrid search, reranking, query rewriting) are added one at
   a time and compared against a naive baseline on a fixed question set.

## How it works

```mermaid
flowchart LR
    A[Finlex open data API<br/>consolidated statutes] -->|fetch new versions only| B[Raw XML<br/>+ manifest with hashes]
    B -->|parse| C[Sections with history<br/>valid_from / valid_to]
    C -->|embed changed text only| D[(Chroma vector DB)]
    D <-->|search_law tool<br/>date, language filters| E[LLM chatbot]
    E --> F[Answer with citations]
    G[Scheduled update job] -.->|runs steps A to D| A
```

- **Versioned sections.** Each section keeps one record per distinct text, with the dates it applied. Questions
  like "what did the rule say in 2023?" filter by date; trend questions compare versions.
- **Incremental updates.** Versions are tracked in a manifest. A poll with no changes costs one API request.
  Chunks are keyed by content hash, so unchanged text is never re-embedded.
- **Tool-using chatbot.** The model has two tools and may answer only from what they return:
  `search_law` (semantic search with date, language and history filters) and `get_section` (exact lookup by
  section number, with all dated versions). It can search several times and rewrite queries into Finnish or
  Swedish legal terms.
- **Multilingual retrieval.** Finnish and Swedish texts are embedded with `multilingual-e5-large`, so questions
  in English, Finnish or Swedish can match either language.

## Quickstart

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and an `OPENAI_API_KEY` for the chatbot.

```bash
uv sync
uv run python -m euregrag.update          # fetch, parse, embed (first run downloads a ~2 GB model and takes a while)
cp .env.example .env                      # then put your OPENAI_API_KEY in .env (git-ignored)
uv run streamlit run src/euregrag/app.py # web demo: cited answers, click a citation to see the statute text
uv run python -m euregrag.rag.chat        # or chat in the terminal
uv run python -m euregrag.rag.chat "Mitä muuttui perheenyhdistämisen edellytyksissä vuoden 2022 jälkeen?"
```

Keep it fresh by scheduling the same update command, for example daily with cron:
`17 6 * * * cd /path/to/eu-reg-rag && uv run python -m euregrag.update`.

### Automatic updates (GitHub Actions)

`.github/workflows/update-law.yml` runs daily. It polls Finlex (one request when nothing changed), and for a new
amendment re-parses, embeds only the changed chunks into `deploy/chroma`, and opens a pull request containing the
refreshed index and the change report. A human reviews and merges, which redeploys the hosted demo. Each real
update is also recorded in [`docs/law_updates.md`](docs/law_updates.md). Needs the repo secret `OPENAI_API_KEY`
and "Allow GitHub Actions to create pull requests" enabled. Not yet exercised with a real new amendment.

## Hosted demo (Streamlit Community Cloud)

The free host has too little memory for the local 2 GB embedding model, so the hosted app uses OpenAI
`text-embedding-3-large` (cut to 1024 dimensions) and a prebuilt index committed in `deploy/chroma` (80 MB).
On the 45 reviewed questions this matched the local model: hit@5 0.91 vs 0.84, hit@10 0.96 vs 0.93, MRR 0.85 vs
0.84 (`text-embedding-3-small` was clearly worse: MRR 0.69). The reranker is not available when hosted.

- Main file: `deploy/streamlit_app.py`; dependencies: `deploy/requirements.txt`.
- Secret: `OPENAI_API_KEY` in the app's Streamlit secrets (never in the repo).
- Spending protection: 8 questions per session and 150 per day (`EUREGRAG_SESSION_LIMIT`, `EUREGRAG_DAILY_LIMIT`),
  or visitors can paste their own key. Also set a monthly limit in the OpenAI dashboard.
- Refresh the index after an update: `EUREGRAG_DB_PATH=deploy/chroma uv run python -m euregrag.rag.store` and copy `data/status.json` to `deploy/`.

## Tests and CI

```bash
uv run pytest                          # citation parsing; headless UI run with the model mocked
uv run python scripts/validate_eval.py # gold ids exist, change dates are real, languages agree
uv run python scripts/eval_gate.py     # fails if retrieval quality drops below eval/thresholds.json
# hosted configuration (OpenAI embeddings, deploy/chroma); needs OPENAI_API_KEY, costs under a cent:
EUREGRAG_EMBEDDER=openai EUREGRAG_DB_PATH=deploy/chroma uv run python scripts/eval_gate.py eval/thresholds_hosted.json
```

GitHub Actions runs lint, the tests, the question-set validation and the **retrieval quality gate** on every push
and pull request. The gate uses retrieval metrics only. The local-model gate needs no key; a second job gates the hosted
configuration (OpenAI embeddings over `deploy/chroma`) and so needs the `OPENAI_API_KEY` repo secret (under a cent per run). Floors sit
about 0.05 below the measured baseline, because approximate search moves results by about one question
(0.022) between runs. Tests that need the index are skipped when the data is absent; in CI the data comes from a
release snapshot (`scripts/make_snapshot.sh`) instead of a 25-minute rebuild.

## Project layout

```
src/euregrag/
  ingest/        fetch and parse sources
    finlex_fetch.py    incremental download of consolidated Finnish statute versions
    finlex_parse.py    XML to dated section history
    eu_fetch.py        GDPR and EU AI Act download (second corpus, used for benchmarking)
    eu_parse.py        EU Official Journal XHTML to articles, recitals, annexes
  rag/
    store.py           Chroma index, incremental embedding, filtered search
    rewrite.py         query rewriting (cached)
    rerank.py          cross-encoder reranking
    diff.py            version history as removed/added lines
    chat.py            tool-using chatbot with grounding rules
  app.py               Streamlit demo UI
  ui/citations.py      turns citations in an answer into the statute text behind them
  update.py            the update job: fetch, parse, index, write status, change report and docs/law_updates.md
  evaluate.py          evaluation harness: retrieval metrics and answer checks, pluggable retrievers
tests/                pytest: citation parsing and a headless run of the app with the model mocked
.github/workflows/     ci.yml (lint, tests, quality gate), update-law.yml (daily law update PR)
deploy/                hosted demo: entry point, requirements, prebuilt index (chroma), status.json
docs/law_updates.md    log of every law update the job has applied
eval/                  draft question sets with gold section IDs (eu_questions, fi_migration_questions)
scripts/               validate_eval.py, show_unit.py (inspect a unit in all languages)
data/                  generated, git-ignored; rebuilt by the commands above
```

## Roadmap

1. [x] **Ingest.** Finnish Aliens Act: 74 consolidated versions (2015 to 2026) in Finnish and Swedish; EU corpus
       (GDPR, AI Act) parsed into 1,734 citable units.
2. [x] **Index.** 2,981 chunks of section history in Chroma with date and language metadata; incremental.
       Smoke-tested: Finnish, Swedish and English queries find the right sections, and date and history
       filters return the correct version. Retrieval quality is not yet measured (step 5).
3. [~] **Chatbot.** Works end to end with an OpenAI model. Early finding: pure vector search fails on bare
       section numbers ("17 c §"), so I added an exact `get_section` lookup. A manual check of one trend answer
       found correct dates, amending statutes and the main changes, but one omitted change. Systematic
       evaluation is step 5.
4. [~] **Update job.** Fetch, parse, re-embed only changes, status file and change report. Tested end to end by
       deleting the newest version locally: it was refetched and re-parsed with zero chunks re-embedded.
       Scheduled daily as a GitHub Action that opens a pull request (see above); the no-change path is tested,
       a genuinely new amendment has not been seen yet.
5. [~] **Evaluate the naive baseline.** 75 questions on the Aliens Act (25 base questions in EN, FI, SV: current
       law, multi-section, point-in-time, "what changed" with expected change dates, unanswerable), plus a
       63-question draft set for the EU corpus. EN and FI questions are hand-reviewed; SV is still draft.
       The harness (`python -m euregrag.evaluate`) scores retrieval (hit@k, MRR, recall, nDCG) without an LLM,
       and answers with deterministic checks (are citations backed by retrieved text, are gold sections cited,
       are the expected amendments mentioned, does it refuse out-of-scope questions).
       *Baseline retrieval, 45 reviewed questions (results move by about one question between runs because
       the vector search is approximate):* gold section in top 5 for 84% (English 77%, Finnish 91%),
       MRR 0.84. Weakest on "was this in force on date X" (50%). Questions written close to section titles
       are easy, so treat these as optimistic.
       *Answer-level, 51 reviewed EN/FI questions (one run, gpt-4o, about $0.9):* every cited section was backed
       by retrieved text (45/45); the gold section was cited 86% of the time; the 6 out-of-scope questions were
       all refused; "what changed" answers covered 85% of the expected amendments (weakest 40 to 60% on a
       section with 5 changes). The checks are deterministic and miss correctness: one point-in-time answer
       was fully cited yet wrong (it mistook border supervision for the new screening rules). Single run,
       small sample and non-deterministic generation, so differences of a few points are noise. An LLM judge
       validated against human labels is the next step.
6. [~] **Improve retrieval, one technique at a time, measured against the baseline** (retrieval metrics, 45
       reviewed questions):
       - **BM25 hybrid search: no gain, not adopted.** Fusing keyword and dense results lowered MRR from 0.84
         to 0.71 to 0.75 across a small grid of stemmer lengths and fusion weights (tuned on the same
         questions, so even that is optimistic). It helped slightly on "what changed" questions (MRR 0.75 to
         0.82) and hurt single-section ones. Likely reasons: every section shares the same domain vocabulary,
         so keywords discriminate poorly; English questions share no words with Finnish text; and the
         multilingual embedding model is already strong here. Exact section numbers are handled by the
         `get_section` lookup instead. Code kept in `rag/store.py` (`--retriever hybrid`).
       - **Query rewriting (gpt-4o-mini, cached, about $0.002 for all 45 questions): helps English, neutral
         elsewhere.** Rewriting alone lowered MRR (0.84 to 0.78) because it degrades Finnish questions.
         Searching with the original plus the rewrite was neutral overall, better on 5 and worse on 1 English
         questions, and 2 better and 2 worse on Finnish. Rewriting only non-Finnish/Swedish questions gave
         MRR 0.86 and hit@5 0.89 (vs 0.84 and 0.84), but I chose that rule after seeing the per-language
         results, so it needs fresh questions to confirm. In the deployed chatbot the explicit step is
         redundant: the model already writes Finnish queries, and the queries it actually issued retrieve a
         gold section in the top 5 for 91% of questions (English 91%, Finnish 91%), closing the English gap
         (caveat: exact `get_section` lookups inflate this for questions that name a section).
       - **Reranking (local multilingual cross-encoder `bge-reranker-v2-m3`, no API cost): the best technique
         so far.** Re-scoring the dense top 30 raised MRR 0.84 to 0.89 and hit@5 0.84 to 0.93 (English
         hit@5 77% to 96%, Finnish unchanged); better on 7 questions and worse on 2 (both about entry bans).
         Re-scoring only the top 10 kept most of the gain (MRR 0.87, hit@5 0.91). Cost is latency on a laptop
         CPU: about +3.6 s per query for 30 candidates, +1.1 s for 10. Not yet measured end to end in the
         chatbot, where the agent's own queries already retrieve well; opt in with `EUREGRAG_RERANK=1`.
         Point-in-time questions about repealed text stay at 50%.
       - [ ] Context compression.
       - **Version-diff history for "what changed" questions (now the default; `EUREGRAG_VERSION_DIFF=0` turns
         it off).** Instead of the full text of every version, the tool returns the first version plus the
         sentences removed and added in each amendment. This alone halved input tokens (14.1k to 7.3k per
         question, cost -43%) and raised amendment coverage from 0.87 to 0.92, but 2 of 11 answers dropped
         the required citation format.
       - **Citation enforcement (default on).** If an answer that used the search tools has no bracketed
         citation, the model gets one reminder and rewrites from the passages it already has (no new search;
         refusals pass through unchanged). With both changes, on the 11 change questions (temperature 0, one
         run each): amendment coverage 0.93, citations backed 1.00, 7.6k input tokens per question, 1 retry.
         Single runs on a small set, so the coverage gain is within noise; the cost reduction and restored
         citations are the solid results. Finnish change questions still miss more intermediate amendments
         than English ones (0.60 to 0.86 vs 1.00 on most).
7. [ ] **Add Sweden** (Utlänningslagen 2005:716) for Finland vs Sweden comparison questions. Deferred: no
       reliable open source found yet.
8. [~] **Ship it.** Demo UI done (Streamlit): ask in English, Finnish or Swedish; every citation in the answer
       opens the statute text in force on that date; a "what I searched" panel; data freshness in the sidebar;
       citations that match no stored section are flagged. Of 56 real answers, all 136 citations resolved to
       a stored passage (this checks the cited text exists, not that the claim is right). CI with a retrieval quality gate
       is set up. Hosted-demo setup (OpenAI embeddings, prebuilt index, spend limits) is committed, see above; deployed on Streamlit Community Cloud and checked with a live question. Still to do: side-by-side "naive vs improved" view, short demo video.

## Scaling beyond one statute

This project indexes about 3,000 chunks of one statute. For 10,000+ documents in mixed formats, the same pipeline
would grow like this (a design sketch, not implemented here):

1. **Ingest:** one parser per format (PDF, HTML, DOCX, XML) that outputs the same record: text plus metadata
   (source, type, date, topic). OCR only for scanned files.
2. **Dedupe and hash:** skip anything already seen or unchanged.
3. **Chunk:** split by headings and sections, and repeat the title in each chunk.
4. **Tag:** attach the metadata to every chunk.
5. **Embed everything once:** cache by content hash, re-embed only changes. (Embedding is a one-off cost; the
   saving at query time comes from filtering, not from embedding less.)
6. **Store:** vectors and tags in a database built for scale (pgvector, Qdrant).
7. **Route at question time:** a rule or small model picks the filters (jurisdiction, document type, date).
8. **Filter, then search:** drop non-matching chunks first, then run the vector search on the rest for the top
   50 to 100. This is the main speed and noise saver, and it is already done here for date and language.
9. **Rerank:** re-order those candidates and keep the top 5 to 10. Measured here as the best single technique.
10. **Answer:** the LLM sees only those passages and must cite them. A small model for routing and rewriting and a
    large one only for the final answer keeps cost down.
11. **Update:** a scheduled job re-ingests only what changed (already built here).
12. **Evaluate:** a fixed question set per source in CI, checking retrieval and citations (already built here).

## Towards a more agentic RAG

The chatbot is already partly agentic: the model chooses which tool to call (`search_law`, `get_section`),
searches again when results are thin, and stops after at most 6 steps. What it does not do yet is plan, check
itself, or act. Possible next steps (a design sketch, not implemented; each would need measuring on the eval set
first, as every technique above was):

- **Planner:** split a complex question into sub-questions, run each, then combine the results.
- **Self-check loop:** verify every citation against the retrieved text before answering, and search again or
  decline if one is unsupported. Today the app only flags unmatched citations after the fact.
- **Routing:** pick the source per question (law text, amendment history, case law, web fallback); a small model
  routes and a large one answers.
- **Query repair:** if the top results look weak, rewrite the query and retry instead of answering from poor
  passages.
- **Memory:** remember the user's situation (for example permit type) across turns.
- **Action tools:** compute deadlines, build a document checklist, or compare two versions on its own.
- **Event-driven agents:** when the update job finds a new amendment, also notify and re-run the evaluation.
- **Guardrails:** step limits, a cost cap per question, and human approval before any action with side effects.

**Where it would pay off:** multi-hop questions (a rule plus its exceptions), time-based questions ("what applied
on date X", "what changed since Y"), cross-source comparison (Finland vs Sweden, law vs guidance), compliance
checklists, case triage, and monitoring which documents a new amendment affects. **Where it would not:** simple
lookups ("what does section 121 say?") are cheaper and faster with plain RAG, since every extra agent step adds
latency and cost.

## Limitations

- Source texts are Finlex *consolidated* versions, which are **not authoritative**; amendments appear with a
  delay. This is an information tool, **not legal advice**.
- One statute so far. Questions about other laws, or other countries, are refused by design.
- One 2021 amendment's consolidated text carries a placeholder date (2100-01-01); versions are ordered by
  amending-statute id and that section history is flagged as estimated.

## Licence

Copyright (c) 2026 emmanguyen102. **All rights reserved:** the repository is public to be viewed, not reused, and
may not be used to train or build AI systems. See [LICENSE](LICENSE). Third-party data below keeps its own licence.

## Data and licences

- Finnish legislation: [Finlex open data](https://finlex.fi/en/open-data), CC BY 4.0.
- EU legislation: Publications Office of the EU, reused under the Commission's reuse policy (CC BY 4.0).
