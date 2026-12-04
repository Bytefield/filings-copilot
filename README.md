# Filings Copilot

Week 2 TAI Labs project: a local FastAPI service that ingests fictional NetBay filings, retrieves passages for a named tenant, and returns a grounded answer or an evidence state. The supplied starter and data come from [TAI’s course repository](https://github.com/akshika47/AI-Internship/tree/main/ai-fde-bootcamp/week-2/filings-copilot-starter).

## Course discrepancy

The enrolled Maven Week 2 assignment describes Harbourline policy clauses and 10 labelled queries, while the TAI Week 2 materials describe this separate Filings Copilot project and 15 queries. This repository implements the TAI version; the course team has not confirmed which assignment applies to the cohort.

## Setup

Requires Python 3.11+ and an OpenAI API key. Filings and notes are fictional. API calls share the question and retrieved passages with the configured provider; check project data-sharing settings before using real information. Embedding calls may be charged separately from any free generation allowance.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The starter index snapshot is included: import it with `python scripts/import_index.py`. To rebuild using the provided Markdown corpus instead, run `python scripts/ingest_all.py`; that makes embedding API calls. The snapshot was embedded with text-embedding-3-small; configure the same EMBEDDING_MODEL to import or search it. To change embedding models, use a fresh local index and rebuild it from the corpus. The reranker downloads its small model on first use.

Start the API:

```bash
uvicorn src.app:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001/docs to try `/ask` and `/ingest`. Run `python scripts/smoke.py` to check health and the cross-tenant refusal without making a model call. `/health` is independent of the model and index. Ingest accepts only the manifest's Markdown path and a listed tenant. To evaluate all 15 answers while the server is running, run `python scripts/run_answers.py`; it writes `runs/week-2/answers.jsonl` and exits nonzero when an expected evidence state or citation is missed.

For retrieval metrics, stop the server first because the local Qdrant directory permits one process at a time; run `python scripts/eval_retrieval.py`. It records the top five IDs and writes `docs/retrieval-report.md`. Run `pytest -q` for local tests. `python scripts/export_index.py` exports the local index snapshot after ingestion.

## Design and limits

- Chunk on headings and printed page markers, retaining tenant, filing, page and supersession metadata. Qdrant stores dense embeddings; BM25 scores the same permitted chunks; RRF fuses rankings; FlashRank TinyBERT reranks the candidates.
- Tenant filtering happens in the vector-store query and before the keyword index is constructed. An explicitly named other-tenant request returns no records. **Tenant IDs are caller supplied: this is a local exercise, not authentication or production authorization.** Do not expose the service to untrusted users or real customer data.
- A model drafts answers from retrieved chunks. The application rejects citations outside the retrieved set, requires citations for non-missing evidence and two for conflicts, and forces a non-assertive response for missing evidence. These checks do not prove that a citation supports a claim; a human must review it. Missing evidence is a model decision, not a calibrated retrieval-score threshold.
- Superseded passages are excluded unless the question explicitly names an older period. A heuristic marks an answer stale when the strongest keyword hit was superseded and the answer cites its replacement; queries explicitly asking for current data are treated separately. This heuristic was revised after inspecting the provided cases, so those cases are not a held-out evaluation.
- The 15 case corpus is small and synthetic. The service and local JSONL artifacts have no authentication, deletion policy, or production observability. See [the retrieval report](docs/retrieval-report.md) for measured misses and [design decisions](docs/retrieval.md).
