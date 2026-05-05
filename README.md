# Autonomous Research Assistant with Multi-Step Reasoning

A multi-agent AI system that performs an end-to-end **autonomous literature
review** on any research topic. Built with **LangChain**, **LangGraph**, and
**RAG** over **FAISS / Chroma** vector stores, exposed through a
**Streamlit** UI and a Jupyter notebook walkthrough.

> Given a topic, the assistant **plans → searches arXiv → processes
> papers → embeds them → retrieves relevant context → summarises →
> compares → and writes a polished research report** with downloadable
> Markdown / PDF outputs and a follow-up Q&A interface.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [Setup](#setup)
5. [Running the app](#running-the-app)
6. [Notebook walkthrough](#notebook-walkthrough)
7. [Programmatic usage](#programmatic-usage)
8. [Configuration reference](#configuration-reference)
9. [Evaluation metrics](#evaluation-metrics)
10. [Troubleshooting](#troubleshooting)
11. [Roadmap](#roadmap)

---

## Features

- **Planner Agent** – decomposes the user query into structured steps.
- **arXiv Search Tool** – fetches top-N papers (title, authors, abstract,
  URL, categories) with optional PDF download.
- **Document Processor** – cleans text, unwraps PDFs, chunks via
  `RecursiveCharacterTextSplitter`.
- **Pluggable embeddings** – HuggingFace sentence-transformers (default,
  free) or OpenAI embeddings.
- **Pluggable vector store** – FAISS (default) or Chroma, both persisted
  to disk.
- **Hybrid retrieval** – BM25 + dense via `EnsembleRetriever`.
- **Multi-agent orchestration with LangGraph** – Planner → Search →
  Summarizer → Comparison → Report Writer, with a graceful sequential
  fallback if LangGraph isn't installed.
- **RAG-based follow-up Q&A** with **inline source citations**.
- **Downloadable artefacts** – Markdown report, PDF (ReportLab),
  comparison, summaries, and raw paper metadata as JSON.
- **Offline LLM fallback** – the pipeline still runs (with templated
  text) when no `OPENAI_API_KEY` is configured, so demos and CI work
  out of the box.
- **Production-style code** – modular, typed, logged, no hardcoded keys,
  fully driven by `.env`.

---

## Architecture

```
                     ┌────────────────────────────────────────────────────┐
                     │                                                    │
   user topic        │                                                    │
       │             │       ┌─────────────────────────────────────┐      │
       ▼             │       │            LangGraph                │      │
┌───────────────┐    │       │        (StateGraph workflow)        │      │
│ Streamlit UI  │────┼──►    │                                     │      │
└───────────────┘    │       │  Planner ─► Search ─► Summarizer ─► │      │
                     │       │        Comparison ─► Report Writer  │      │
                     │       └─────────────────────────────────────┘      │
                     │                       │                            │
                     │                       ▼                            │
                     │     ┌──────────────────────────────────────────┐   │
                     │     │              RAG layer                   │   │
                     │     │   arXiv → chunks → embeddings → FAISS    │   │
                     │     │       ↓ retrieve top-k (hybrid BM25+dense)   │
                     │     └──────────────────────────────────────────┘   │
                     │                       │                            │
                     │                       ▼                            │
                     │   report.md / report.pdf / summaries.json /        │
                     │   comparison.md / papers.json (in outputs/)        │
                     │                                                    │
                     └────────────────────────────────────────────────────┘
```

Each block in the diagram corresponds 1-to-1 to a module under `src/`.

---

## Project structure

```
Final_Capstone_Project/
├── app.py                    # Streamlit UI
├── project.ipynb             # Full step-by-step notebook
├── requirements.txt
├── README.md
├── .env.example              # Environment variable template
├── .streamlit/config.toml
│
├── src/
│   ├── __init__.py
│   ├── config.py             # Centralised settings (loads .env)
│   ├── llm.py                # LLM factory + offline fallback
│   ├── paper_search.py       # arXiv API wrapper
│   ├── document_processor.py # Cleaning, PDF loading, chunking
│   ├── embeddings.py         # HF / OpenAI embedding factory
│   ├── vector_store.py       # FAISS / Chroma + hybrid retriever
│   ├── rag_pipeline.py       # Search → index → retrieve → ask()
│   ├── agents.py             # LangGraph multi-agent workflow
│   └── report_generator.py   # Markdown / PDF / JSON output
│
├── data/                     # PDF cache + persisted vector indexes
│   └── vector_store/
│
└── outputs/                  # Timestamped run folders with artefacts
```

---

## Setup

### 1. Clone and install

```bash
git clone <your-fork-url> Final_Capstone_Project
cd Final_Capstone_Project

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then edit .env
```

Minimal `.env` to enable real LLM output:

```ini
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key
OPENAI_MODEL=gpt-4o-mini

EMBEDDING_PROVIDER=huggingface     # free, local
VECTOR_STORE=faiss
DEFAULT_NUM_PAPERS=5
```

> **No key?** No problem — the system falls back to an extractive
> `OfflineLLM` so the entire pipeline runs without network access. Output
> won't be production-quality, but every node executes.

---

## Running the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

1. Type a research topic, e.g. _"Self-supervised learning for medical
   image segmentation"_.
2. Pick how many papers to retrieve (1–10).
3. Click **Start Research**.
4. Browse the tabs: Plan, Papers, Summaries, Comparison, Final Report,
   Follow-up Q&A, Downloads.

---

## Notebook walkthrough

```bash
jupyter notebook project.ipynb
```

The notebook runs every module in order, with explanations, sample
queries, lightweight tests and simple evaluation metrics.

---

## Programmatic usage

```python
from src.agents import run_research_workflow
from src.report_generator import ReportGenerator

result = run_research_workflow(
    topic="graph neural networks for drug discovery",
    num_papers=5,
)

print(result.report)
ReportGenerator().save(
    topic=result.topic,
    report_markdown=result.report,
    summaries=result.summaries,
    comparison=result.comparison,
    papers=result.papers,
    plan=result.plan,
)

# Follow-up Q&A using the same vector store
qa = result.rag.ask("Which paper reports the highest AUC?")
print(qa.answer)
print(qa.formatted_sources())
```

---

## Configuration reference

All settings are read from environment variables (or a `.env` file) at
import time. See `src/config.py` for the dataclass.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `openai` | `openai` or anything else (offline fallback). |
| `OPENAI_API_KEY` | _empty_ | Required for real OpenAI generations. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model name. |
| `OPENAI_TEMPERATURE` | `0.2` | Sampling temperature. |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` or `openai`. |
| `HUGGINGFACE_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HF model id. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model. |
| `VECTOR_STORE` | `faiss` | `faiss` or `chroma`. |
| `VECTOR_STORE_DIR` | `./data/vector_store` | Persisted index directory. |
| `DEFAULT_NUM_PAPERS` | `5` | Papers fetched when no slider value is given. |
| `ARXIV_DOWNLOAD_PDFS` | `false` | Download full PDFs (slower, richer text). |
| `ARXIV_PDF_DIR` | `./data/pdfs` | Where to cache downloaded PDFs. |
| `OUTPUT_DIR` | `./outputs` | Root for run artefacts. |
| `CHUNK_SIZE` | `1000` | Characters per chunk. |
| `CHUNK_OVERLAP` | `150` | Chunk overlap. |
| `RETRIEVAL_TOP_K` | `5` | Default number of retrieved chunks. |

---

## Evaluation metrics

The notebook computes three simple, transparent quality signals:

- **Relevance** – fraction of retrieved chunks whose metadata matches
  the queried paper title.
- **Groundedness** – fraction of generated summary fields whose
  keywords overlap with the source abstract.
- **Coverage** – fraction of retrieved papers actually referenced in the
  final report.

For production use, plug in [Ragas](https://github.com/explodinggradients/ragas)
or [TruLens](https://github.com/truera/trulens) for richer evaluation.

---

## Troubleshooting

- **`OPENAI_API_KEY` not detected** — the system falls back to
  `OfflineLLM`. Set the key in `.env` for real generations.
- **`ImportError: arxiv`** — run `pip install -r requirements.txt`.
- **FAISS install fails on Windows** — use `pip install faiss-cpu` from
  a recent Python (3.10–3.12). Alternatively, set `VECTOR_STORE=chroma`.
- **Slow embedding** — sentence-transformers download the model on first
  use; subsequent runs are cached. Switch to OpenAI embeddings for
  faster throughput on large corpora.
- **PDF extraction empty** — set `ARXIV_DOWNLOAD_PDFS=false` (default)
  and the pipeline will use the abstracts instead.

---

## Roadmap

- Add **Semantic Scholar** and **PubMed** sources.
- Persist the vector index per topic for incremental research.
- Use **LangGraph checkpointers** for resumable workflows.
- Add an **evaluator agent** (LLM-as-judge) to score groundedness.
- Few-shot, retrieval-augmented prompts for the Summarizer.
- CLI entry point: `python -m src.cli "your topic" --n 5`.

---

## License

This project is released for educational purposes as part of the
IIT Guwahati AI capstone.
