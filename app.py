"""Streamlit front-end for the Autonomous Research Assistant.

Run with::

    streamlit run app.py

Features
--------
* Topic input + slider for number of papers (1-10).
* Streaming progress for each agent node (Planner, Search, Summarizer,
  Comparison, Report Writer).
* Tabs for: papers, summaries, comparison, final report, follow-up Q&A.
* Downloadable Markdown and PDF reports.
* Memory-aware follow-up Q&A using the existing vector store.
"""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# Ensure local imports work when launched via `streamlit run app.py`.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import run_research_workflow, ResearchState  # noqa: E402
from src.config import settings  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402
from src.report_generator import ReportGenerator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Autonomous Research Assistant",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "result": None,
        "rag": None,
        "qa_history": [],
        "artefacts": {},
        "node_progress": {},
        "is_running": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown(
        """
        **Pipeline**
        - Planner Agent  
        - arXiv Search  
        - Document Processing  
        - Embeddings + Vector Store  
        - RAG Retrieval  
        - Summarizer Agent  
        - Comparison Agent  
        - Report Writer Agent
        """
    )
    st.divider()
    st.markdown("**Active settings** _(from `.env`)_")
    st.code(
        f"LLM provider     : {settings.llm_provider}\n"
        f"OpenAI key set   : {settings.has_openai}\n"
        f"OpenAI model     : {settings.openai_model}\n"
        f"Embedding prov.  : {settings.embedding_provider}\n"
        f"Vector store     : {settings.vector_store}\n"
        f"Chunk size       : {settings.chunk_size}\n"
        f"Top-K retrieval  : {settings.retrieval_top_k}",
        language="ini",
    )
    if not settings.has_openai and settings.llm_provider == "openai":
        st.warning(
            "OpenAI API key not detected — the system will fall back to an "
            "offline extractive LLM. Set `OPENAI_API_KEY` in `.env` for "
            "full-quality output."
        )

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("🧪 Autonomous Research Assistant")
st.caption(
    "Multi-agent LangGraph + RAG pipeline that searches arXiv, summarises and "
    "compares papers, and produces a structured research report."
)

input_col, control_col = st.columns([3, 1])
with input_col:
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. 'Self-supervised learning for medical image segmentation'",
    )
with control_col:
    num_papers = st.slider("Number of papers", 1, 10, settings.default_num_papers)

start_clicked = st.button(
    "Start Research",
    type="primary",
    use_container_width=True,
    disabled=st.session_state.is_running,
)


# ---------------------------------------------------------------------------
# Run workflow
# ---------------------------------------------------------------------------
def _run(topic: str, num_papers: int):
    progress_holder = st.empty()
    status_holder = st.empty()

    pipeline_steps = ["planner", "search", "summarizer", "comparison", "report"]
    progress = 0.0

    def progress_cb(node_name: str, state: ResearchState) -> None:
        nonlocal progress
        st.session_state.node_progress[node_name] = "done"
        idx = pipeline_steps.index(node_name) + 1 if node_name in pipeline_steps else 1
        progress = idx / len(pipeline_steps)
        progress_holder.progress(progress, text=f"Completed: {node_name}")

    rag = RAGPipeline()
    st.session_state.rag = rag
    status_holder.info("Running multi-agent workflow…")

    try:
        result = run_research_workflow(
            topic=topic,
            num_papers=num_papers,
            rag=rag,
            progress_cb=progress_cb,
        )
    except Exception as exc:  # noqa: BLE001
        status_holder.error(f"Workflow failed: {exc}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
        return None

    progress_holder.progress(1.0, text="Done.")
    status_holder.success("Workflow complete!")

    # Persist artefacts
    try:
        artefacts = ReportGenerator().save(
            topic=result.topic,
            report_markdown=result.report,
            summaries=result.summaries,
            comparison=result.comparison,
            papers=result.papers,
            plan=result.plan,
        )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not save artefacts: {exc}")
        artefacts = {}

    st.session_state.result = result
    st.session_state.artefacts = artefacts
    return result


if start_clicked:
    if not topic.strip():
        st.error("Please enter a research topic before starting.")
    else:
        st.session_state.is_running = True
        st.session_state.qa_history = []
        with st.spinner("Working through the multi-agent pipeline…"):
            _run(topic.strip(), num_papers)
        st.session_state.is_running = False


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = st.session_state.result
if result is not None:
    if result.errors:
        with st.expander("⚠️ Non-fatal warnings during the run"):
            for err in result.errors:
                st.write("-", err)

    tabs = st.tabs(
        [
            "🧭 Plan",
            "📚 Papers",
            "📝 Summaries",
            "🔍 Comparison",
            "📄 Final Report",
            "💬 Follow-up Q&A",
            "💾 Downloads",
        ]
    )

    # -------- Plan ----------------------------------------------------
    with tabs[0]:
        st.subheader("Planner output")
        for i, step in enumerate(result.plan, start=1):
            st.write(f"{i}. {step}")

    # -------- Papers --------------------------------------------------
    with tabs[1]:
        st.subheader(f"Retrieved papers ({len(result.papers)})")
        if not result.papers:
            st.info("No papers were retrieved. Try a different query.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "Title": p.title,
                        "Authors": ", ".join(p.authors[:5]),
                        "Published": p.published[:10] if p.published else "",
                        "Categories": ", ".join(p.categories),
                        "URL": p.url,
                    }
                    for p in result.papers
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            with st.expander("Show abstracts"):
                for p in result.papers:
                    st.markdown(f"### [{p.title}]({p.url})")
                    st.caption(", ".join(p.authors))
                    st.write(p.abstract)
                    st.divider()

    # -------- Summaries -----------------------------------------------
    with tabs[2]:
        st.subheader("Per-paper structured summaries")
        if not result.summaries:
            st.info("No summaries available.")
        for s in result.summaries:
            with st.container(border=True):
                st.markdown(f"#### [{s['title']}]({s.get('url', '')})")
                st.caption(", ".join(s.get("authors", [])))
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Objective**")
                    st.write(s.get("objective", ""))
                    st.markdown("**Method**")
                    st.write(s.get("method", ""))
                with c2:
                    st.markdown("**Key findings**")
                    st.write(s.get("key_findings", ""))
                    st.markdown("**Limitations**")
                    st.write(s.get("limitations", ""))

    # -------- Comparison ----------------------------------------------
    with tabs[3]:
        st.subheader("Comparison across papers")
        if result.comparison:
            st.markdown(result.comparison)
        else:
            st.info("Comparison was not generated.")

    # -------- Final Report --------------------------------------------
    with tabs[4]:
        st.subheader("Final research report")
        if result.report:
            st.markdown(result.report)
        else:
            st.info("No report was produced.")

    # -------- Follow-up Q&A -------------------------------------------
    with tabs[5]:
        st.subheader("Ask follow-up questions about these papers")
        st.caption(
            "Questions are answered via RAG over the freshly indexed corpus, "
            "with inline source citations."
        )
        rag: RAGPipeline | None = st.session_state.get("rag")
        question = st.text_input("Your question", key="qa_question")
        col1, col2 = st.columns([1, 1])
        ask_btn = col1.button("Ask", type="primary")
        clear_btn = col2.button("Clear history")
        if clear_btn:
            st.session_state.qa_history = []
            st.rerun()

        if ask_btn and question.strip():
            if rag is None or rag.vector_store.store is None:
                st.error("Please run the research workflow first.")
            else:
                with st.spinner("Retrieving and generating answer…"):
                    try:
                        qa = rag.ask(question.strip())
                        st.session_state.qa_history.append(qa)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Q&A failed: {exc}")

        for qa in reversed(st.session_state.qa_history):
            with st.container(border=True):
                st.markdown(f"**Q:** {qa.question}")
                st.markdown(qa.answer)
                if qa.sources:
                    st.markdown("**Sources**")
                    st.markdown(qa.formatted_sources())

    # -------- Downloads -----------------------------------------------
    with tabs[6]:
        st.subheader("Downloadable artefacts")
        artefacts: Dict[str, str] = st.session_state.get("artefacts", {})
        if not artefacts:
            st.info("Artefacts are not available — try re-running the workflow.")
        else:
            label_map = {
                "report_md": ("Markdown report", "text/markdown"),
                "report_pdf": ("PDF report", "application/pdf"),
                "comparison_md": ("Comparison (markdown)", "text/markdown"),
                "summaries_json": ("Summaries (JSON)", "application/json"),
                "papers_json": ("Papers metadata (JSON)", "application/json"),
                "plan_json": ("Plan (JSON)", "application/json"),
            }
            for key, (label, mime) in label_map.items():
                fp = artefacts.get(key)
                if not fp or not Path(fp).exists():
                    continue
                with open(fp, "rb") as fh:
                    st.download_button(
                        f"⬇️  {label}",
                        data=fh.read(),
                        file_name=Path(fp).name,
                        mime=mime,
                        use_container_width=True,
                    )
            run_dir = artefacts.get("run_dir")
            if run_dir:
                st.caption(f"All files stored under: `{run_dir}`")

else:
    st.info(
        "Enter a research topic above and click **Start Research** to launch "
        "the autonomous multi-agent pipeline."
    )
