"""Streamlit UI for the AI-Powered Document Understanding & Learning Assistant."""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import settings
from database.db import DatabaseManager
from features.chat import QUICK_STUDY_PROMPTS, StudyChatService
from features.mcq_generator import MCQGenerator, MCQItem
from features.notes_generator import NOTE_TYPES, NotesGenerator
from features.quiz import QuizEngine
from features.summarizer import DocumentSummarizer
from features.viva_generator import VIVA_CATEGORIES, VivaGenerator
from rag.pipeline import RAGPipeline
from utils.helpers import format_file_size
from utils.validators import validate_uploaded_file

st.set_page_config(
    page_title="RAG Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle academic UI styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    .citation-box {
        background: #f1f5f9;
        border-left: 4px solid #2563eb;
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_core_services():
    """Initialize and cache DB, RAG pipeline, and feature services."""
    db = DatabaseManager()
    pipeline = RAGPipeline(db=db)
    chat_service = StudyChatService(pipeline=pipeline, db=db)
    summarizer = DocumentSummarizer(pipeline=pipeline)
    notes_gen = NotesGenerator(pipeline=pipeline)
    mcq_gen = MCQGenerator(pipeline=pipeline)
    quiz_engine = QuizEngine(db=db)
    viva_gen = VivaGenerator(pipeline=pipeline)
    return {
        "db": db,
        "pipeline": pipeline,
        "chat": chat_service,
        "summarizer": summarizer,
        "notes": notes_gen,
        "mcq": mcq_gen,
        "quiz": quiz_engine,
        "viva": viva_gen,
    }


services = get_core_services()
db: DatabaseManager = services["db"]
pipeline: RAGPipeline = services["pipeline"]
chat_service: StudyChatService = services["chat"]
summarizer: DocumentSummarizer = services["summarizer"]
notes_gen: NotesGenerator = services["notes"]
mcq_gen: MCQGenerator = services["mcq"]
quiz_engine: QuizEngine = services["quiz"]
viva_gen: VivaGenerator = services["viva"]


# ---------------- Cached Fast Lookups ----------------
@st.cache_data(ttl=25, show_spinner=False)
def get_llm_status(provider_key: str, has_groq_key: bool) -> Tuple[bool, List[str], str, str]:
    """Check active LLM provider (Groq Cloud or local Ollama) with caching."""
    active_provider = pipeline.llm.active_provider()
    if active_provider == "groq":
        ok = pipeline.llm.groq.is_available()
        models = pipeline.llm.groq.list_models(ttl_sec=60.0) if ok else list(settings.groq_recommended_models)
        active = pipeline.llm.groq.resolve_active_model()
        return ok, models, active, "groq"
    models = pipeline.llm.ollama.list_local_models(ttl_sec=20.0)
    ok = len(models) > 0 or pipeline.llm.ollama._ping()
    active = pipeline.llm.ollama.resolve_active_model() if ok else settings.ollama_model
    return ok, models, active, "ollama"


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_user():
    return db.get_user()


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_documents():
    return db.list_documents()


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_quizzes():
    return db.list_quiz_results()


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_learning_history():
    return db.list_learning_history(limit=25)


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_chat_history(limit: int = 40):
    return chat_service.get_history(limit=limit)


@st.cache_data(ttl=120, show_spinner=False)
def build_cached_exports(title: str, notes_md: str, citations_key: str, _citations):
    """Build DOCX & PDF export bytes once per generated note."""
    docx_b = notes_gen.export_docx_bytes(title, notes_md, _citations)
    pdf_b = notes_gen.export_pdf_bytes(title, notes_md, _citations)
    return docx_b, pdf_b


def invalidate_data_cache() -> None:
    """Clear short-lived DB caches after mutations."""
    get_cached_user.clear()
    get_cached_documents.clear()
    get_cached_quizzes.clear()
    get_cached_learning_history.clear()
    get_cached_chat_history.clear()


# Initialize session state defaults
user_profile = get_cached_user()
if "llm_provider" not in st.session_state:
    st.session_state["llm_provider"] = settings.llm_provider
if "groq_api_key" not in st.session_state:
    st.session_state["groq_api_key"] = ""

pipeline.llm.set_provider(st.session_state["llm_provider"])
if st.session_state["groq_api_key"]:
    pipeline.llm.set_groq_api_key(st.session_state["groq_api_key"])

llm_ok, installed_models, default_model, active_provider = get_llm_status(
    st.session_state["llm_provider"],
    pipeline.llm.groq.is_available(),
)

if "language" not in st.session_state:
    st.session_state["language"] = user_profile.get("preferred_language", "English")
if "selected_model" not in st.session_state:
    st.session_state["selected_model"] = default_model
elif active_provider == "groq" and (
    st.session_state["selected_model"] == settings.ollama_model
    or st.session_state["selected_model"] in settings.recommended_models
    or ":latest" in st.session_state["selected_model"]
):
    st.session_state["selected_model"] = default_model
if "top_k" not in st.session_state:
    st.session_state["top_k"] = settings.top_k
if "use_hybrid" not in st.session_state:
    st.session_state["use_hybrid"] = settings.use_hybrid_search
if "sim_threshold" not in st.session_state:
    st.session_state["sim_threshold"] = settings.similarity_threshold
if "chunk_size" not in st.session_state:
    st.session_state["chunk_size"] = settings.chunk_size
if "chunk_overlap" not in st.session_state:
    st.session_state["chunk_overlap"] = settings.chunk_overlap
if "num_ctx" not in st.session_state:
    st.session_state["num_ctx"] = settings.ollama_num_ctx
if "max_context_chars" not in st.session_state:
    st.session_state["max_context_chars"] = settings.max_context_chars
if "generated_mcqs" not in st.session_state:
    st.session_state["generated_mcqs"] = []
if "quiz_questions" not in st.session_state:
    st.session_state["quiz_questions"] = []
if "quiz_topic" not in st.session_state:
    st.session_state["quiz_topic"] = "Study Quiz"
if "quiz_report" not in st.session_state:
    st.session_state["quiz_report"] = None
if "generated_notes" not in st.session_state:
    st.session_state["generated_notes"] = ("", [])
if "generated_viva" not in st.session_state:
    st.session_state["generated_viva"] = []
if "upload_status_rows" not in st.session_state:
    st.session_state["upload_status_rows"] = []
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Home Dashboard"

# Sync runtime retrieval & LLM settings
settings.use_hybrid_search = bool(st.session_state["use_hybrid"])
settings.similarity_threshold = float(st.session_state["sim_threshold"])
settings.chunk_size = int(st.session_state["chunk_size"])
settings.chunk_overlap = int(st.session_state["chunk_overlap"])
settings.ollama_num_ctx = int(st.session_state["num_ctx"])
settings.max_context_chars = int(st.session_state["max_context_chars"])

all_docs_cached = get_cached_documents()
indexed_docs_cached = [d for d in all_docs_cached if d.processing_status == "Indexed"]


def render_doc_selector(key_prefix: str) -> List[str] | None:
    """Render multiselect filter for indexed documents; returns None for all docs."""
    if not indexed_docs_cached:
        return None
    label_to_id = {f"{d.file_name} ({d.num_pages}p)": d.doc_id for d in indexed_docs_cached}
    chosen = st.multiselect(
        "Filter Study Materials (leave empty to search all)",
        options=list(label_to_id.keys()),
        key=f"{key_prefix}_doc_filter",
    )
    return [label_to_id[lbl] for lbl in chosen] if chosen else None


# ---------------- Sidebar Navigation ----------------
with st.sidebar:
    st.title("📚 Study Assistant")
    st.caption("Cloud Groq + Local Ollama RAG Companion")

    if llm_ok and active_provider == "groq":
        st.success(f"Groq Cloud Online | `{st.session_state['selected_model']}`")
        if st.button("🔄 Refresh Models"):
            get_llm_status.clear()
            st.rerun()
    elif llm_ok:
        st.success(f"Ollama Online | `{st.session_state['selected_model']}`")
        sb_c1, sb_c2 = st.columns(2)
        if sb_c1.button("⚡ Warm Up", help="Preload LLM into GPU/RAM for faster replies"):
            with st.spinner("Loading model..."):
                if pipeline.llm.warm_up(st.session_state["selected_model"]):
                    st.toast("LLM loaded in memory!", icon="⚡")
                else:
                    st.toast("Could not warm up model.", icon="⚠️")
        if sb_c2.button("🔄 Refresh"):
            get_llm_status.clear()
            st.rerun()
    else:
        st.warning("LLM Offline (extractive fallback active)")
        with st.expander("🔑 Connect Groq API Key"):
            sidebar_key = st.text_input(
                "Groq API Key",
                value=st.session_state["groq_api_key"],
                type="password",
                placeholder="gsk_...",
                help="Free API key from console.groq.com (or set GROQ_API_KEY in Streamlit Secrets).",
            )
            if st.button("Connect Groq", type="primary"):
                st.session_state["groq_api_key"] = sidebar_key.strip()
                pipeline.llm.set_groq_api_key(st.session_state["groq_api_key"])
                get_llm_status.clear()
                st.rerun()
        if st.button("🔄 Check LLM"):
            get_llm_status.clear()
            st.rerun()

    nav_options = [
        "Home Dashboard",
        "Document Upload & Status",
        "Intelligent Chat",
        "Notes Generator",
        "MCQ Generator",
        "Quiz Interface",
        "Viva Preparation",
        "Document Library",
        "Settings",
    ]
    page = st.radio(
        "Navigation",
        options=nav_options,
        index=nav_options.index(st.session_state["nav_page"])
        if st.session_state["nav_page"] in nav_options
        else 0,
    )
    st.session_state["nav_page"] = page

    st.divider()
    st.session_state["language"] = st.selectbox(
        "Response Language",
        options=["English", "Hindi"],
        index=0 if st.session_state["language"] == "English" else 1,
    )
    st.metric("Indexed Documents", len(indexed_docs_cached))
    st.metric("Vector Chunks", pipeline.vector_store.total_chunks)


# ---------------- 1. Home Dashboard ----------------
if page == "Home Dashboard":
    st.header("🏠 AI-Powered Document Understanding & Learning Dashboard")
    st.write(
        f"Welcome, **{user_profile.get('display_name', 'Student Learner')}**! "
        "Upload your PDFs, Word notes, slides, CSVs, or scanned images to chat with source citations, "
        "generate exam notes, practice MCQs, take interactive quizzes, and prepare for viva exams."
    )

    docs = all_docs_cached
    quizzes = get_cached_quizzes()
    history = get_cached_learning_history()
    chat_turns = len(get_cached_chat_history(limit=200))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uploaded Documents", len(docs))
    c2.metric("Indexed Chunks", pipeline.vector_store.total_chunks)
    c3.metric("Chat Messages", chat_turns)
    avg_score = (
        sum(q.score_percent for q in quizzes) / len(quizzes) if quizzes else 0.0
    )
    c4.metric("Avg Quiz Score", f"{avg_score:.1f}%" if quizzes else "N/A")

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📊 Document & Chunk Distribution")
        if docs:
            df_docs = pd.DataFrame(
                [
                    {
                        "Document": d.file_name,
                        "Type": d.file_type.upper(),
                        "Pages": d.num_pages,
                        "Chunks": d.chunk_count,
                    }
                    for d in docs
                ]
            )
            fig = px.bar(
                df_docs,
                x="Document",
                y="Chunks",
                color="Type",
                text="Pages",
                title="Indexed Chunks per Document",
            )
            fig.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Upload your first study document in **Document Upload & Status** to see analytics.")

    with col_right:
        st.subheader("📈 Quiz Performance Trend")
        if quizzes:
            df_q = pd.DataFrame(
                [
                    {
                        "Attempt": f"#{i + 1} ({q.topic[:18]})",
                        "Score (%)": q.score_percent,
                        "Difficulty": q.difficulty,
                    }
                    for i, q in enumerate(reversed(quizzes))
                ]
            )
            fig_q = px.line(
                df_q,
                x="Attempt",
                y="Score (%)",
                markers=True,
                title="Recent Quiz Scores",
            )
            fig_q.update_yaxes(range=[0, 105])
            fig_q.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_q, width="stretch")
        else:
            st.info("Complete a quiz in **Quiz Interface** to track your learning progress.")

    st.subheader("🕒 Recent Learning Activity")
    if history:
        act_df = pd.DataFrame(
            [
                {
                    "Time": h.created_at,
                    "Activity": h.activity_type.upper(),
                    "Detail": h.title,
                }
                for h in history[:12]
            ]
        )
        st.dataframe(act_df, width="stretch", hide_index=True)
    else:
        st.caption("No study activity recorded yet.")


# ---------------- 2 & 3. Document Upload & Processing Status ----------------
elif page == "Document Upload & Status":
    st.header("📤 Document Upload & Processing Status")
    st.write(
        "Supported formats: **PDF** (digital & scanned via OCR), **DOCX**, **PPTX**, **TXT**, **CSV**, and **Images** (PNG/JPG/TIFF/BMP). "
        f"Max file size: **{settings.max_file_size_mb} MB**."
    )

    uploaded_files = st.file_uploader(
        "Select one or more study documents",
        type=[ext.lstrip(".") for ext in settings.allowed_extensions],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Uploaded Documents", type="primary"):
        progress_bar = st.progress(0)
        status_rows = []
        total = len(uploaded_files)

        for idx, up_file in enumerate(uploaded_files, start=1):
            raw_bytes = up_file.getvalue()
            ok, msg = validate_uploaded_file(up_file.name, len(raw_bytes))
            if not ok:
                status_rows.append(
                    {
                        "File Name": up_file.name,
                        "File Type": os.path.splitext(up_file.name)[1].lower(),
                        "File Size": format_file_size(len(raw_bytes)),
                        "Pages": 0,
                        "Extraction Status": "Rejected",
                        "Processing Status": f"Validation Error: {msg}",
                        "OCR Used": "No",
                    }
                )
                progress_bar.progress(idx / total)
                continue

            with st.spinner(f"Extracting, cleaning, chunking, and embedding '{up_file.name}'..."):
                try:
                    t_start = time.perf_counter()
                    rec = pipeline.ingest_document(raw_bytes, up_file.name)
                    elapsed_s = time.perf_counter() - t_start
                    status_rows.append(
                        {
                            "File Name": rec.file_name,
                            "File Type": rec.file_type,
                            "File Size": format_file_size(rec.file_size),
                            "Pages": rec.num_pages,
                            "Extraction Status": rec.extraction_status,
                            "Processing Status": f"{rec.processing_status} ({rec.chunk_count} chunks in {elapsed_s:.2f}s)",
                            "OCR Used": "Yes" if rec.ocr_used else "No",
                        }
                    )
                except Exception as exc:
                    status_rows.append(
                        {
                            "File Name": up_file.name,
                            "File Type": os.path.splitext(up_file.name)[1].lower(),
                            "File Size": format_file_size(len(raw_bytes)),
                            "Pages": 0,
                            "Extraction Status": "Error",
                            "Processing Status": f"Failed: {exc}",
                            "OCR Used": "No",
                        }
                    )
            progress_bar.progress(idx / total)

        invalidate_data_cache()
        st.session_state["upload_status_rows"] = status_rows
        st.success("Document processing batch completed!")

    st.subheader("⚙️ Latest Processing Status")
    if st.session_state["upload_status_rows"]:
        st.dataframe(
            pd.DataFrame(st.session_state["upload_status_rows"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Upload files above and click **Process & Index Uploaded Documents**.")

    st.subheader("📋 All Indexed Documents Summary")
    if all_docs_cached:
        df_all = pd.DataFrame(
            [
                {
                    "File Name": d.file_name,
                    "File Type": d.file_type,
                    "File Size": format_file_size(d.file_size),
                    "Pages": d.num_pages,
                    "Chunks": d.chunk_count,
                    "Extraction Status": d.extraction_status,
                    "Processing Status": d.processing_status,
                    "OCR": "Yes" if d.ocr_used else "No",
                }
                for d in all_docs_cached
            ]
        )
        st.dataframe(df_all, width="stretch", hide_index=True)


# ---------------- 4. Chat Interface (Streaming) ----------------
elif page == "Intelligent Chat":
    st.header("💬 Intelligent Document Chat")

    doc_filter = render_doc_selector("chat")
    col_q1, col_q2 = st.columns([3, 1])
    with col_q1:
        preset = st.selectbox(
            "Quick Study Actions (optional)",
            options=["Custom Question"] + QUICK_STUDY_PROMPTS,
        )
    with col_q2:
        if st.button("Clear Chat History"):
            chat_service.clear_history()
            invalidate_data_cache()
            st.rerun()

    # Render conversation history
    history = get_cached_chat_history(limit=30)
    for msg in history:
        with st.chat_message(msg.role):
            st.markdown(msg.message)
            if msg.role == "assistant" and msg.citations:
                with st.expander(f"📎 View {len(msg.citations)} Verified Source Citations"):
                    for idx, cit in enumerate(msg.citations, start=1):
                        st.markdown(
                            f"<div class='citation-box'><strong>[{idx}] {cit.get('doc_name')}</strong> "
                            f"(Page {cit.get('page_number')} | {cit.get('heading')} | "
                            f"Score: <code>{cit.get('score', 0.0):.3f}</code>)<br>{cit.get('excerpt')}</div>",
                            unsafe_allow_html=True,
                        )

    prompt_text = st.chat_input("Ask a question about your uploaded study materials...")
    if preset != "Custom Question" and st.button(f"Run Quick Prompt: '{preset}'"):
        prompt_text = preset

    if prompt_text:
        with st.chat_message("user"):
            st.markdown(prompt_text)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages..."):
                meta, token_stream = chat_service.prepare_stream_ask(
                    query=prompt_text,
                    doc_ids_filter=doc_filter,
                    language=st.session_state["language"],
                    top_k=int(st.session_state["top_k"]),
                    model=st.session_state["selected_model"],
                )
            st.write_stream(token_stream)
            total_ms = (time.perf_counter() - meta["t0"]) * 1000.0
            st.caption(
                f"Grounded: `{meta['is_grounded']}` | Max Retrieval Score: `{meta['max_score']:.3f}` | "
                f"Language: `{meta['language']}` | Retrieval: `{meta['retrieval_ms']:.0f} ms` | Total: `{total_ms:.0f} ms`"
            )
            citations = meta["citations"]
            if citations:
                with st.expander(f"📎 Source Citations ({len(citations)})", expanded=True):
                    for idx, c in enumerate(citations, start=1):
                        st.markdown(
                            f"<div class='citation-box'><strong>[{idx}] {c.doc_name}</strong> "
                            f"(Page {c.page_number} | {c.heading} | Score: <code>{c.score:.3f}</code>)<br>"
                            f"{c.excerpt}</div>",
                            unsafe_allow_html=True,
                        )
        invalidate_data_cache()


# ---------------- 5. Notes Generator (Streaming + Cached Export) ----------------
elif page == "Notes Generator":
    st.header("📝 Study Notes Generator")
    doc_filter = render_doc_selector("notes")

    col1, col2 = st.columns(2)
    with col1:
        note_type = st.selectbox("Notes Style", options=list(NOTE_TYPES.keys()))
        st.caption(NOTE_TYPES[note_type])
    with col2:
        topic = st.text_input("Chapter / Topic Focus (optional)", placeholder="e.g., Attention Mechanism or Normalization")

    just_streamed = False
    if st.button("Generate Study Notes", type="primary"):
        with st.spinner("Retrieving key passages..."):
            citations, stream = notes_gen.prepare_notes_stream(
                note_type=note_type,
                topic=topic,
                doc_ids_filter=doc_filter,
                language=st.session_state["language"],
                model=st.session_state["selected_model"],
            )
        st.markdown("---")
        notes_md = st.write_stream(stream)
        if not isinstance(notes_md, str):
            notes_md = "".join(notes_md)
        st.session_state["generated_notes"] = (notes_md, citations)
        invalidate_data_cache()
        just_streamed = True

    notes_md, citations = st.session_state["generated_notes"]
    if notes_md:
        if not just_streamed:
            st.markdown("---")
            st.markdown(notes_md)
        if citations:
            with st.expander("📎 Source References"):
                for idx, c in enumerate(citations, start=1):
                    st.write(f"**[{idx}] {c.doc_name} (Page {c.page_number})**: {c.excerpt}")

        st.subheader("⬇️ Export Notes")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        title = f"{note_type} - {topic or 'Study Notes'}"
        cit_key = "|".join(c.chunk_id for c in citations)
        docx_bytes, pdf_bytes = build_cached_exports(title, notes_md, cit_key, citations)

        exp1, exp2 = st.columns(2)
        with exp1:
            st.download_button(
                "Download as DOCX",
                data=docx_bytes,
                file_name=f"study_notes_{stamp}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        with exp2:
            st.download_button(
                "Download as PDF",
                data=pdf_bytes,
                file_name=f"study_notes_{stamp}.pdf",
                mime="application/pdf",
            )


# ---------------- 6. MCQ Generator ----------------
elif page == "MCQ Generator":
    st.header("❓ Multiple-Choice Question (MCQ) Generator")
    doc_filter = render_doc_selector("mcq")

    c1, c2, c3 = st.columns(3)
    with c1:
        num_q = st.slider("Number of Questions", min_value=3, max_value=15, value=5)
    with c2:
        difficulty = st.selectbox("Difficulty Level", options=["Easy", "Medium", "Hard"], index=1)
    with c3:
        topic = st.text_input("Topic Focus (optional)", placeholder="Leave blank for broad coverage")

    if st.button("Generate MCQs", type="primary"):
        t_start = time.perf_counter()
        with st.spinner(f"Generating {num_q} {difficulty} MCQs from your materials..."):
            mcqs = mcq_gen.generate_mcqs(
                num_questions=num_q,
                difficulty=difficulty,
                topic=topic,
                doc_ids_filter=doc_filter,
                language=st.session_state["language"],
                model=st.session_state["selected_model"],
            )
            st.session_state["generated_mcqs"] = mcqs
            if mcqs:
                st.session_state["quiz_questions"] = mcqs
                st.session_state["quiz_topic"] = topic.strip() or "Study Quiz"
                st.session_state["quiz_report"] = None
            invalidate_data_cache()
        st.caption(f"Completed in {time.perf_counter() - t_start:.2f}s")

    mcqs: List[MCQItem] = st.session_state["generated_mcqs"]
    if mcqs:
        shown_diff = mcqs[0].difficulty if mcqs else difficulty
        st.success(f"Generated {len(mcqs)} {shown_diff} MCQs! Review below or take them in **Quiz Interface**.")
        for idx, m in enumerate(mcqs, start=1):
            with st.container(border=True):
                st.markdown(f"**Q{idx}. {m.question}**")
                for opt_idx, opt in enumerate(m.options):
                    letter = chr(65 + opt_idx)
                    st.write(f"  {letter}. {opt}")
                with st.expander("Show Answer & Explanation"):
                    st.markdown(f"**Correct Answer:** {m.correct_answer}")
                    st.markdown(f"**Explanation:** {m.explanation}")
                    st.caption(f"Source: {m.source_reference}")


# ---------------- 7. Interactive Quiz Interface ----------------
elif page == "Quiz Interface":
    st.header("🎯 Interactive Quiz & Performance Report")

    quiz_qs: List[MCQItem] = st.session_state.get("quiz_questions", [])
    if not quiz_qs:
        st.info("No active quiz loaded yet. Generate a quick quiz below or from **MCQ Generator**.")
        c1, c2, c3 = st.columns(3)
        q_count = c1.slider("Questions", 3, 10, 5, key="quick_quiz_n")
        q_diff = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key="quick_quiz_diff")
        q_topic = c3.text_input("Topic (optional)", key="quick_quiz_topic")
        if st.button("Create Interactive Quiz", type="primary"):
            with st.spinner("Preparing quiz questions..."):
                quiz_qs = mcq_gen.generate_mcqs(
                    num_questions=q_count,
                    difficulty=q_diff,
                    topic=q_topic,
                    language=st.session_state["language"],
                    model=st.session_state["selected_model"],
                )
                st.session_state["quiz_questions"] = quiz_qs
                st.session_state["quiz_topic"] = q_topic.strip() or "Study Quiz"
                st.session_state["quiz_report"] = None
                invalidate_data_cache()
                st.rerun()
    else:
        with st.form("interactive_quiz_form"):
            user_answers = {}
            for idx, q in enumerate(quiz_qs):
                st.markdown(f"#### Q{idx + 1}. {q.question}")
                user_answers[idx] = st.radio(
                    f"Select option for Q{idx + 1}",
                    options=q.options,
                    index=None,
                    key=f"quiz_ans_{idx}",
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit Quiz & Calculate Score", type="primary")

        if submitted:
            report = quiz_engine.evaluate_quiz(
                questions=quiz_qs,
                user_answers={k: (v or "") for k, v in user_answers.items()},
                topic=st.session_state.get("quiz_topic") or "Study Quiz",
                difficulty=quiz_qs[0].difficulty if quiz_qs else "Medium",
            )
            st.session_state["quiz_report"] = report
            invalidate_data_cache()

        report = st.session_state.get("quiz_report")
        if report:
            st.divider()
            st.subheader("📊 Quiz Performance Report")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Score", f"{report['score_percent']}%")
            m2.metric("Correct", f"{report['correct_answers']} / {report['total_questions']}")
            m3.metric("Incorrect", report["incorrect_answers"])
            m4.metric("Assessment", report["grade"])

            fig_m, ax = plt.subplots(figsize=(5, 2.2))
            ax.barh(
                ["Correct", "Incorrect"],
                [report["correct_answers"], report["incorrect_answers"]],
                color=["#16a34a", "#dc2626"],
            )
            ax.set_xlabel("Questions")
            ax.set_title("Answer Breakdown")
            st.pyplot(fig_m)
            plt.close(fig_m)

            for item in report["details"]:
                icon = "✅" if item["is_correct"] else "❌"
                with st.expander(f"{icon} Q{item['index']}: {item['question']}"):
                    st.write(f"**Your Answer:** {item['selected_answer']}")
                    st.write(f"**Correct Answer:** {item['correct_answer']}")
                    st.write(f"**Explanation:** {item['explanation']}")
                    st.caption(f"Source: {item['source_reference']}")

        if st.button("Start New Quiz"):
            st.session_state["quiz_questions"] = []
            st.session_state["quiz_report"] = None
            st.rerun()


# ---------------- 8. Viva Preparation ----------------
elif page == "Viva Preparation":
    st.header("🎓 Viva-Voce & Oral Exam Preparation")
    doc_filter = render_doc_selector("viva")

    c1, c2, c3 = st.columns(3)
    with c1:
        viva_level = st.selectbox("Question Category", options=VIVA_CATEGORIES)
    with c2:
        viva_count = st.slider("Number of Questions", 3, 12, 5)
    with c3:
        viva_topic = st.text_input("Topic Focus (optional)", placeholder="e.g., RAG Architecture")

    if st.button("Generate Viva Questions", type="primary"):
        t_start = time.perf_counter()
        with st.spinner("Preparing viva questions and model answers..."):
            st.session_state["generated_viva"] = viva_gen.generate_viva(
                level=viva_level,
                num_questions=viva_count,
                topic=viva_topic,
                doc_ids_filter=doc_filter,
                language=st.session_state["language"],
                model=st.session_state["selected_model"],
            )
            invalidate_data_cache()
        st.caption(f"Completed in {time.perf_counter() - t_start:.2f}s")

    viva_items = st.session_state.get("generated_viva", [])
    if viva_items:
        for idx, v in enumerate(viva_items, start=1):
            with st.container(border=True):
                st.markdown(f"**[{v.level}] Q{idx}. {v.question}**")
                with st.expander("Reveal Model Answer & Explanation"):
                    st.markdown(f"**Model Answer:** {v.answer}")
                    st.markdown(f"**Detailed Explanation:** {v.explanation}")
                    st.caption(f"Source Reference: {v.source_reference}")


# ---------------- 9. Document Library ----------------
elif page == "Document Library":
    st.header("📚 Document Library")
    if not all_docs_cached:
        st.info("Your library is empty. Upload documents in **Document Upload & Status**.")
    else:
        for d in all_docs_cached:
            with st.container(border=True):
                cols = st.columns([4, 2, 2, 1])
                cols[0].markdown(f"**{d.file_name}** (`{d.file_type}`)  \nID: `{d.doc_id}` | Added: {d.created_at}")
                cols[1].write(f"Size: {format_file_size(d.file_size)}  \nPages: {d.num_pages} | Chunks: {d.chunk_count}")
                cols[2].write(f"Status: **{d.processing_status}**  \nOCR Used: {'Yes' if d.ocr_used else 'No'}")
                if cols[3].button("Delete", key=f"del_{d.doc_id}", type="secondary"):
                    pipeline.delete_document(d.doc_id)
                    invalidate_data_cache()
                    st.success(f"Deleted '{d.file_name}' from vector store and database.")
                    st.rerun()


# ---------------- 10. Settings ----------------
elif page == "Settings":
    st.header("⚙️ Application & RAG Settings")

    with st.form("settings_form"):
        display_name = st.text_input("Learner Name", value=user_profile.get("display_name", "Student Learner"))
        default_lang = st.selectbox(
            "Default Explanation Language",
            options=["English", "Hindi"],
            index=0 if user_profile.get("preferred_language", "English") == "English" else 1,
        )

        provider_options = ["auto", "groq", "ollama"]
        chosen_provider = st.selectbox(
            "LLM Provider",
            options=provider_options,
            index=provider_options.index(st.session_state["llm_provider"])
            if st.session_state["llm_provider"] in provider_options
            else 0,
            format_func=lambda p: {
                "auto": "Auto (Groq Cloud if API key is set, else local Ollama)",
                "groq": "Groq Cloud API",
                "ollama": "Ollama (Local)",
            }[p],
        )
        groq_key_input = st.text_input(
            "Groq API Key (optional session override)",
            value=st.session_state["groq_api_key"],
            type="password",
            placeholder="gsk_... (leave blank to use GROQ_API_KEY secret/env)",
        )

        if chosen_provider == "groq" or (
            chosen_provider == "auto" and (groq_key_input.strip() or pipeline.llm.groq.is_available())
        ):
            model_choices = (
                installed_models
                if active_provider == "groq" and installed_models
                else list(settings.groq_recommended_models)
            )
            model_label = "Groq Cloud LLM Model"
            model_caption = (
                "Cloud tip: `llama-3.1-8b-instant` offers lowest latency; "
                "`llama-3.3-70b-versatile` gives deeper reasoning."
            )
        else:
            model_choices = (
                installed_models
                if active_provider == "ollama" and installed_models
                else list(settings.recommended_models)
            )
            model_label = "Ollama LLM Model"
            model_caption = (
                "Hardware tip: For 4 GB VRAM GPUs (e.g., NVIDIA T600), compact 1.5B–3B quantized models "
                "like `llmgpu:latest`, `qwen2.5:3b`, `qwen2.5:1.5b`, or `llama3.2:3b` give optimal speed."
            )

        current_model = st.session_state["selected_model"]
        if current_model not in model_choices:
            current_model = model_choices[0]
        chosen_model = st.selectbox(model_label, options=model_choices, index=model_choices.index(current_model))
        st.caption(model_caption)

        col_s1, col_s2 = st.columns(2)
        top_k = col_s1.slider("Top-K Retrieved Chunks", 2, 10, int(st.session_state["top_k"]))
        sim_thresh = col_s2.slider("Relevance Score Threshold", 0.05, 0.60, float(st.session_state["sim_threshold"]), 0.02)

        col_c1, col_c2 = st.columns(2)
        chunk_size = col_c1.slider("Chunk Size (characters for new uploads)", 300, 1500, int(st.session_state["chunk_size"]), 50)
        chunk_overlap = col_c2.slider("Chunk Overlap (characters)", 0, 300, int(st.session_state["chunk_overlap"]), 20)

        col_s3, col_s4 = st.columns(2)
        num_ctx = col_s3.select_slider("Ollama Context Window (num_ctx)", options=[1024, 2048, 4096], value=int(st.session_state["num_ctx"]))
        max_ctx_chars = col_s4.select_slider("Prompt Context Limit (chars)", options=[3500, 5500, 8000, 12000], value=int(st.session_state["max_context_chars"]))

        use_hybrid = st.checkbox("Enable Hybrid Search (FAISS Semantic + BM25 Lexical)", value=bool(st.session_state["use_hybrid"]))

        if st.form_submit_button("Save Settings", type="primary"):
            db.update_user_profile(display_name, default_lang)
            st.session_state["language"] = default_lang
            st.session_state["llm_provider"] = chosen_provider
            st.session_state["groq_api_key"] = groq_key_input.strip()
            pipeline.llm.set_provider(chosen_provider)
            pipeline.llm.set_groq_api_key(st.session_state["groq_api_key"])
            if pipeline.llm.active_provider() == "groq":
                pipeline.llm.groq.model = chosen_model
            else:
                pipeline.llm.ollama.model = chosen_model
            st.session_state["selected_model"] = chosen_model
            st.session_state["top_k"] = top_k
            st.session_state["sim_threshold"] = sim_thresh
            st.session_state["chunk_size"] = chunk_size
            st.session_state["chunk_overlap"] = min(chunk_overlap, chunk_size // 2)
            st.session_state["num_ctx"] = num_ctx
            st.session_state["max_context_chars"] = max_ctx_chars
            st.session_state["use_hybrid"] = use_hybrid
            get_llm_status.clear()
            invalidate_data_cache()
            st.success("Settings saved!")
            st.rerun()

    st.divider()
    st.subheader("🔒 Privacy & Storage Info")
    st.write(
        f"- **Embedding Model:** `{settings.embedding_model_name}` (runs 100% locally)\n"
        f"- **Vector Store:** FAISS (`{settings.vector_store_dir}`)\n"
        f"- **SQLite Metadata DB:** `{settings.db_path}`\n"
        f"- **OCR Engine:** {'Tesseract + RapidOCR fallback' if settings.tesseract_cmd else 'RapidOCR (local ONNX)'}"
    )
