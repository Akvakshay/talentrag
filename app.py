"""TalentRAG — Agentic AI Resume Screener & Matcher (Streamlit UI).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
from sentence_transformers import SentenceTransformer

from agent import AgentResponse, TalentRAGAgent
from parser import (
    BASE_DIR,
    DEFAULT_MODEL,
    JobDescription,
    get_api_key,
    get_groq_client,
    load_resumes_from_folder,
    parse_job_description,
    parse_resume,
    read_resume_bytes,
    read_text_upload,
    resolve_folder_path,
    score_candidate,
)
from rag_store import DEFAULT_EMBEDDING_MODEL, DEFAULT_STORAGE_DIR, ResumeRAGStore

SAMPLE_JD = """Software Development Engineer (2025/2026 Graduates)

Key Responsibilities:
- Design, build, and maintain scalable distributed services and APIs.
- Build fault-tolerant storage, indexing, and query systems.
- Collaborate across teams to solve ambiguous engineering problems in an agile environment.

Basic Qualifications:
- Bachelor's degree or above in Computer Science, Computer Engineering, or a related field.
- Strong fundamentals in data structures, algorithms, OOP, and complexity analysis.
- Proficiency in Python, Java, or C/C++.

Preferred Qualifications:
- Previous technical internship experience.
- Experience with distributed systems, relational databases, and cloud platforms.
- Strong communication skills for articulating technical designs and trade-offs.
"""


# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TalentRAG — AI Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-subtitle {
        color: #6b7280;
        font-size: 1.02rem;
        margin-top: -0.6rem;
        margin-bottom: 1.2rem;
    }
    .skill-chip {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        margin: 0.12rem 0.18rem 0.12rem 0;
        border-radius: 999px;
        background-color: rgba(59, 130, 246, 0.14);
        color: #60a5fa;
        font-size: 0.80rem;
        border: 1px solid rgba(59, 130, 246, 0.28);
    }
    .gap-chip {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        margin: 0.12rem 0.18rem 0.12rem 0;
        border-radius: 999px;
        background-color: rgba(239, 68, 68, 0.12);
        color: #f87171;
        font-size: 0.80rem;
        border: 1px solid rgba(239, 68, 68, 0.28);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Resources & Session State
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (all-MiniLM-L6-v2)...")
def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def init_session_state() -> None:
    st.session_state.setdefault("storage_mode", "disk")
    st.session_state.setdefault("rag_store", None)
    st.session_state.setdefault("jd_text", "")
    st.session_state.setdefault("parsed_jd", None)
    st.session_state.setdefault("api_key_override", "")
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("last_ingest_report", None)
    st.session_state.setdefault("quick_tool_output", None)
    st.session_state.setdefault("quick_tool_title", None)


def get_rag_store(storage_mode: str) -> ResumeRAGStore:
    existing: ResumeRAGStore | None = st.session_state.get("rag_store")
    if existing is not None and existing.storage_mode == storage_mode:
        return existing

    if existing is not None:
        existing.close()

    embedder = load_embedder(DEFAULT_EMBEDDING_MODEL)
    store = ResumeRAGStore(
        storage_mode=storage_mode,
        storage_path=DEFAULT_STORAGE_DIR,
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        embedder=embedder,
    )
    st.session_state["rag_store"] = store
    st.session_state["storage_mode"] = storage_mode
    return store


def render_chips(items: list[str], css_class: str = "skill-chip") -> str:
    if not items:
        return "<span style='color:#6b7280;font-size:0.85rem;'>None listed</span>"
    return "".join(f"<span class='{css_class}'>{item}</span>" for item in items)


def active_api_key() -> str | None:
    return get_api_key(st.session_state.get("api_key_override") or None)


def build_agent(store: ResumeRAGStore) -> TalentRAGAgent:
    jd_dict = st.session_state.get("parsed_jd")
    jd_obj = JobDescription.model_validate(jd_dict) if jd_dict else None
    return TalentRAGAgent(
        store=store,
        job_description=jd_obj,
        job_description_raw=st.session_state.get("jd_text", ""),
        api_key=active_api_key(),
        model=DEFAULT_MODEL,
    )


def render_agent_steps(steps: list[Any]) -> None:
    if not steps:
        return
    with st.expander(f"Agent Reasoning Trace ({len(steps)} step(s))", expanded=False):
        for step in steps:
            st.markdown(f"**Step {step.step_number} — Thought:** {step.thought}")
            if step.action:
                st.markdown(f"**Action:** `{step.action}`")
                st.json(step.action_input)
            if step.observation:
                st.markdown("**Observation:**")
                st.code(step.observation, language="markdown")
            st.divider()


def get_default_sample_folder() -> str:
    candidate = (BASE_DIR.parent / "week1" / "day5" / "resumes").resolve()
    if candidate.exists() and candidate.is_dir():
        return str(candidate)
    return ""


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------
init_session_state()

with st.sidebar:
    st.title("TalentRAG")
    st.caption("Filtered RAG + ReAct Recruiting Agent")
    st.divider()

    # API Key Status
    env_key_present = bool(get_api_key(None))
    if env_key_present:
        st.success("GROQ_API_KEY detected in environment / `.env`.")
    else:
        st.warning("GROQ_API_KEY not found in `.env`.")

    override = st.text_input(
        "GROQ_API_KEY Override (optional, session only)",
        value=st.session_state.get("api_key_override", ""),
        type="password",
        placeholder="gsk_...",
        help="Used only in memory for this session. Never saved to disk.",
    )
    st.session_state["api_key_override"] = override.strip()

    st.divider()

    # Storage Mode Selector
    mode_label = st.radio(
        "Qdrant Vector Storage",
        options=["On-Disk (Persistent)", "In-Memory (Session Only)"],
        index=0 if st.session_state["storage_mode"] == "disk" else 1,
        help="On-disk stores embeddings locally inside talentrag/qdrant_data/.",
    )
    selected_mode = "disk" if mode_label.startswith("On-Disk") else "memory"

    try:
        rag_store = get_rag_store(selected_mode)
    except Exception as exc:
        st.error(f"Failed to initialize Qdrant / embedding model: {exc}")
        st.stop()

    st.divider()
    st.subheader("System Status")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Candidates", rag_store.count_candidates())
    col_s2.metric("Chunks", rag_store.count_chunks())
    st.caption(f"LLM: `{DEFAULT_MODEL}`")
    st.caption(f"Embeddings: `{DEFAULT_EMBEDDING_MODEL}`")
    st.caption(
        "Job Description: "
        + ("Parsed ✓" if st.session_state.get("parsed_jd") else "Not parsed yet")
    )

    st.divider()
    if st.button("Clear Vector Index", use_container_width=True):
        rag_store.clear()
        st.session_state["last_ingest_report"] = None
        st.session_state["quick_tool_output"] = None
        st.success("Cleared all indexed resumes and vectors.")
        st.rerun()


# ---------------------------------------------------------------------------
# Header & Main Tabs
# ---------------------------------------------------------------------------
st.title("TalentRAG — Agentic AI Resume Screener & Matcher")
st.markdown(
    "<p class='hero-subtitle'>"
    "Parse resumes with Pydantic, index into local Qdrant with metadata filters, "
    "rank candidates against a Job Description, and run a ReAct recruiting agent."
    "</p>",
    unsafe_allow_html=True,
)

tab_index, tab_query = st.tabs(["Upload & Index", "Query, Rank & Interview Prep"])


# ===========================================================================
# TAB 1: Upload & Index
# ===========================================================================
with tab_index:
    st.subheader("1. Job Description")
    jd_col_left, jd_col_right = st.columns([3, 1])

    with jd_col_right:
        jd_upload = st.file_uploader(
            "Upload JD (TXT/MD/PDF/DOCX)",
            type=["txt", "md", "pdf", "docx"],
            key="jd_file_uploader",
        )
        if jd_upload is not None:
            try:
                extracted_jd = read_text_upload(jd_upload.name, jd_upload.getvalue())
                if extracted_jd:
                    st.session_state["jd_text"] = extracted_jd
                    st.success(f"Loaded `{jd_upload.name}`.")
            except Exception as exc:
                st.error(f"Could not read JD file: {exc}")

        if st.button("Load Sample JD", use_container_width=True):
            st.session_state["jd_text"] = SAMPLE_JD
            st.rerun()

    with jd_col_left:
        jd_input = st.text_area(
            "Paste Job Description",
            value=st.session_state.get("jd_text", ""),
            height=210,
            placeholder="Paste the full role description, required skills, and qualifications here...",
        )
        st.session_state["jd_text"] = jd_input

    if st.button("Parse Job Description", type="primary"):
        if not active_api_key():
            st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or enter it in the sidebar.")
        elif not st.session_state["jd_text"].strip():
            st.warning("Please paste or upload a Job Description first.")
        else:
            with st.spinner("Extracting structured JobDescription schema via Groq..."):
                try:
                    client = get_groq_client(active_api_key())
                    parsed_jd = parse_job_description(st.session_state["jd_text"], client=client)
                    st.session_state["parsed_jd"] = parsed_jd.model_dump()
                    st.success(f"Parsed JD for role: **{parsed_jd.role}**")
                except Exception as exc:
                    st.error(f"Failed to parse Job Description: {exc}")

    if st.session_state.get("parsed_jd"):
        jd_obj = JobDescription.model_validate(st.session_state["parsed_jd"])
        with st.expander(f"Parsed Job Description: {jd_obj.role}", expanded=True):
            meta_c1, meta_c2 = st.columns(2)
            meta_c1.markdown(f"**Role:** {jd_obj.role}")
            min_exp = (
                f"{jd_obj.minimum_experience} years"
                if jd_obj.minimum_experience is not None
                else "Not specified"
            )
            meta_c2.markdown(f"**Minimum Experience:** {min_exp}")
            st.markdown("**Required Skills:**")
            st.markdown(render_chips(jd_obj.required_skills), unsafe_allow_html=True)
            if jd_obj.preferred_skills:
                st.markdown("**Preferred Skills:**")
                st.markdown(render_chips(jd_obj.preferred_skills), unsafe_allow_html=True)
            if jd_obj.education_requirements:
                st.markdown("**Education:** " + "; ".join(jd_obj.education_requirements))

    st.divider()
    st.subheader("2. Upload & Index Resumes")

    ingest_col1, ingest_col2 = st.columns(2)
    with ingest_col1:
        uploaded_files = st.file_uploader(
            "Upload Resume Files (PDF / DOCX)",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            key="resume_uploader",
        )
    with ingest_col2:
        folder_path_input = st.text_input(
            "Or Load Resumes from a Local Folder Path",
            value=get_default_sample_folder(),
            placeholder="e.g. ./resumes or C:/path/to/resumes",
            help="Supports absolute paths or paths relative to the working directory.",
        )

    def _process_and_index(items: list[tuple[str, str]]) -> dict[str, Any]:
        indexed: list[str] = []
        failed: list[dict[str, str]] = []
        client = get_groq_client(active_api_key())
        progress = st.progress(0.0, text="Starting resume parsing & indexing...")

        for idx, (filename, raw_text) in enumerate(items, start=1):
            progress.progress(
                (idx - 1) / len(items),
                text=f"Parsing & indexing ({idx}/{len(items)}): {filename}...",
            )
            try:
                parsed = parse_resume(raw_text, client=client)
                num_chunks = rag_store.index_resume(
                    filename=filename,
                    raw_text=raw_text,
                    parsed_resume=parsed,
                )
                indexed.append(f"{filename} ({num_chunks} chunk(s))")
            except Exception as exc:
                failed.append({"filename": filename, "reason": str(exc)})

        progress.progress(1.0, text="Done!")
        return {"indexed": indexed, "failed": failed}

    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        if st.button("Parse & Index Uploaded Files", use_container_width=True):
            if not active_api_key():
                st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or enter it in the sidebar.")
            elif not uploaded_files:
                st.warning("Upload at least one PDF or DOCX resume first.")
            else:
                readable: list[tuple[str, str]] = []
                read_errors: list[dict[str, str]] = []
                for uf in uploaded_files:
                    try:
                        text = read_resume_bytes(uf.name, uf.getvalue())
                        readable.append((uf.name, text))
                    except Exception as exc:
                        read_errors.append({"filename": uf.name, "reason": str(exc)})

                report = (
                    _process_and_index(readable)
                    if readable
                    else {"indexed": [], "failed": []}
                )
                report["failed"].extend(read_errors)
                st.session_state["last_ingest_report"] = report
                st.rerun()

    with btn_c2:
        if st.button("Parse & Index Folder", use_container_width=True):
            if not active_api_key():
                st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or enter it in the sidebar.")
            elif not folder_path_input.strip():
                st.warning("Enter a local folder path containing PDF or DOCX resumes.")
            else:
                try:
                    resolved = resolve_folder_path(folder_path_input.strip())
                    raw_docs, load_errors = load_resumes_from_folder(resolved)
                except (FileNotFoundError, NotADirectoryError) as exc:
                    st.error(str(exc))
                    raw_docs, load_errors = None, []

                if raw_docs is not None:
                    if not raw_docs and not load_errors:
                        st.warning(
                            f"No PDF or DOCX files found in `{resolved}`. "
                            "Add resume files to that folder or upload them directly."
                        )
                    else:
                        readable = [(doc.filename, doc.text) for doc in raw_docs]
                        report = (
                            _process_and_index(readable)
                            if readable
                            else {"indexed": [], "failed": []}
                        )
                        for err in load_errors:
                            report["failed"].append(
                                {"filename": err.filename, "reason": err.reason}
                            )
                        st.session_state["last_ingest_report"] = report
                        st.rerun()

    last_report = st.session_state.get("last_ingest_report")
    if last_report:
        if last_report.get("indexed"):
            st.success("Indexed: " + ", ".join(last_report["indexed"]))
        if last_report.get("failed"):
            with st.expander(
                f"Skipped / Unreadable Files ({len(last_report['failed'])})",
                expanded=True,
            ):
                for err in last_report["failed"]:
                    st.warning(f"**{err['filename']}**: {err['reason']}")

    st.divider()
    st.subheader("3. Indexed Candidate Library")
    candidates = rag_store.list_candidates()
    if not candidates:
        st.info("No candidates indexed yet. Upload resumes or index a folder above to get started.")
    else:
        for rec in candidates:
            resume = rec.get("resume", {})
            exp_years = rec.get("experience_years", 0.0)
            label = (
                f"**{rec.get('candidate_name')}** — `{rec.get('filename')}` "
                f"| {exp_years:.1f} yrs exp | {rec.get('chunk_count', 0)} chunk(s)"
            )
            with st.expander(label, expanded=False):
                info_c1, info_c2 = st.columns([4, 1])
                with info_c1:
                    contact_parts = [
                        p
                        for p in [resume.get("email"), resume.get("phone")]
                        if p
                    ]
                    if contact_parts:
                        st.caption(" • ".join(contact_parts))
                    st.markdown("**Skills:**")
                    st.markdown(render_chips(rec.get("skills", [])), unsafe_allow_html=True)
                    if rec.get("education"):
                        st.markdown("**Education:** " + "; ".join(rec["education"]))
                    if resume.get("experiences"):
                        st.markdown("**Experience & Internships:**")
                        for exp in resume["experiences"][:5]:
                            role = exp.get("role") or "Role"
                            company = exp.get("company") or "Company"
                            duration = f" ({exp['duration']})" if exp.get("duration") else ""
                            st.markdown(f"- **{role}** at {company}{duration}")
                    if resume.get("projects"):
                        st.markdown("**Projects:** " + "; ".join(resume["projects"][:4]))
                    if resume.get("certifications"):
                        st.markdown(
                            "**Certifications:** " + "; ".join(resume["certifications"][:4])
                        )
                with info_c2:
                    if st.button(
                        "Remove",
                        key=f"remove_{rec['filename']}",
                        use_container_width=True,
                    ):
                        rag_store.delete_candidate(rec["filename"])
                        st.rerun()


# ===========================================================================
# TAB 2: Query, Rank & Interview Prep
# ===========================================================================
with tab_query:
    candidates = rag_store.list_candidates()
    candidate_names = [r.get("candidate_name", r.get("filename")) for r in candidates]

    if not candidates:
        st.info(
            "Your vector store is empty. Head to **Tab 1 — Upload & Index** to add "
            "a Job Description and at least one PDF/DOCX resume."
        )
    else:
        # -------------------------------------------------------------------
        # Section A: Score & Rank Candidates
        # -------------------------------------------------------------------
        st.subheader("1. Candidate Ranking Against Job Description")
        rank_col1, rank_col2 = st.columns([3, 1])
        with rank_col1:
            if st.session_state.get("parsed_jd"):
                jd_obj = JobDescription.model_validate(st.session_state["parsed_jd"])
                st.caption(f"Target Role: **{jd_obj.role}** ({len(candidates)} candidate(s) ready)")
            else:
                st.warning(
                    "Parse a Job Description in **Tab 1** before scoring candidates."
                )
        with rank_col2:
            if st.button(
                "Score & Rank All",
                type="primary",
                use_container_width=True,
                disabled=not bool(st.session_state.get("parsed_jd")),
            ):
                if not active_api_key():
                    st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or sidebar.")
                else:
                    from parser import Resume

                    jd_obj = JobDescription.model_validate(st.session_state["parsed_jd"])
                    client = get_groq_client(active_api_key())
                    progress = st.progress(0.0, text="Scoring candidates...")
                    errors = []
                    for idx, rec in enumerate(candidates, start=1):
                        progress.progress(
                            (idx - 1) / len(candidates),
                            text=f"Evaluating {rec['candidate_name']} ({idx}/{len(candidates)})...",
                        )
                        try:
                            res_obj = Resume.model_validate(rec["resume"])
                            result = score_candidate(jd_obj, res_obj, client=client)
                            rag_store.save_match_result(rec["filename"], result)
                        except Exception as exc:
                            errors.append(f"{rec['candidate_name']}: {exc}")
                    progress.progress(1.0, text="Ranking complete!")
                    if errors:
                        for err in errors:
                            st.error(err)
                    st.rerun()

        scored_records = [r for r in candidates if r.get("match_result")]
        if scored_records:
            scored_records.sort(
                key=lambda r: float(r["match_result"].get("score", 0.0)),
                reverse=True,
            )
            table_rows = []
            for rec in scored_records:
                mr = rec["match_result"]
                det = mr.get("details", {})
                table_rows.append(
                    {
                        "Candidate": rec.get("candidate_name"),
                        "Match Score (%)": float(mr.get("score", 0.0)),
                        "Exp (yrs)": rec.get("experience_years", 0.0),
                        "Exp Met": (
                            "Yes"
                            if det.get("experience_requirement_met") is True
                            else "No"
                            if det.get("experience_requirement_met") is False
                            else "N/A"
                        ),
                        "Matched Skills": len(det.get("matching_skills", [])),
                        "Missing Skills": len(det.get("missing_important_skills", [])),
                        "Verdict": det.get("verdict", ""),
                    }
                )
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

            with st.expander("Detailed Match Breakdown", expanded=False):
                for rec in scored_records:
                    mr = rec["match_result"]
                    det = mr.get("details", {})
                    st.markdown(f"#### {rec['candidate_name']} — {mr.get('score', 0):.1f}%")
                    st.markdown(
                        "**Matching Skills:** "
                        + render_chips(det.get("matching_skills", [])),
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        "**Missing Important Skills:** "
                        + render_chips(det.get("missing_important_skills", []), css_class="gap-chip"),
                        unsafe_allow_html=True,
                    )
                    if det.get("verdict"):
                        st.markdown(f"**Verdict:** {det['verdict']}")
                    st.divider()

        st.divider()

        # -------------------------------------------------------------------
        # Section B: Quick Action Tools (Search, Compare, Interview Prep)
        # -------------------------------------------------------------------
        st.subheader("2. Quick Tools (Direct Agent Tool Execution)")
        tool_tab_search, tool_tab_compare, tool_tab_prep = st.tabs(
            ["Filtered Semantic Search", "Compare Two Candidates", "Interview Prep (5 Questions)"]
        )

        agent_instance = build_agent(rag_store)

        with tool_tab_search:
            sc1, sc2 = st.columns([3, 1])
            with sc1:
                search_query = st.text_input(
                    "Semantic Search Query",
                    placeholder="e.g. distributed systems Python SQL internships",
                    key="quick_search_query",
                )
            with sc2:
                min_years = st.number_input(
                    "Min Experience (yrs)",
                    min_value=0.0,
                    max_value=30.0,
                    value=0.0,
                    step=0.5,
                    key="quick_min_years",
                )
            if st.button("Search Qdrant", key="btn_quick_search"):
                if not search_query.strip():
                    st.warning("Enter a search query first.")
                else:
                    output = agent_instance.search_resumes(search_query, min_years=min_years)
                    st.session_state["quick_tool_title"] = (
                        f"Search Results for '{search_query}' (min_years >= {min_years})"
                    )
                    st.session_state["quick_tool_output"] = output

        with tool_tab_compare:
            if len(candidate_names) < 2:
                st.info("Index at least 2 candidates to run a side-by-side comparison.")
            else:
                cc1, cc2 = st.columns(2)
                with cc1:
                    cand_a = st.selectbox("Candidate A", candidate_names, index=0, key="cmp_a")
                with cc2:
                    cand_b = st.selectbox("Candidate B", candidate_names, index=1, key="cmp_b")
                if st.button("Compare Candidates", key="btn_quick_compare"):
                    if not active_api_key():
                        st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or sidebar.")
                    elif cand_a == cand_b:
                        st.warning("Select two different candidates to compare.")
                    else:
                        with st.spinner(f"Comparing {cand_a} vs {cand_b}..."):
                            output = agent_instance.compare_candidates(cand_a, cand_b)
                            st.session_state["quick_tool_title"] = (
                                f"Side-by-Side Comparison: {cand_a} vs {cand_b}"
                            )
                            st.session_state["quick_tool_output"] = output

        with tool_tab_prep:
            selected_cand = st.selectbox(
                "Select Candidate",
                candidate_names,
                key="prep_candidate",
            )
            if st.button("Generate 5 Interview Questions", key="btn_quick_prep"):
                if not active_api_key():
                    st.error("Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or sidebar.")
                else:
                    with st.spinner(f"Generating targeted questions for {selected_cand}..."):
                        output = agent_instance.generate_interview_questions(selected_cand)
                        st.session_state["quick_tool_title"] = (
                            f"5 Technical Interview Questions — {selected_cand}"
                        )
                        st.session_state["quick_tool_output"] = output

        if st.session_state.get("quick_tool_output"):
            with st.container(border=True):
                st.markdown(f"#### {st.session_state.get('quick_tool_title', 'Tool Output')}")
                st.markdown(st.session_state["quick_tool_output"])

        st.divider()

        # -------------------------------------------------------------------
        # Section C: ReAct Agent Chat
        # -------------------------------------------------------------------
        st.subheader("3. ReAct Recruiting Agent Chat")
        st.caption(
            "Ask open-ended questions. The agent decides when to call "
            "`search_resumes`, `compare_candidates`, or `generate_interview_questions`."
        )

        # Starter prompt chips
        ex_c1, ex_c2, ex_c3 = st.columns(3)
        queued_prompt: str | None = None
        if ex_c1.button("Who knows Python & SQL?", use_container_width=True):
            queued_prompt = "Find candidates with strong Python, SQL, or backend experience."
        if len(candidate_names) >= 2 and ex_c2.button(
            f"Compare top 2", use_container_width=True
        ):
            queued_prompt = f"Compare {candidate_names[0]} and {candidate_names[1]} against the job description."
        if ex_c3.button("Interview prep", use_container_width=True):
            queued_prompt = (
                f"Generate 5 targeted technical interview questions for {candidate_names[0]}."
            )

        # Render existing chat history
        for msg in st.session_state["chat_messages"]:
            role = msg["role"] if msg["role"] in {"user", "assistant"} else "assistant"
            with st.chat_message(role):
                st.markdown(msg["content"])
                if role == "assistant" and msg.get("steps"):
                    render_agent_steps(msg["steps"])

        user_prompt = st.chat_input(
            "Ask about candidates, experience filters, comparisons, or interview questions..."
        )
        prompt_to_run = queued_prompt or user_prompt

        if prompt_to_run:
            st.session_state["chat_messages"].append(
                {"role": "user", "content": prompt_to_run}
            )
            with st.chat_message("user"):
                st.markdown(prompt_to_run)

            with st.chat_message("assistant"):
                if not active_api_key():
                    error_text = (
                        "Missing `GROQ_API_KEY`. Add it to `talentrag/.env` or enter it in the sidebar."
                    )
                    st.error(error_text)
                    st.session_state["chat_messages"].append(
                        {"role": "assistant", "content": error_text, "steps": []}
                    )
                else:
                    with st.spinner("Agent thinking and running tools..."):
                        history_for_agent = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state["chat_messages"][:-1]
                            if m["role"] in {"user", "assistant"}
                        ]
                        agent_response: AgentResponse = agent_instance.run(
                            prompt_to_run,
                            chat_history=history_for_agent,
                        )
                    st.markdown(agent_response.final_answer)
                    if agent_response.error:
                        st.warning(f"Note: {agent_response.error}")
                    render_agent_steps(agent_response.steps)
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": agent_response.final_answer,
                            "steps": agent_response.steps,
                        }
                    )

        if st.session_state["chat_messages"]:
            if st.button("Clear Chat History"):
                st.session_state["chat_messages"] = []
                st.rerun()
