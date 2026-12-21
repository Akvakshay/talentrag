# TalentRAG — Agentic AI Resume Screener & Matcher

**TalentRAG** is a standalone, portfolio-ready AI recruiting assistant that combines **structured LLM extraction (Pydantic)**, **filtered Retrieval-Augmented Generation (SentenceTransformers + local Qdrant)**, and a **ReAct agent loop (Groq `openai/gpt-oss-120b`)** inside a clean two-tab **Streamlit** interface.

---

## Features

- **Structured Resume & JD Parsing (`parser.py`)**
  - Supports **PDF** (`pypdf`) and **DOCX** (`python-docx`, including tables).
  - Extracts typed Pydantic schemas (`JobDescription`, `Resume`, `Experience`, `MatchResult`, `MatchDetails`).
  - Handles encrypted, empty, or corrupted files gracefully with per-file reporting.
  - Guarded JSON extraction and schema validation with retry logic.

- **Filtered RAG Vector Store (`rag_store.py`)**
  - Embeds overlapping resume chunks locally using `all-MiniLM-L6-v2` (384-dim cosine similarity).
  - Stores vectors in local **Qdrant** (**on-disk persistent** at `qdrant_data/` or **in-memory** session mode) — no cloud database required.
  - Attaches structured metadata to every chunk: `filename`, `candidate_name`, `skills`, `experience_years`, and `education`.
  - Supports semantic search filtered by `experience_years >= min_years`.

- **ReAct Recruiting Agent (`agent.py`)**
  - Uses Groq (`openai/gpt-oss-120b`) with `stop=["\nObservation:"]`, proper `assistant` role messages, step limits, and malformed-output guards.
  - Exposes three tools:
    1. `search_resumes(query, min_years=0)` — Semantic vector search with optional experience filtering.
    2. `compare_candidates(candidate_a, candidate_b)` — Side-by-side comparison table and hiring recommendation against the Job Description.
    3. `generate_interview_questions(candidate_name)` — 5 targeted technical interview questions grounded in actual skills and JD gaps.

- **Two-Tab Streamlit UI (`app.py`)**
  - **Tab 1 — Upload & Index**: Parse the Job Description, upload PDF/DOCX resumes or point to a local folder, choose Qdrant storage mode, and inspect extracted candidate profiles.
  - **Tab 2 — Query, Rank & Interview Prep**: Score & rank all indexed candidates, run direct quick tools, and chat with the ReAct agent with an expandable **Agent Reasoning Trace**.

---

## Architecture Flow

```mermaid
flowchart LR
    JD[Job Description] --> Parser[parser.py<br/>Pydantic + Groq]
    Docs[PDF / DOCX Resumes] --> Parser
    Parser --> Store[rag_store.py<br/>all-MiniLM-L6-v2 + Local Qdrant]
    Parser --> Registry[Structured Candidate Profiles]
    Store --> Agent[agent.py<br/>ReAct Loop · openai/gpt-oss-120b]
    Registry --> Agent
    Agent --> T1[search_resumes]
    Agent --> T2[compare_candidates]
    Agent --> T3[generate_interview_questions]
    Agent --> UI[app.py<br/>Streamlit 2-Tab UI]
```

---

## Project Structure

```text
talentrag/
├── app.py              # Two-tab Streamlit UI
├── parser.py           # PDF/DOCX extraction, Pydantic schemas, Groq parsing & scoring
├── rag_store.py        # SentenceTransformers + local Qdrant filtered vector store
├── agent.py            # ReAct agent loop & 3 recruiting tools
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Ignores .env, venvs, __pycache__, qdrant_data/
└── README.md           # Project documentation
```

---

## Setup & Installation

1. **Navigate into `talentrag/`:**
   ```bash
   cd talentrag
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Groq API key:**
   ```bash
   # Windows (PowerShell):
   Copy-Item .env.example .env
   # macOS / Linux:
   cp .env.example .env
   ```
   Open `.env` and replace `your_key_here` with your Groq API key:
   ```env
   GROQ_API_KEY=gsk_...
   ```
   *(Never commit `.env` to Git. You can also supply a session-only key override in the sidebar.)*

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## Usage Guide

1. Open **Tab 1 — Upload & Index**:
   - Paste a Job Description (or upload `.txt`/`.md`/`.pdf`/`.docx`, or click **Load Sample JD**) and click **Parse Job Description**.
   - Upload PDF/DOCX resumes or enter a local folder path (if you have sample resumes in `../week1/day5/resumes`, the folder path field can auto-detect it).
   - Click **Parse & Index Uploaded Files** or **Parse & Index Folder**.
   - Review parsed candidate cards in the **Indexed Candidate Library**.

2. Open **Tab 2 — Query, Rank & Interview Prep**:
   - Click **Score & Rank All** to generate structured match scores, matched/missing skills, and verdicts.
   - Use **Quick Tools** for filtered semantic search, side-by-side comparison, or generating 5 targeted interview questions.
   - Ask open-ended questions in the **ReAct Recruiting Agent Chat** and expand **Agent Reasoning Trace** to inspect each `Thought`, `Action`, `Action Input`, and `Observation`.

---

## Notes & Troubleshooting

- **First run download**: The first time `all-MiniLM-L6-v2` loads, `sentence-transformers` downloads the model (~90 MB) to your local cache.
- **Scanned PDFs**: PDFs without selectable text (image-only scans) are skipped cleanly with a warning message.
- **Local Qdrant lock**: When using **On-Disk** storage mode, avoid opening multiple concurrent app processes pointing to the same `qdrant_data/` directory. Use **In-Memory** mode for quick multi-session demos.
- **Missing API key**: If `GROQ_API_KEY` is missing, the UI displays a clear warning instead of crashing.
