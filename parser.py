"""Resume and job description parsing module for TalentRAG.

Refactored from the original week1/day5/resumer_parser.py prototype to be
import-safe, resilient to malformed files/LLM outputs, and reusable across
CLI scripts, vector indexing pipelines, and the Streamlit UI.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

from docx import Document
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError, field_validator
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()  # Also respect a .env in the current working directory if present.

DEFAULT_MODEL = "openai/gpt-oss-120b"
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class JobDescription(BaseModel):
    """Structured representation of a job description."""

    role: str = "Unknown Role"
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    minimum_experience: float | None = None
    education_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class Experience(BaseModel):
    """A single work experience or internship entry."""

    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = Field(default_factory=list)

    @field_validator("skills_used", mode="before")
    @classmethod
    def _coerce_skills_used(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item) for item in value if str(item).strip()]


class Resume(BaseModel):
    """Structured representation of a parsed candidate resume."""

    name: str | None = None
    email: str | None = None
    phone: str | None = None
    total_experience: float | None = None
    skills: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    @field_validator("total_experience", mode="before")
    @classmethod
    def _coerce_experience(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            years = float(value)
            return max(0.0, years)
        except (TypeError, ValueError):
            match = re.search(r"(\d+(?:\.\d+)?)", str(value))
            return float(match.group(1)) if match else None

    @field_validator("skills", "education", "projects", "certifications", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return [str(item).strip() for item in value if str(item).strip()]


class MatchDetails(BaseModel):
    """Structured breakdown of how well a candidate fits a job description."""

    candidate_name: str = "Unknown Candidate"
    matching_skills: list[str] = Field(default_factory=list)
    missing_important_skills: list[str] = Field(default_factory=list)
    experience_requirement_met: bool | None = None
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    verdict: str = ""


class MatchResult(BaseModel):
    """Overall candidate-to-JD match score and structured details."""

    score: float = Field(default=0.0, ge=0.0, le=100.0)
    details: MatchDetails = Field(default_factory=MatchDetails)

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            match = re.search(r"(\d+(?:\.\d+)?)", str(value))
            numeric = float(match.group(1)) if match else 0.0
        return max(0.0, min(100.0, round(numeric, 1)))


@dataclass
class RawResumeDocument:
    """Extracted plain-text contents of a single resume file."""

    filename: str
    text: str
    source_path: str | None = None


@dataclass
class ResumeLoadError:
    """Represents a file that could not be parsed or read cleanly."""

    filename: str
    reason: str


# ---------------------------------------------------------------------------
# Groq Client & JSON Helpers
# ---------------------------------------------------------------------------
def get_api_key(override_key: str | None = None) -> str | None:
    """Return an explicit API key override or the GROQ_API_KEY env variable."""
    if override_key and override_key.strip():
        return override_key.strip()
    load_dotenv(BASE_DIR / ".env")
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    return env_key or None


def get_groq_client(api_key: str | None = None) -> Groq:
    """Initialize a Groq client or raise a clear ValueError if key is missing."""
    resolved_key = get_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to talentrag/.env or enter it in the sidebar."
        )
    return Groq(api_key=resolved_key)


def _strip_code_fences(raw_text: str) -> str:
    """Remove accidental markdown JSON code fences from LLM output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output, tolerating wrapper text."""
    cleaned = _strip_code_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("LLM response did not contain a valid JSON object.")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from the LLM, got another type.")
    return parsed


def _call_structured_llm(
    client: Groq,
    messages: list[dict[str, str]],
    schema_cls: type[T],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_retries: int = 2,
) -> T:
    """Call Groq with JSON mode and validate output against a Pydantic model."""
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("LLM returned an empty response.")

            data = _extract_json_object(content)
            return schema_cls.model_validate(data)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(0.8 * (attempt + 1))
                continue
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            if ("rate limit" in message or "429" in message) and attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            break

    raise RuntimeError(
        f"Failed to obtain valid {schema_cls.__name__} JSON from Groq: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# File Reading (PDF / DOCX / TXT)
# ---------------------------------------------------------------------------
def read_pdf(source: str | Path | BinaryIO) -> str:
    """Extract text from a PDF path or binary stream with safe page handling."""
    try:
        reader = PdfReader(source)
    except Exception as exc:
        raise ValueError(f"Could not open PDF file: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError("PDF is password-protected/encrypted.")
        except Exception as exc:
            raise ValueError(f"PDF is encrypted and cannot be read: {exc}") from exc

    chunks: list[str] = []
    for page in reader.pages:
        page_text = ""
        try:
            extracted = page.extract_text()
            if extracted:
                page_text = extracted.strip()
        except Exception:
            # Skip individual unreadable pages while still extracting others.
            page_text = ""
        if page_text:
            chunks.append(page_text)

    return "\n\n".join(chunks).strip()


def read_docx(source: str | Path | BinaryIO) -> str:
    """Extract text from paragraphs and tables of a DOCX path or binary stream."""
    try:
        doc = Document(source)
    except Exception as exc:
        raise ValueError(f"Could not open DOCX file: {exc}") from exc

    lines: list[str] = []
    for paragraph in doc.paragraphs:
        if paragraph.text and paragraph.text.strip():
            lines.append(paragraph.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text and cell.text.strip()
            ]
            if row_cells:
                # Deduplicate adjacent merged-cell repeats while keeping order.
                deduped: list[str] = []
                for cell_text in row_cells:
                    if not deduped or deduped[-1] != cell_text:
                        deduped.append(cell_text)
                lines.append(" | ".join(deduped))

    return "\n".join(lines).strip()


def read_resume(file_path: str | Path) -> str:
    """Read a PDF or DOCX resume from disk and return cleaned plain text."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    elif suffix == ".docx":
        text = read_docx(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Only PDF and DOCX are supported."
        )

    if not text or not text.strip():
        raise ValueError(
            "No selectable text could be extracted (the file may be scanned or empty)."
        )
    return text.strip()


def read_resume_bytes(filename: str, data: bytes) -> str:
    """Read a PDF or DOCX resume from raw bytes (e.g. Streamlit file uploader)."""
    if not data:
        raise ValueError("Uploaded file is empty (0 bytes).")

    suffix = Path(filename).suffix.lower()
    stream = io.BytesIO(data)

    if suffix == ".pdf":
        text = read_pdf(stream)
    elif suffix == ".docx":
        text = read_docx(stream)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Only PDF and DOCX are supported."
        )

    if not text or not text.strip():
        raise ValueError(
            "No selectable text could be extracted (the file may be scanned or empty)."
        )
    return text.strip()


def read_text_upload(filename: str, data: bytes) -> str:
    """Extract text from an uploaded job description file (TXT, MD, PDF, DOCX)."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        return data.decode("utf-8", errors="replace").strip()
    if suffix in SUPPORTED_EXTENSIONS:
        return read_resume_bytes(filename, data)
    raise ValueError(
        f"Unsupported job description format '{suffix}'. Use .txt, .md, .pdf, or .docx."
    )


def resolve_folder_path(folder_path: str | Path) -> Path:
    """Resolve a folder path reliably against absolute path, CWD, or BASE_DIR."""
    raw = Path(folder_path).expanduser()
    if raw.is_absolute():
        return raw.resolve()

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    base_candidate = (BASE_DIR / raw).resolve()
    return base_candidate


def load_resumes_from_folder(
    folder_path: str | Path,
) -> tuple[list[RawResumeDocument], list[ResumeLoadError]]:
    """Read all supported PDF/DOCX resumes from a folder without failing on bad files."""
    resolved = resolve_folder_path(folder_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Resume folder does not exist: {resolved}")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {resolved}")

    documents: list[RawResumeDocument] = []
    errors: list[ResumeLoadError] = []

    candidates = sorted(
        p
        for p in resolved.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not candidates:
        return documents, errors

    for file_path in candidates:
        try:
            text = read_resume(file_path)
            documents.append(
                RawResumeDocument(
                    filename=file_path.name,
                    text=text,
                    source_path=str(file_path),
                )
            )
        except Exception as exc:
            errors.append(ResumeLoadError(filename=file_path.name, reason=str(exc)))

    return documents, errors


# ---------------------------------------------------------------------------
# LLM Parsing & Scoring Functions
# ---------------------------------------------------------------------------
def parse_job_description(
    job_description_text: str,
    client: Groq | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> JobDescription:
    """Extract a structured JobDescription schema from raw JD text."""
    if not job_description_text or not job_description_text.strip():
        raise ValueError("Job description text cannot be empty.")

    groq_client = client or get_groq_client(api_key)
    schema = json.dumps(JobDescription.model_json_schema())

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert HR analyst. Extract structured details from the job "
                f"description below and return ONLY valid JSON matching this schema:\n{schema}\n"
                "Rules:\n"
                "- Do not return the schema itself (no 'properties', 'title', or 'type' wrapper).\n"
                "- If minimum_experience is not specified, return null.\n"
                "- If a list field has no information, return an empty list [].\n"
                "- Do not invent requirements not present in the text."
            ),
        },
        {
            "role": "user",
            "content": f"Analyze the following job description:\n\n{job_description_text.strip()}",
        },
    ]

    return _call_structured_llm(groq_client, messages, JobDescription, model=model)


def parse_resume(
    resume_text: str,
    client: Groq | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> Resume:
    """Extract a structured Resume schema from raw resume text."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    groq_client = client or get_groq_client(api_key)
    schema = json.dumps(Resume.model_json_schema())

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert resume parser. Extract information based on meaning "
                "regardless of exact section headings (e.g., Experience, Work History, "
                "Employment, Professional Experience, Internships). Capture skills mentioned "
                "in skills sections, work experience, internships, and projects.\n"
                f"Return ONLY valid JSON matching this schema:\n{schema}\n"
                "Rules:\n"
                "- Do not return the schema itself.\n"
                "- Do not invent information. Use null for missing scalar values and [] for empty lists.\n"
                "- Include internships inside `experiences`.\n"
                "- Compute `total_experience` as a numeric value in years (e.g. 0.5, 1.0, 2.5); "
                "return 0.0 for fresh graduates with no work/internship duration stated, or null if unclear.\n"
                "- Deduplicate skills cleanly."
            ),
        },
        {
            "role": "user",
            "content": f"Parse the following resume:\n\n{resume_text.strip()}",
        },
    ]

    return _call_structured_llm(groq_client, messages, Resume, model=model)


def score_candidate(
    job: JobDescription,
    resume: Resume,
    client: Groq | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> MatchResult:
    """Compare a parsed Resume against a JobDescription and return a MatchResult."""
    groq_client = client or get_groq_client(api_key)
    schema = json.dumps(MatchResult.model_json_schema())

    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior technical recruiter evaluating a candidate fairly against "
                "a job description. Ground every observation strictly in the provided JSON.\n"
                f"Return ONLY valid JSON matching this schema:\n{schema}\n"
                "Rules:\n"
                "- `score` must be a number from 0 to 100.\n"
                "- Include matching skills, missing important skills, whether the experience "
                "requirement is met (true/false/null), strengths, concerns, and a concise verdict.\n"
                "- Do not return the schema itself."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Job Description:\n{job.model_dump_json(indent=2)}\n\n"
                f"Candidate Resume:\n{resume.model_dump_json(indent=2)}"
            ),
        },
    ]

    return _call_structured_llm(groq_client, messages, MatchResult, model=model)


def extract_candidate_label(resume: Resume, filename: str) -> str:
    """Return the candidate's parsed name or a clean fallback derived from filename."""
    if resume.name and resume.name.strip():
        return resume.name.strip()
    stem = Path(filename).stem
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return cleaned or filename
