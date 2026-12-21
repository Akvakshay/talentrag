"""Filtered RAG vector store using SentenceTransformers and local Qdrant.

Stores overlapping resume chunks along with structured metadata payloads:
`filename`, `candidate_name`, `skills`, `experience_years`, and `education`.
Also persists parsed structured candidate records so agent tools can run
side-by-side comparisons and targeted interview question generation.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from parser import BASE_DIR, MatchResult, Resume, extract_candidate_label

DEFAULT_COLLECTION_NAME = "talentrag_resumes"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_STORAGE_DIR = BASE_DIR / "qdrant_data"


@dataclass
class SearchHit:
    """Represents a single semantic search result from Qdrant."""

    score: float
    filename: str
    candidate_name: str
    skills: list[str]
    experience_years: float
    education: list[str]
    chunk_text: str
    chunk_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "filename": self.filename,
            "candidate_name": self.candidate_name,
            "skills": self.skills,
            "experience_years": self.experience_years,
            "education": self.education,
            "chunk_index": self.chunk_index,
            "chunk_text": self.chunk_text,
        }


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping character chunks without cutting words mid-token."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    words = normalized.split(" ")
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current_words else 0)
        if current_words and current_len + added_len > chunk_size:
            chunks.append(" ".join(current_words))
            # Build overlap from the tail of the previous chunk.
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = len(prev_word) + (1 if overlap_words else 0)
                if overlap_len + next_len > chunk_overlap and overlap_words:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len += next_len
            current_words = overlap_words + [word]
            current_len = sum(len(w) for w in current_words) + max(
                0, len(current_words) - 1
            )
        else:
            current_words.append(word)
            current_len += added_len

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


class ResumeRAGStore:
    """Manages local Qdrant vector storage and structured candidate metadata."""

    def __init__(
        self,
        storage_mode: str = "disk",
        storage_path: str | Path = DEFAULT_STORAGE_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: SentenceTransformer | None = None,
    ) -> None:
        self.storage_mode = storage_mode.lower().strip()
        if self.storage_mode not in {"disk", "memory"}:
            raise ValueError("storage_mode must be 'disk' or 'memory'.")

        self.storage_path = Path(storage_path).resolve()
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self._embedder = embedder

        if self.storage_mode == "disk":
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.storage_path))
            self._registry_path: Path | None = self.storage_path / "candidates.json"
        else:
            self.client = QdrantClient(":memory:")
            self._registry_path = None

        self._candidates: dict[str, dict[str, Any]] = {}
        self._ensure_collection()
        self._load_registry()

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazily load the SentenceTransformer embedding model."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=DEFAULT_EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
            )

    def _load_registry(self) -> None:
        if self._registry_path and self._registry_path.exists():
            try:
                data = json.loads(self._registry_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._candidates = data
            except (json.JSONDecodeError, OSError):
                self._candidates = {}

    def _save_registry(self) -> None:
        if self._registry_path is None:
            return
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._registry_path.write_text(
            json.dumps(self._candidates, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def close(self) -> None:
        """Release the underlying Qdrant client (important for on-disk mode)."""
        try:
            self.client.close()
        except Exception:
            pass

    def _delete_filename_points(self, filename: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
        )

    def index_resume(
        self,
        filename: str,
        raw_text: str,
        parsed_resume: Resume,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> int:
        """Chunk, embed, and upsert a resume with metadata into Qdrant."""
        if not raw_text or not raw_text.strip():
            raise ValueError(f"Cannot index empty text for '{filename}'.")

        chunks = chunk_text(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No text chunks generated for '{filename}'.")

        candidate_name = extract_candidate_label(parsed_resume, filename)
        experience_years = float(parsed_resume.total_experience or 0.0)
        skills = [s.strip() for s in parsed_resume.skills if s.strip()]
        education = [e.strip() for e in parsed_resume.education if e.strip()]

        # Remove older chunks for this filename before upserting updated chunks.
        self._delete_filename_points(filename)

        vectors = self.embedder.encode(chunks, show_progress_bar=False)

        points: list[PointStruct] = []
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"talentrag::{filename}::{idx}")
            )
            payload = {
                "filename": filename,
                "candidate_name": candidate_name,
                "skills": skills,
                "experience_years": experience_years,
                "education": education,
                "chunk_index": idx,
                "chunk_text": chunk,
            }
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)

        self._candidates[filename] = {
            "filename": filename,
            "candidate_name": candidate_name,
            "resume": parsed_resume.model_dump(),
            "raw_text": raw_text,
            "chunk_count": len(points),
            "experience_years": experience_years,
            "skills": skills,
            "education": education,
            "match_result": None,
        }
        self._save_registry()
        return len(points)

    def save_match_result(self, filename: str, match_result: MatchResult) -> None:
        """Persist a candidate's MatchResult alongside their structured record."""
        if filename in self._candidates:
            self._candidates[filename]["match_result"] = match_result.model_dump()
            self._save_registry()

    def search_resumes(
        self,
        query: str,
        min_years: float = 0.0,
        top_k: int = 5,
    ) -> list[SearchHit]:
        """Perform semantic search in Qdrant with optional experience_years filter."""
        if not query or not query.strip():
            return []

        if self.count_chunks() == 0:
            return []

        query_vector = self.embedder.encode([query.strip()], show_progress_bar=False)[0].tolist()

        query_filter: Filter | None = None
        if min_years and float(min_years) > 0:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="experience_years",
                        range=Range(gte=float(min_years)),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=max(1, int(top_k)),
            with_payload=True,
        )

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    score=float(point.score or 0.0),
                    filename=str(payload.get("filename", "")),
                    candidate_name=str(payload.get("candidate_name", "Unknown")),
                    skills=list(payload.get("skills", [])),
                    experience_years=float(payload.get("experience_years", 0.0)),
                    education=list(payload.get("education", [])),
                    chunk_text=str(payload.get("chunk_text", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return hits

    def list_candidates(self) -> list[dict[str, Any]]:
        """Return all indexed candidate records sorted by name."""
        records = list(self._candidates.values())
        records.sort(key=lambda item: item.get("candidate_name", "").lower())
        return records

    def get_candidate(self, identifier: str) -> dict[str, Any] | None:
        """Find a candidate by exact or partial match on name or filename."""
        needle = (identifier or "").strip().lower()
        if not needle:
            return None

        # 1. Exact filename or candidate name match
        for record in self._candidates.values():
            if record.get("filename", "").lower() == needle:
                return record
            if record.get("candidate_name", "").lower() == needle:
                return record

        # 2. Substring match on name or filename
        for record in self._candidates.values():
            if needle in record.get("candidate_name", "").lower():
                return record
            if needle in record.get("filename", "").lower():
                return record

        # 3. Token overlap match (handles "Akshay" or "Verma" or slight typos)
        needle_tokens = {tok for tok in needle.replace("_", " ").replace("-", " ").split() if len(tok) > 1}
        if needle_tokens:
            best_record: dict[str, Any] | None = None
            best_overlap = 0
            for record in self._candidates.values():
                haystack = f"{record.get('candidate_name', '')} {record.get('filename', '')}".lower()
                hay_tokens = set(haystack.replace("_", " ").replace("-", " ").replace(".", " ").split())
                overlap = len(needle_tokens & hay_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_record = record
            if best_record is not None:
                return best_record

        return None

    def delete_candidate(self, filename: str) -> bool:
        """Delete a candidate's vectors and structured metadata record."""
        existed = filename in self._candidates
        self._delete_filename_points(filename)
        if existed:
            del self._candidates[filename]
            self._save_registry()
        return existed

    def count_chunks(self) -> int:
        """Return total number of vector chunks stored in the collection."""
        try:
            info = self.client.count(collection_name=self.collection_name, exact=True)
            return int(info.count)
        except Exception:
            return 0

    def count_candidates(self) -> int:
        """Return total number of indexed candidates."""
        return len(self._candidates)

    def clear(self) -> None:
        """Remove all indexed resumes and recreate an empty collection."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()
        self._candidates = {}
        self._save_registry()
