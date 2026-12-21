from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from financial_assistant.config import Settings


class IndexNotReadyError(RuntimeError):
    """Raised when the persisted document index is missing or incompatible."""


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    page: int
    chunk_id: str
    kind: str = "document"
    figure_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> DocumentChunk:
        return cls(
            text=str(value["text"]),
            source=str(value["source"]),
            page=int(value["page"]),
            chunk_id=str(value["chunk_id"]),
            kind=str(value.get("kind", "document")),
            figure_id=(
                str(value["figure_id"])
                if value.get("figure_id") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class SearchResult:
    text: str
    source: str
    page: int
    score: float
    kind: str
    figure_id: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class LocalSentenceEmbedder:
    def __init__(
        self,
        model_name: str,
        token: str = "",
        cache_folder: Path | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            token=token or None,
            cache_folder=str(cache_folder) if cache_folder else None,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class Retriever:
    def __init__(
        self,
        index: faiss.Index,
        chunks: list[DocumentChunk],
        embedder: Embedder,
        min_score: float = 0.20,
    ) -> None:
        if index.ntotal != len(chunks):
            raise IndexNotReadyError("FAISS index and metadata have different sizes; rebuild the index.")
        self._index = index
        self._chunks = chunks
        self._embedder = embedder
        self._min_score = min_score

    @classmethod
    def from_settings(cls, settings: Settings) -> Retriever:
        index_path = settings.index_dir / "financial.faiss"
        metadata_path = settings.index_dir / "metadata.json"
        if not index_path.is_file() or not metadata_path.is_file():
            raise IndexNotReadyError(
                "The local knowledge index is missing. Run "
                "`python -m financial_assistant.ingestion` first."
            )

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexNotReadyError(
                "The local index metadata cannot be read. Rebuild the index."
            ) from exc
        if not isinstance(metadata, dict):
            raise IndexNotReadyError("The local index metadata is invalid. Rebuild the index.")
        indexed_model = metadata.get("embedding_model")
        if indexed_model != settings.embedding_model:
            raise IndexNotReadyError(
                "The index was built with a different embedding model. "
                "Rebuild it with the configured EMBEDDING_MODEL."
            )

        try:
            index = faiss.read_index(str(index_path))
        except (OSError, RuntimeError) as exc:
            raise IndexNotReadyError(
                "The local FAISS index cannot be read. Rebuild the index."
            ) from exc
        metadata_chunks = metadata.get("chunks")
        if not isinstance(metadata_chunks, list) or not all(
            isinstance(item, dict) for item in metadata_chunks
        ):
            raise IndexNotReadyError("The local index metadata is invalid. Rebuild the index.")
        chunks = [
            DocumentChunk.from_dict(item)
            for item in metadata_chunks
        ]
        if not chunks:
            raise IndexNotReadyError("The local knowledge index contains no document chunks.")

        return cls(
            index=index,
            chunks=chunks,
            embedder=LocalSentenceEmbedder(
                settings.embedding_model,
                token=settings.huggingface_token,
                cache_folder=settings.hf_cache_dir,
            ),
            min_score=settings.min_retrieval_score,
        )

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            return []
        query_vector = self._embedder.encode([query])
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("The embedding model returned an invalid query vector.")
        if query_vector.shape[1] != self._index.d:
            raise IndexNotReadyError(
                "Embedding dimensions do not match the saved index. Rebuild the index."
            )

        scores, positions = self._index.search(
            np.asarray(query_vector, dtype=np.float32),
            min(limit, len(self._chunks)),
        )
        results: list[SearchResult] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0 or float(score) < self._min_score:
                continue
            chunk = self._chunks[int(position)]
            results.append(
                SearchResult(
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    score=float(score),
                    kind=chunk.kind,
                    figure_id=chunk.figure_id,
                )
            )
        return results


def save_index(
    index: faiss.Index,
    chunks: list[DocumentChunk],
    index_dir: Path,
    embedding_model: str,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "financial.faiss"
    metadata_path = index_dir / "metadata.json"
    temporary_index_path = index_dir / "financial.faiss.tmp"
    temporary_metadata_path = index_dir / "metadata.json.tmp"

    faiss.write_index(index, str(temporary_index_path))
    temporary_metadata_path.write_text(
        json.dumps(
            {
                "version": 1,
                "embedding_model": embedding_model,
                "chunks": [chunk.to_dict() for chunk in chunks],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary_index_path.replace(index_path)
    temporary_metadata_path.replace(metadata_path)
