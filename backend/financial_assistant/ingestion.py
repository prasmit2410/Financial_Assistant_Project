from __future__ import annotations

import re

import faiss
import numpy as np
import fitz

from financial_assistant.config import Settings
from financial_assistant.retrieval import (
    DocumentChunk,
    FastEmbedTextEmbedder,
    EMBEDDING_BACKEND,
    save_index,
)

_DEFAULT_PDF_PATTERN = "policy_*.pdf"
_WORDS_PER_CHUNK = 380
_OVERLAP_WORDS = 70


def split_text(
    text: str,
    words_per_chunk: int = _WORDS_PER_CHUNK,
    overlap_words: int = _OVERLAP_WORDS,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    if words_per_chunk <= 0 or overlap_words < 0 or overlap_words >= words_per_chunk:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")

    step = words_per_chunk - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + words_per_chunk])
        if chunk:
            chunks.append(chunk)
        if start + words_per_chunk >= len(words):
            break
    return chunks


def _document_chunks(settings: Settings) -> list[DocumentChunk]:
    pdf_paths = sorted(settings.source_pdfs_dir.glob(_DEFAULT_PDF_PATTERN))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No {_DEFAULT_PDF_PATTERN} files found in {settings.source_pdfs_dir}."
        )
    required_pdfs = {"policy_01.pdf", "policy_02.pdf"}
    missing_pdfs = sorted(required_pdfs - {path.name for path in pdf_paths})
    if missing_pdfs:
        raise FileNotFoundError(
            "The required knowledge PDFs are missing: " + ", ".join(missing_pdfs)
        )

    chunks: list[DocumentChunk] = []
    for pdf_path in pdf_paths:
        with fitz.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text("text").strip()
                for chunk_number, text in enumerate(split_text(page_text), start=1):
                    chunks.append(
                        DocumentChunk(
                            text=text,
                            source=pdf_path.name,
                            page=page_number,
                            chunk_id=f"{pdf_path.stem}-p{page_number}-c{chunk_number}",
                        )
                    )
    return chunks


def _figure_chunks(settings: Settings) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    source_pdfs = {
        path.name: path
        for path in settings.source_pdfs_dir.glob(_DEFAULT_PDF_PATTERN)
    }
    for path in sorted(settings.figure_summaries_dir.glob("fig_*.txt")):
        contents = path.read_text(encoding="utf-8").strip()
        if not contents:
            continue

        source_match = re.search(r"(?im)^Source:\s*(.+)$", contents)
        page_match = re.search(r"(?im)^Page:\s*(\d+)\s*$", contents)
        summary_match = re.search(r"(?ims)^Summary:\s*(.+)$", contents)
        if not source_match or not page_match or not summary_match:
            raise ValueError(
                f"{path} must include Source:, Page:, and Summary: fields."
            )

        summary = summary_match.group(1).strip()
        if not summary:
            continue
        source = source_match.group(1).strip()
        page_number = int(page_match.group(1))
        if source not in source_pdfs:
            raise ValueError(f"{path} references unknown source PDF {source!r}.")
        with fitz.open(source_pdfs[source]) as source_document:
            if page_number > len(source_document):
                raise ValueError(
                    f"{path} references page {page_number}, but {source} has "
                    f"only {len(source_document)} pages."
                )
        figure_id = path.stem
        chunks.append(
            DocumentChunk(
                text=f"{figure_id}: {summary}",
                source=source,
                page=page_number,
                chunk_id=figure_id,
                kind="figure_summary",
                figure_id=figure_id,
            )
        )
    return chunks


def build_index(settings: Settings) -> int:
    chunks = _document_chunks(settings) + _figure_chunks(settings)
    if not chunks:
        raise ValueError("No readable PDF text or figure summaries were found.")

    embedder = FastEmbedTextEmbedder(settings.embedding_model)
    vectors = embedder.encode([chunk.text for chunk in chunks])
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("The embedding model returned an invalid document matrix.")
    if vectors.shape[1] == 0:
        raise ValueError("The embedding model returned zero-dimensional vectors.")

    vectors = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    save_index(
        index,
        chunks,
        settings.index_dir,
        settings.embedding_model,
        EMBEDDING_BACKEND,
    )
    return len(chunks)


def main() -> None:
    settings = Settings.from_env()
    count = build_index(settings)
    print(f"Built local FAISS index with {count} chunks at {settings.index_dir}.")


if __name__ == "__main__":
    main()
