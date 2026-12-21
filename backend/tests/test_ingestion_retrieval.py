import json
import sys
from pathlib import Path
from types import SimpleNamespace

import faiss
import fitz
import numpy as np
import pytest

from financial_assistant.config import Settings
from financial_assistant.ingestion import _figure_chunks, build_index, split_text
from financial_assistant.retrieval import (
    DocumentChunk,
    EMBEDDING_BACKEND,
    EmbeddingModelError,
    FastEmbedTextEmbedder,
    IndexNotReadyError,
    Retriever,
    save_index,
)


class FixedEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_local_embedder_uses_quantized_model_and_normalizes_vectors(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class ModelStub:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def embed(self, texts, **kwargs):
            captured["texts"] = texts
            captured["embed_kwargs"] = kwargs
            return iter(([3.0, 0.0], [0.0, 4.0]))

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=ModelStub))
    embedder = FastEmbedTextEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    vectors = embedder.encode(["test query", "another query"])

    assert captured["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert captured["threads"] == 1
    assert captured["texts"] == ["test query", "another query"]
    assert captured["embed_kwargs"] == {"batch_size": 8, "parallel": 1}
    assert vectors.shape == (2, 2)
    assert np.allclose(vectors, [[1.0, 0.0], [0.0, 1.0]])


def test_local_embedder_rejects_zero_norm_vectors(monkeypatch) -> None:
    class ModelStub:
        def __init__(self, *, model_name: str, cache_dir: str, threads: int) -> None:
            self.settings = (model_name, cache_dir, threads)

        def embed(self, texts: list[str], batch_size: int, parallel: int):
            self.execution = (batch_size, parallel)
            return iter(([0.0, 0.0] for _ in texts))

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=ModelStub))
    embedder = FastEmbedTextEmbedder("sentence-transformers/all-MiniLM-L6-v2")

    with pytest.raises(EmbeddingModelError, match="invalid norm"):
        embedder.encode(["test query"])


def test_split_text_preserves_all_words_with_overlap() -> None:
    words = [f"word{i}" for i in range(12)]
    chunks = split_text(" ".join(words), words_per_chunk=5, overlap_words=2)
    assert chunks == [
        "word0 word1 word2 word3 word4",
        "word3 word4 word5 word6 word7",
        "word6 word7 word8 word9 word10",
        "word9 word10 word11",
    ]


def test_faiss_index_round_trip_preserves_source_metadata(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(
            text="Debt repayment information",
            source="policy_01.pdf",
            page=5,
            chunk_id="policy_01-p5-c1",
        )
    ]
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray([[1.0, 0.0]], dtype=np.float32))
    save_index(index, chunks, tmp_path, "test-model")

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["embedding_backend"] == EMBEDDING_BACKEND

    loaded_index = faiss.read_index(str(tmp_path / "financial.faiss"))
    retriever = Retriever(
        loaded_index,
        chunks,
        FixedEmbedder(),
        min_score=0.2,
    )
    results = retriever.search("debt")
    assert len(results) == 1
    assert results[0].source == "policy_01.pdf"
    assert results[0].page == 5


def test_legacy_index_error_explains_rebuild_is_required(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    settings = replace(
        Settings.from_env(),
        index_dir=tmp_path,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    (tmp_path / "financial.faiss").write_bytes(b"")
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "embedding_model": settings.embedding_model,
                "chunks": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(IndexNotReadyError, match="predates the local FastEmbed model"):
        Retriever.from_settings(settings)


def test_index_ingestion_uses_local_embeddings_and_records_backend(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class ModelStub:
        def __init__(self, *, model_name: str, cache_dir: str, threads: int) -> None:
            self.settings = (model_name, cache_dir, threads)

        def embed(self, texts: list[str], batch_size: int, parallel: int):
            self.execution = (batch_size, parallel)
            return iter(([1.0, 0.0] for _ in texts))

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=ModelStub))
    source_dir = tmp_path / "pdfs"
    source_dir.mkdir()
    for filename in ("policy_01.pdf", "policy_02.pdf"):
        document = fitz.open()
        document.new_page().insert_text((72, 72), f"Content from {filename}")
        document.save(source_dir / filename)
        document.close()

    settings = Settings(
        project_root=tmp_path,
        backend_root=tmp_path,
        source_pdfs_dir=source_dir,
        figure_summaries_dir=tmp_path / "figures",
        index_dir=tmp_path / "index",
        embedding_model="test-model",
        openrouter_api_key="",
        openrouter_model="provider/model",
        openrouter_vision_model="provider/vision",
        openrouter_base_url="https://openrouter.ai/api/v1",
        min_retrieval_score=0.2,
        cors_allowed_origins=(),
        flask_debug=False,
    )

    chunk_count = build_index(settings)
    metadata = json.loads(
        (settings.index_dir / "metadata.json").read_text(encoding="utf-8")
    )
    index = faiss.read_index(str(settings.index_dir / "financial.faiss"))

    assert chunk_count == 2
    assert metadata["embedding_backend"] == EMBEDDING_BACKEND
    assert index.ntotal == chunk_count


def test_retriever_filters_low_similarity_matches() -> None:
    chunks = [
        DocumentChunk(
            text="Unrelated passage",
            source="policy_02.pdf",
            page=2,
            chunk_id="policy_02-p2-c1",
        )
    ]
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray([[0.0, 1.0]], dtype=np.float32))
    retriever = Retriever(index, chunks, FixedEmbedder(), min_score=0.2)
    assert retriever.search("debt") == []


def test_figure_summary_metadata_is_preserved_as_a_search_chunk(tmp_path: Path) -> None:
    source_pdf = fitz.open()
    source_pdf.new_page()
    source_pdf.save(tmp_path / "policy_02.pdf")
    source_pdf.close()

    summary_dir = tmp_path / "figures"
    summary_dir.mkdir()
    (summary_dir / "fig_01.txt").write_text(
        "Figure: fig_01\n"
        "Source: policy_02.pdf\n"
        "Page: 1\n"
        "Summary:\nThe diagram shows the steps for disputing a credit report error.\n",
        encoding="utf-8",
    )
    settings = Settings(
        project_root=tmp_path,
        backend_root=tmp_path,
        source_pdfs_dir=tmp_path,
        figure_summaries_dir=summary_dir,
        index_dir=tmp_path / "index",
        embedding_model="test-model",
        openrouter_api_key="",
        openrouter_model="provider/model",
        openrouter_vision_model="provider/vision",
        openrouter_base_url="https://openrouter.ai/api/v1",
        min_retrieval_score=0.2,
        cors_allowed_origins=(),
        flask_debug=False,
    )

    chunks = _figure_chunks(settings)
    assert len(chunks) == 1
    assert chunks[0].kind == "figure_summary"
    assert chunks[0].figure_id == "fig_01"
    assert chunks[0].source == "policy_02.pdf"
    assert chunks[0].page == 1
