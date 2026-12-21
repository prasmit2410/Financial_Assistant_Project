from pathlib import Path

import faiss
import fitz
import numpy as np

from financial_assistant.config import Settings
from financial_assistant.ingestion import _figure_chunks, split_text
from financial_assistant.retrieval import (
    DocumentChunk,
    LocalSentenceEmbedder,
    Retriever,
    save_index,
)


class FixedEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_hugging_face_credentials_and_cache_are_passed_to_model(
    monkeypatch,
    tmp_path: Path,
) -> None:
    import sentence_transformers

    captured: dict[str, object] = {}

    class ModelStub:
        def __init__(self, *args, **kwargs) -> None:
            captured["args"] = args
            captured.update(kwargs)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", ModelStub)
    LocalSentenceEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2",
        token="hf-test-token",
        cache_folder=tmp_path / "cache",
    )

    assert captured["token"] == "hf-test-token"
    assert captured["cache_folder"] == str(tmp_path / "cache")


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
        hf_cache_dir=tmp_path / "hf-cache",
        embedding_model="test-model",
        huggingface_token="",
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
