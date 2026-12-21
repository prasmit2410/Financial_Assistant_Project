from pathlib import Path

import pytest

from financial_assistant.config import Settings
from financial_assistant.figure_summarizer import (
    FigureSummaryError,
    summarize_pages,
)


def test_figure_summary_requires_an_openrouter_key(tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        backend_root=tmp_path,
        source_pdfs_dir=tmp_path,
        figure_summaries_dir=tmp_path / "figures",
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

    with pytest.raises(FigureSummaryError, match="OPENROUTER_API_KEY"):
        summarize_pages(tmp_path / "missing.pdf", [1], settings)
