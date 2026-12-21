from pathlib import Path

from financial_assistant.config import BACKEND_ROOT, PROJECT_ROOT, Settings


def test_settings_read_hugging_face_token_and_deployment_origins(
    monkeypatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "https://assistant.netlify.app, https://custom.example/",
    )
    monkeypatch.setenv("HF_HOME", ".cache/test-hf")

    settings = Settings.from_env()

    assert settings.huggingface_token == "hf-test-token"
    assert settings.hf_cache_dir == BACKEND_ROOT / ".cache" / "test-hf"
    assert settings.cors_allowed_origins == (
        "https://assistant.netlify.app",
        "https://custom.example",
    )
    assert settings.project_root == PROJECT_ROOT
    assert settings.source_pdfs_dir == BACKEND_ROOT / "data" / "source_pdfs"


def test_hugging_face_token_is_not_required(monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    settings = Settings.from_env()

    assert settings.huggingface_token == ""
    assert settings.hf_cache_dir == Path.home() / ".cache" / "huggingface"
