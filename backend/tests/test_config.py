from financial_assistant.config import BACKEND_ROOT, PROJECT_ROOT, Settings


def test_settings_read_deployment_origins_and_local_embedding_model(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "https://assistant.netlify.app, https://custom.example/",
    )

    settings = Settings.from_env()

    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.cors_allowed_origins == (
        "https://assistant.netlify.app",
        "https://custom.example",
    )
    assert settings.project_root == PROJECT_ROOT
    assert settings.source_pdfs_dir == BACKEND_ROOT / "data" / "source_pdfs"
