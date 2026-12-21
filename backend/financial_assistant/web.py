from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory

from financial_assistant.agent import (
    AgentConfigurationError,
    AgentRequestError,
    FinancialAssistant,
)
from financial_assistant.config import Settings
from financial_assistant.retrieval import (
    EMBEDDING_BACKEND,
    EmbeddingModelError,
    IndexNotReadyError,
)

_MAX_MESSAGE_LENGTH = 4000
_MAX_HISTORY_ITEMS = 12
_MAX_HISTORY_MESSAGE_LENGTH = 2000
_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def _validated_history(value: Any) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("history must be a list of user and assistant messages.")

    history: list[dict[str, str]] = []
    for item in value[-_MAX_HISTORY_ITEMS:]:
        if not isinstance(item, dict):
            raise ValueError("Each history item must be an object.")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError("History items must have a user/assistant role and text content.")
        content = content.strip()
        if not content or len(content) > _MAX_HISTORY_MESSAGE_LENGTH:
            raise ValueError("History messages must be non-empty and at most 2000 characters.")
        history.append({"role": role, "content": content})
    return history


def create_app(
    settings: Settings | None = None,
    assistant: Any | None = None,
    serve_frontend: bool = False,
) -> Flask:
    active_settings = settings or Settings.from_env()
    app = Flask(
        __name__,
        static_folder=str(_FRONTEND_DIR / "static") if serve_frontend else None,
    )
    app.config.update(
        DEBUG=active_settings.flask_debug,
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    active_assistant = assistant or FinancialAssistant(active_settings)

    if serve_frontend:

        @app.get("/")
        def index() -> Any:
            return send_from_directory(_FRONTEND_DIR, "index.html")

        @app.get("/config.js")
        def frontend_config() -> Response:
            return Response(
                'window.FINANCIAL_API_BASE_URL = "";\n',
                mimetype="application/javascript",
            )

    else:

        @app.get("/")
        def index() -> Any:
            return jsonify(
                service="financial-assistant-api",
                health="/healthz",
                chat="/api/chat",
            )

    @app.after_request
    def add_cors_headers(response: Any) -> Any:
        origin = request.headers.get("Origin", "").rstrip("/")
        if origin and origin in active_settings.cors_allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers.add("Vary", "Origin")
        return response

    @app.get("/healthz")
    def health() -> tuple[Any, int]:
        index_path = active_settings.index_dir / "financial.faiss"
        metadata_path = active_settings.index_dir / "metadata.json"
        index_ready = index_path.is_file() and metadata_path.is_file()
        if index_ready:
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                index_ready = False
            else:
                index_ready = (
                    isinstance(metadata, dict)
                    and metadata.get("embedding_model") == active_settings.embedding_model
                    and metadata.get("embedding_backend") == EMBEDDING_BACKEND
                )
        return jsonify(
            status="ok" if index_ready else "needs_ingestion",
            index_ready=index_ready,
        ), (200 if index_ready else 503)

    @app.post("/api/chat")
    def chat() -> tuple[Any, int] | Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a JSON object with a message field."), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="message must be a non-empty string."), 400
        message = message.strip()
        if len(message) > _MAX_MESSAGE_LENGTH:
            return jsonify(error="message must be at most 4000 characters."), 413

        try:
            history = _validated_history(payload.get("history"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        try:
            result = active_assistant.respond(message, history)
        except AgentConfigurationError as exc:
            return jsonify(error=str(exc)), 503
        except EmbeddingModelError as exc:
            return jsonify(error=str(exc)), 503
        except AgentRequestError as exc:
            return jsonify(error=str(exc)), 502
        except IndexNotReadyError as exc:
            return jsonify(error=str(exc)), 503

        return jsonify(
            answer=result.answer,
            sources=result.sources,
        )

    return app
