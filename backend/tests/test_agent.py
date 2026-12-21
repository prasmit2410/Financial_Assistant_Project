from pathlib import Path
from types import SimpleNamespace

from financial_assistant.agent import FinancialAssistant
from financial_assistant.config import Settings
from financial_assistant.retrieval import SearchResult


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        backend_root=tmp_path,
        source_pdfs_dir=tmp_path,
        figure_summaries_dir=tmp_path / "figures",
        index_dir=tmp_path / "index",
        embedding_model="test-model",
        openrouter_api_key="test-key",
        openrouter_model="provider/model",
        openrouter_vision_model="provider/vision",
        openrouter_base_url="https://openrouter.ai/api/v1",
        min_retrieval_score=0.2,
        cors_allowed_origins=(),
        flask_debug=False,
    )


class RetrieverStub:
    def __init__(self) -> None:
        self.results = [
            SearchResult(
                text="List debts and prioritize urgent bills.",
                source="policy_01.pdf",
                page=5,
                score=0.8,
                kind="document",
                figure_id=None,
            )
        ]

    def search(self, query: str) -> list[SearchResult]:
        return self.results


class OpenAIClientStub:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="calculate_expression",
                arguments='{"expression":"200 / 5"}',
            ),
        )
        tool_message = SimpleNamespace(
            content=None,
            tool_calls=[tool_call],
            model_dump=lambda exclude_none: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "calculate_expression",
                            "arguments": '{"expression":"200 / 5"}',
                        },
                    }
                ],
            },
        )
        final_message = SimpleNamespace(content="The result is 40.", tool_calls=None)
        self.responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=tool_message)]),
            SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
        ]

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_direct_openrouter_tool_loop_uses_retrieval_and_safe_calculator(
    tmp_path: Path,
) -> None:
    retriever = RetrieverStub()
    client = OpenAIClientStub()
    assistant = FinancialAssistant(make_settings(tmp_path), retriever, client)

    result = assistant.respond("What is 200 divided by 5?", [])

    assert result.answer == "The result is 40."
    assert result.sources == [
        {
            "source": "policy_01.pdf",
            "page": 5,
            "kind": "document",
            "figure_id": None,
        }
    ]
    assert len(client.calls) == 2
    second_call_messages = client.calls[1]["messages"]
    assert any(
        item.get("role") == "tool" and item.get("content") == "40"
        for item in second_call_messages
    )
    assert "[Source: policy_01.pdf, page 5]" in client.calls[0]["messages"][0]["content"]
