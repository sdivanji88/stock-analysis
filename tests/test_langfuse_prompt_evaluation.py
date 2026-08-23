"""Tests for the hosted Langfuse summarizer prompt-evaluation runner."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from typing import Any

from examples.run_langfuse_prompt_evaluation import (
    PROMPT_VARIANTS,
    OllamaJudge,
    _select_query_dataset_items,
    response_length_evaluator,
    run_prompt_evaluations,
)
from stock_analysis.utils.config import Config


def _config() -> Config:
    return Config(
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        langfuse_base_url="https://cloud.langfuse.com",
        langfuse_eval_dataset_name="prompt-evaluation",
        eval_judge_model="llama3.2:3b",
        ollama_base_url="http://localhost:11434",
        ollama_num_ctx=16384,
    )


def test_response_length_evaluator_is_deterministic() -> None:
    """Length scoring neither calls a model nor depends on expected output."""
    result = response_length_evaluator(output="short report")
    assert result == {
        "name": "response_length",
        "value": len("short report"),
        "comment": f"{len('short report')} characters.",
    }


def _expected_search_output() -> dict[str, str]:
    return {
        "name": "internet_search",
        "content": json.dumps(
            {
                "results": [
                    {
                        "title": "NVIDIA revenue outlook",
                        "url": "https://example.com/nvda",
                        "content": "NVIDIA revenue is expected to grow.",
                    }
                ]
            }
        ),
    }


def test_ollama_judge_creates_a_fresh_client_and_returns_two_metrics() -> None:
    """Every async evaluation owns its Ollama client and emits both judge scores."""
    constructed: list[dict[str, Any]] = []
    prompts: list[str] = []

    class FakeJudge:
        async def ainvoke(self, prompt: str) -> Any:
            prompts.append(prompt)
            return SimpleNamespace(
                content=(
                    "QUALITY_SCORE: 4\n"
                    "QUALITY_COMMENT: Clear and balanced.\n"
                    "FACTUAL_AGREEMENT_SCORE: 5\n"
                    "FACTUAL_AGREEMENT_COMMENT: Claims match the supplied evidence."
                )
            )

    def factory(**kwargs: Any) -> FakeJudge:
        constructed.append(kwargs)
        return FakeJudge()

    judge = OllamaJudge(_config(), judge_factory=factory)
    result = asyncio.run(
        judge(
            input="TSLA",
            output="report",
            expected_output=_expected_search_output(),
        )
    )
    asyncio.run(
        judge(
            input="TSLA",
            output="report",
            expected_output=_expected_search_output(),
        )
    )

    assert result == [
        {"name": "report_quality", "value": 4, "comment": "Clear and balanced."},
        {
            "name": "factual_agreement",
            "value": 5,
            "comment": "Claims match the supplied evidence.",
        },
    ]
    assert constructed == [
        {
            "model": "llama3.2:3b",
            "base_url": "http://localhost:11434",
            "num_ctx": 16384,
            "temperature": 0,
        }
    ] * 2
    assert "NVIDIA revenue outlook" in prompts[0]


def test_ollama_judge_scores_invalid_response_and_errors_without_raising() -> None:
    """Malformed judge output and transport failures become experiment score data."""

    class InvalidJudge:
        async def ainvoke(self, _: str) -> Any:
            return SimpleNamespace(content="I cannot decide.")

    invalid = asyncio.run(
        OllamaJudge(_config(), judge_factory=lambda **_: InvalidJudge())(
            input="TSLA",
            output="report",
            expected_output=_expected_search_output(),
        )
    )
    assert all(score["value"] == 0 for score in invalid)
    assert invalid[0]["comment"].startswith("Unparseable judge response:")

    class FailingJudge:
        async def ainvoke(self, _: str) -> Any:
            raise RuntimeError("Ollama unavailable")

    failed = asyncio.run(
        OllamaJudge(_config(), judge_factory=lambda **_: FailingJudge())(
            input="TSLA",
            output="report",
            expected_output=_expected_search_output(),
        )
    )
    assert all(score["value"] == 0 for score in failed)
    assert failed[0]["comment"] == "Judge error: Ollama unavailable"


def test_ollama_judge_contains_malformed_expected_output() -> None:
    """Missing search evidence records factual unavailability without crashing quality review."""
    class FakeJudge:
        async def ainvoke(self, _: str) -> Any:
            return SimpleNamespace(
                content="QUALITY_SCORE: 4\nQUALITY_COMMENT: Clear report."
            )

    result = asyncio.run(
        OllamaJudge(_config(), judge_factory=lambda **_: FakeJudge())(
            input="TSLA",
            output="report",
            expected_output={"name": "internet_search", "content": "not JSON"},
        )
    )

    assert result == [
        {"name": "report_quality", "value": 4, "comment": "Clear report."},
        {
            "name": "factual_agreement",
            "value": 0,
            "comment": "Factual agreement unavailable: expected search evidence is malformed.",
        },
    ]


def test_query_dataset_selection_excludes_non_root_observations() -> None:
    """Only root dataset inputs with a top-level query are eligible for this runner."""
    items = [
        SimpleNamespace(input={"query": "Analyze NVDA"}),
        SimpleNamespace(input={"messages": [{"role": "user", "content": "Analyze NVDA"}]}),
        SimpleNamespace(input=[{"role": "user", "content": "Analyze NVDA"}]),
        SimpleNamespace(input={"query": "   "}),
    ]

    assert _select_query_dataset_items(items) == [items[0]]


def test_prompt_evaluations_map_dataset_queries_and_shutdown_client() -> None:
    """Each named prompt gets a serial dataset experiment with two evaluators."""
    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, str]] = []
    reported_results: list[str] = []

    class FakeDataset:
        def __init__(self) -> None:
            self.items = [
                SimpleNamespace(input={"query": "Analyze TSLA"}),
                SimpleNamespace(input={"messages": []}),
            ]

        def run_experiment(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            return str(kwargs["name"])

    class FakeClient:
        def __init__(self) -> None:
            self.shutdown_called = False
            self.flush_count = 0

        def get_dataset(self, *, name: str) -> FakeDataset:
            assert name == "prompt-evaluation"
            return FakeDataset()

        def flush(self) -> None:
            self.flush_count += 1

        def shutdown(self) -> None:
            self.shutdown_called = True

    client = FakeClient()

    class FakeGraph:
        async def ainvoke(self, state: dict[str, Any]) -> dict[str, Any]:
            return {"messages": [SimpleNamespace(content=state["messages"][-1]["content"])]}

    def graph_factory(*, prompt_overrides: dict[str, str]) -> FakeGraph:
        prompts.append(prompt_overrides)
        return FakeGraph()

    class FakeJudge:
        async def ainvoke(self, _: str) -> Any:
            return SimpleNamespace(content="SCORE: 5\nCOMMENT: Good.")

    results = run_prompt_evaluations(
        _config(),
        langfuse_factory=lambda **_: client,
        graph_factory=graph_factory,
        judge_factory=lambda **_: FakeJudge(),
        result_reporter=reported_results.append,
    )

    assert results == [f"stock-analysis-summarizer-{name}" for name in PROMPT_VARIANTS]
    assert reported_results == results
    assert prompts == [{"summarizer": prompt} for prompt in PROMPT_VARIANTS.values()]
    assert len(calls) == 3
    for call in calls:
        assert call["max_concurrency"] == 1
        assert call["evaluators"][0] is response_length_evaluator
        assert len(call["evaluators"]) == 2
        variant = call["metadata"]["prompt_variant"]
        assert call["metadata"]["summarizer_prompt_sha256"] == hashlib.sha256(
            PROMPT_VARIANTS[variant].encode()
        ).hexdigest()
        item = SimpleNamespace(input={"query": "Analyze TSLA"}, expectedOutput="ignore me")
        assert asyncio.run(call["task"](item=item)) == (
            "Analyze the stock associated with this research focus and provide an investment "
            "recommendation: Analyze TSLA"
        )
    assert client.shutdown_called is True
    assert client.flush_count == len(PROMPT_VARIANTS)
