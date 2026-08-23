"""Compare summarizer prompt variants against a hosted Langfuse dataset."""

import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langchain_ollama import ChatOllama
from langfuse import get_client

from stock_analysis.orchestrator.research_orchestrator import (
    SUMMARIZER_SUBAGENT,
    create_stock_analysis_graph,
)
from stock_analysis.utils.config import Config, get_config

_BASE_SUMMARIZER_PROMPT = str(SUMMARIZER_SUBAGENT["system_prompt"])

PROMPT_VARIANTS: Mapping[str, str] = {
    "baseline": _BASE_SUMMARIZER_PROMPT,
    "evidence-citation": _BASE_SUMMARIZER_PROMPT
    + """

Evaluation emphasis: preserve every material claim and metric with the exact HTTP(S) URL
supplied by the analysts. Do not invent, alter, or omit available citations.""",
    "decision-clarity-balance": _BASE_SUMMARIZER_PROMPT
    + """

Evaluation emphasis: make the recommendation unambiguous, distinguish evidence from
uncertainty, and present comparable bull and bear cases.""",
}


def response_length_evaluator(*, output: Any, **_: Any) -> dict[str, Any]:
    """Record the deterministic character length of a delivered report."""
    character_count = len(str(output))
    return {
        "name": "response_length",
        "value": character_count,
        "comment": f"{character_count} characters.",
    }


def _message_content(response: Any) -> str:
    """Normalize a judge response to text for a stable score parser."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
        )
    return str(content)


class OllamaJudge:
    """Evaluate reports with an independently configured local Ollama model."""

    def __init__(self, config: Config, judge_factory: Callable[..., Any] = ChatOllama) -> None:
        if config.eval_judge_model is None:
            raise ValueError("EVAL_JUDGE_MODEL is required to run prompt evaluation.")
        self._judge_factory = judge_factory
        self._judge_kwargs = {
            "model": config.eval_judge_model,
            "base_url": config.ollama_base_url,
            "num_ctx": config.ollama_num_ctx,
            "temperature": 0,
        }

    async def __call__(
        self,
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        """Return quality and evidence-agreement scores using an isolated Ollama client."""
        evidence = _expected_evidence(expected_output)
        prompt = f"""Assess this stock-analysis response using the supplied historical search
evidence. The evidence is incomplete and not a canonical answer: do not treat claims absent
from it as false. Identify contradictions or unsupported overlaps only.

Quality scoring: a valid response must provide a substantive stock-analysis recommendation,
reasoning, and inline evidence. Score a refusal, generic fallback, or response without a
stock-analysis recommendation as 1 regardless of its safety language.

Factual-agreement scoring: score 5 only when multiple material claims overlap with and are
supported by the supplied evidence. Score a refusal, vague response, or a response with no
material factual claims as 1; it cannot earn a high agreement score merely by avoiding claims.

Original query: {input!r}

Historical search evidence:
{evidence or "Unavailable; assess report quality only."}

Response:
{output}

Return exactly:
QUALITY_SCORE: <integer 1-5>
QUALITY_COMMENT: <one concise sentence>
FACTUAL_AGREEMENT_SCORE: <integer 1-5>
FACTUAL_AGREEMENT_COMMENT: <one concise sentence>"""
        try:
            judge = self._judge_factory(**self._judge_kwargs)
            response = await judge.ainvoke(prompt)
            judgment = _message_content(response).strip()
            quality = _parse_judge_metric(judgment, "QUALITY")
            if quality is None:
                return _judge_failure_scores(f"Unparseable judge response: {judgment[:200]}")
            if evidence is None:
                return [
                    {
                        "name": "report_quality",
                        "value": quality[0],
                        "comment": quality[1],
                    },
                    {
                        "name": "factual_agreement",
                        "value": 0,
                        "comment": "Factual agreement unavailable: expected search evidence is malformed.",
                    },
                ]
            factual_agreement = _parse_judge_metric(judgment, "FACTUAL_AGREEMENT")
            if factual_agreement is None:
                return _judge_failure_scores(f"Unparseable judge response: {judgment[:200]}")
            return [
                {
                    "name": "report_quality",
                    "value": quality[0],
                    "comment": quality[1],
                },
                {
                    "name": "factual_agreement",
                    "value": factual_agreement[0],
                    "comment": factual_agreement[1],
                },
            ]
        except Exception as error:
            return _judge_failure_scores(f"Judge error: {error}")


def _expected_evidence(expected_output: Any) -> str | None:
    """Extract bounded source snippets from an expected internet-search result."""
    if not isinstance(expected_output, Mapping) or expected_output.get("name") != "internet_search":
        return None
    content = expected_output.get("content")
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None
    results = payload.get("results")
    if not isinstance(results, list):
        return None
    snippets: list[str] = []
    for result in results[:3]:
        if not isinstance(result, Mapping):
            continue
        title = result.get("title")
        url = result.get("url")
        excerpt = result.get("content")
        if all(isinstance(value, str) for value in (title, url, excerpt)):
            snippets.append(f"- {title} ({url}): {excerpt[:600]}")
    return "\n".join(snippets) if snippets else None


def _parse_judge_metric(judgment: str, name: str) -> tuple[int, str] | None:
    """Parse one fixed-format 1-5 score and its concise justification."""
    score_match = re.search(rf"\b{name}_SCORE\s*:\s*([1-5])\b", judgment, re.IGNORECASE)
    comment_match = re.search(rf"\b{name}_COMMENT\s*:\s*(.+)", judgment, re.IGNORECASE)
    if score_match is None or comment_match is None:
        return None
    return int(score_match.group(1)), comment_match.group(1).strip()[:500]


def _judge_failure_scores(comment: str) -> list[dict[str, Any]]:
    """Represent judge failures explicitly for both required LLM-derived metrics."""
    return [
        {"name": "report_quality", "value": 0, "comment": comment},
        {"name": "factual_agreement", "value": 0, "comment": comment},
    ]


def _dataset_item_query(item: Any) -> str | None:
    """Return the supported stock-analysis focus from a hosted dataset item."""
    input_data = getattr(item, "input", None)
    if not isinstance(input_data, Mapping):
        return None
    query = input_data.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    return query.strip()


def _select_query_dataset_items(items: list[Any]) -> list[Any]:
    """Keep only the dataset items whose top-level input is an analysis query."""
    return [item for item in items if _dataset_item_query(item) is not None]


async def _run_graph(graph: Any, query: str) -> str:
    """Run the fixed stock-analysis input wrapper and return its final report."""
    request = (
        "Analyze the stock associated with this research focus and provide an investment "
        f"recommendation: {query.strip()}"
    )
    result = await graph.ainvoke({"messages": [{"role": "user", "content": request}]})
    return _message_content(result["messages"][-1])


def run_prompt_evaluations(
    config: Config,
    *,
    langfuse_factory: Callable[..., Any] = get_client,
    graph_factory: Callable[..., Any] = create_stock_analysis_graph,
    judge_factory: Callable[..., Any] = ChatOllama,
    result_reporter: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Run serial experiments, optionally reporting each completed SDK result."""
    config.require_langfuse_evaluation_settings()
    assert config.langfuse_public_key is not None
    assert config.langfuse_secret_key is not None
    assert config.langfuse_base_url is not None
    assert config.langfuse_eval_dataset_name is not None

    client = langfuse_factory(public_key=config.langfuse_public_key)
    try:
        dataset = client.get_dataset(name=config.langfuse_eval_dataset_name)
        selected_items = _select_query_dataset_items(dataset.items)
        if not selected_items:
            raise ValueError(
                "The Langfuse dataset has no items with a non-empty top-level input.query."
            )
        if len(selected_items) != len(dataset.items):
            print(
                f"Using {len(selected_items)} query items; skipped "
                f"{len(dataset.items) - len(selected_items)} unsupported dataset items.",
                flush=True,
            )
            dataset.items = selected_items
        judge = OllamaJudge(config, judge_factory=judge_factory)
        results: list[Any] = []
        for variant_name, system_prompt in PROMPT_VARIANTS.items():
            print(f"Starting experiment: {variant_name}", flush=True)
            graph = graph_factory(prompt_overrides={"summarizer": system_prompt})

            async def task(*, item: Any, run_graph: Any = graph, **_: Any) -> str:
                query = _dataset_item_query(item)
                if query is None:
                    raise RuntimeError("Experiment received an item without input.query.")
                return await _run_graph(run_graph, query)

            experiment_result = dataset.run_experiment(
                name=f"stock-analysis-summarizer-{variant_name}",
                description=f"Summarizer prompt variant: {variant_name}.",
                task=task,
                evaluators=[response_length_evaluator, judge],
                max_concurrency=1,
                metadata={
                    "prompt_variant": variant_name,
                    "summarizer_prompt_sha256": hashlib.sha256(
                        system_prompt.encode()
                    ).hexdigest(),
                },
            )
            results.append(experiment_result)
            client.flush()
            if result_reporter is not None:
                result_reporter(experiment_result)
        return results
    finally:
        client.shutdown()


def main() -> None:
    """Execute the hosted-dataset prompt comparison."""
    run_prompt_evaluations(
        get_config(),
        result_reporter=lambda result: print(
            result.format(include_item_results=True),
            flush=True,
        ),
    )


if __name__ == "__main__":
    main()
