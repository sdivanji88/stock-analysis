"""Tests for deterministic stock-analysis workflow routing."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage

from stock_analysis.models import Source
from stock_analysis.orchestrator.research_orchestrator import (
    EDITOR_SUBAGENT,
    FUNDAMENTAL_ANALYST_SUBAGENT,
    RISK_ANALYST_SUBAGENT,
    SUMMARIZER_SUBAGENT,
    TECHNICAL_ANALYST_SUBAGENT,
    _bare_ticker,
    _has_inline_http_url,
    _has_standalone_recommendation,
    create_stock_analysis_graph,
    get_sec_filings,
)
from stock_analysis.tools.analyze_financial_statement import FilingRetrievalResult

AgentOutput = str | Exception


class FakeStructuredModel:
    """Return the extraction result chosen by the test."""

    def __init__(self, extraction: dict[str, Any]) -> None:
        self.extraction = extraction

    async def ainvoke(self, _: list[Any]) -> dict[str, Any]:
        return self.extraction


class FakeModel:
    """Expose only the bounded structured-output API used by the graph."""

    def __init__(self, extraction: dict[str, Any]) -> None:
        self.extraction = extraction

    def with_structured_output(self, _: type[Any]) -> FakeStructuredModel:
        return FakeStructuredModel(self.extraction)


class FailingStructuredOutputModel:
    """Fail when a deterministic route incorrectly invokes structured extraction."""

    def with_structured_output(self, _: type[Any]) -> Any:
        raise AssertionError("structured extraction should not be called")


class FakeAgent:
    """Return canned stage output and retain each invoked task."""

    def __init__(
        self,
        name: str,
        calls: list[tuple[str, str]],
        outputs: dict[str, AgentOutput | list[AgentOutput]],
    ) -> None:
        self.name = name
        self.calls = calls
        self.outputs = outputs
        self.output_indices: dict[str, int] = {}

    async def ainvoke(self, state: dict[str, list[Any]]) -> dict[str, list[AIMessage]]:
        task = str(state["messages"][-1].content)
        self.calls.append((self.name, task))
        output = self.outputs[self.name]
        if isinstance(output, list):
            index = self.output_indices.get(self.name, 0)
            self.output_indices[self.name] = index + 1
            output = output[index]
        if isinstance(output, Exception):
            raise output
        return {"messages": [AIMessage(content=output)]}


VALID_REPORT = """# Tesla (TSLA) - Investment Analysis

## Executive Summary
Tesla's valuation reflects growth expectations, while execution and demand trends require
continued monitoring. The combined evidence supports a cautiously constructive position
(https://www.sec.gov/Archives/edgar/data/1318605/).

**RECOMMENDATION: STRONG BUY**

## Investment Thesis
The company retains differentiated manufacturing scale and energy-storage growth. Investors
should balance those opportunities against competitive pricing pressure and volatility.
"""


def _workflow_outputs(report: str = VALID_REPORT) -> dict[str, AgentOutput | list[AgentOutput]]:
    return {
        "fundamental-analyst": "fundamental evidence",
        "technical-analyst": "technical evidence",
        "risk-analyst": "risk evidence",
        "summarizer": report,
        "editor": "**Status**: ✅ APPROVED",
    }


def _create_graph(
    calls: list[tuple[str, str]], outputs: dict[str, AgentOutput | list[AgentOutput]]
) -> Any:
    def agent_factory(definition: dict[str, Any], _: FakeModel) -> FakeAgent:
        return FakeAgent(definition["name"], calls, outputs)

    return create_stock_analysis_graph(
        model=FailingStructuredOutputModel(),
        agent_factory=agent_factory,
        enable_tracing=False,
    )


def _run_request(graph: Any, request: str) -> dict[str, Any]:
    return asyncio.run(
        graph.ainvoke(
            {"messages": [{"role": "user", "content": request}]}
        )
    )


def _run(graph: Any) -> dict[str, Any]:
    return _run_request(graph, "Should I invest in Tesla (TSLA)?")


def test_production_constructor_creates_exactly_five_named_langchain_agents() -> None:
    """The production path creates only the five leaf specialists via LangChain."""
    model = object()
    created: list[dict[str, Any]] = []
    expected_specialists = (
        (
            "fundamental-analyst",
            ("get_stock_fundamentals", "internet_search"),
            FUNDAMENTAL_ANALYST_SUBAGENT,
        ),
        (
            "technical-analyst",
            ("get_sec_filings", "internet_search"),
            TECHNICAL_ANALYST_SUBAGENT,
        ),
        ("risk-analyst", ("internet_search",), RISK_ANALYST_SUBAGENT),
        ("summarizer", (), SUMMARIZER_SUBAGENT),
        ("editor", (), EDITOR_SUBAGENT),
    )

    def create_agent_stub(**kwargs: Any) -> object:
        created.append(kwargs)
        return object()

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.create_agent",
        side_effect=create_agent_stub,
    ):
        create_stock_analysis_graph(model=model, enable_tracing=False)

    assert len(created) == len(expected_specialists) == 5
    for captured, (name, expected_tool_names, definition) in zip(
        created, expected_specialists, strict=True
    ):
        assert set(captured) == {"model", "system_prompt", "tools", "name"}
        assert captured["name"] == name
        assert captured["model"] is model
        assert captured["system_prompt"] is definition["system_prompt"]
        assert captured["tools"] is definition["tools"]
        assert [tool.__name__ for tool in captured["tools"]] == [
            *expected_tool_names
        ]
        assert "task" not in expected_tool_names


def test_injected_agent_factory_receives_each_specialist_definition() -> None:
    """Tests retain the seam used to supply controlled specialist agents."""
    model = FakeModel({})
    captured: list[tuple[dict[str, Any], FakeModel]] = []

    def agent_factory(definition: dict[str, Any], supplied_model: FakeModel) -> object:
        captured.append((definition, supplied_model))
        return object()

    create_stock_analysis_graph(
        model=model, agent_factory=agent_factory, enable_tracing=False
    )

    assert [definition["name"] for definition, _ in captured] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
        "editor",
    ]
    assert all(supplied_model is model for _, supplied_model in captured)


def test_prompt_override_changes_only_the_named_agent_without_global_mutation() -> None:
    """Prompt experiments receive copied definitions and preserve specialist tools."""
    model = FakeModel({})
    captured: list[dict[str, Any]] = []

    def agent_factory(definition: dict[str, Any], _: FakeModel) -> object:
        captured.append(definition)
        return object()

    create_stock_analysis_graph(
        model=model,
        agent_factory=agent_factory,
        enable_tracing=False,
        prompt_overrides={"summarizer": "Experiment summarizer prompt"},
    )

    by_name = {definition["name"]: definition for definition in captured}
    assert by_name["summarizer"]["system_prompt"] == "Experiment summarizer prompt"
    assert by_name["summarizer"]["tools"] == []
    assert by_name["fundamental-analyst"]["system_prompt"] == FUNDAMENTAL_ANALYST_SUBAGENT[
        "system_prompt"
    ]
    assert SUMMARIZER_SUBAGENT["system_prompt"] != "Experiment summarizer prompt"


def test_prompt_override_rejects_unknown_agent_name() -> None:
    """Misspelled experiment targets fail before any graph construction occurs."""
    with pytest.raises(ValueError, match="Unknown prompt override agent name\\(s\\): writer"):
        create_stock_analysis_graph(
            model=FakeModel({}),
            agent_factory=lambda *_: object(),
            enable_tracing=False,
            prompt_overrides={"writer": "Not a valid agent"},
        )


@pytest.mark.parametrize(
    "definition",
    [
        FUNDAMENTAL_ANALYST_SUBAGENT,
        TECHNICAL_ANALYST_SUBAGENT,
        RISK_ANALYST_SUBAGENT,
    ],
)
def test_research_agent_citation_examples_use_http_urls(definition: dict[str, Any]) -> None:
    """Prompt examples match the HTTP(S) evidence required for report delivery."""
    assert "https://" in definition["system_prompt"]


def test_valid_happy_report_with_strong_recommendation_appends_sources() -> None:
    """A substantive standalone strong recommendation permits source delivery."""
    calls: list[tuple[str, str]] = []
    started: list[tuple[str, str]] = []
    graph = _create_graph(calls, _workflow_outputs())

    with (
        patch(
            "stock_analysis.orchestrator.research_orchestrator.start_new_analysis",
            side_effect=lambda company, ticker: started.append((company, ticker)),
        ),
        patch(
            "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources",
            return_value="## Sources Used in Analysis\n\n1. [Source](https://example.com)",
        ) as sources,
    ):
        result = _run(graph)

    assert started == [("Tesla", "TSLA")]
    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
        "editor",
    ]
    assert "fundamental evidence" in calls[3][1]
    assert "technical evidence" in calls[3][1]
    assert "risk evidence" in calls[3][1]
    sources.assert_called_once_with()
    final_response = str(result["messages"][-1].content)
    assert final_response == (
        f"{VALID_REPORT}\n\n---\n\n"
        "## Sources Used in Analysis\n\n1. [Source](https://example.com)"
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("**Recommendation:** **BUY**", True),
        ("## **Recommendation:** **STRONG SELL**", True),
        ("The recommendation is BUY because growth is improving.", False),
    ],
)
def test_standalone_recommendation_allows_independent_markdown(line: str, expected: bool) -> None:
    """Markdown decoration may be independent, but recommendation prose is not a line."""
    assert _has_standalone_recommendation(line) is expected


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ("Evidence: https://example.com", True),
        ("[SEC filing](HTTPS://www.sec.gov/Archives/edgar/data/1?form=10-K#filing)", True),
        ("Evidence: http://localhost:2024/path?request=1", True),
        ("Evidence: https://example.com.", True),
        ("Evidence: (https://example.com).", True),
        ("Evidence: example.com/report", False),
        ("Evidence: ftp://example.com/report", False),
        ("Evidence: https:///report", False),
        ("Evidence: https://?report=1", False),
        ("Evidence: https://example.com:0", False),
        ("Evidence: https://example.com:", False),
        ("Evidence: https://example.com:99999", False),
        ("Evidence: https://example.com:bad", False),
        ("Evidence: https://example..com/report", False),
    ],
)
def test_inline_http_url_requires_scheme_and_host(report: str, expected: bool) -> None:
    """Only HTTP(S) URLs with hosts satisfy the inline-evidence delivery requirement."""
    assert _has_inline_http_url(report) is expected


def test_valid_refinement_delivers_sources_without_a_second_editor_pass() -> None:
    """One explicit refinement is followed directly by source delivery."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["editor"] = (
        "**Status**: 🔄 NEEDS REFINEMENT\n\n"
        "The report is otherwise **approved** after the cited risk section is expanded."
    )
    outputs["summarizer"] = [
        VALID_REPORT,
        VALID_REPORT.replace("Executive Summary", "Executive Summary (Refined)"),
    ]
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources",
        return_value="## Sources Used in Analysis",
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
        "editor",
        "summarizer",
    ]
    sources.assert_called_once_with()
    assert "Executive Summary (Refined)" in result["messages"][-1].content
    assert "## Sources Used in Analysis" in result["messages"][-1].content


def test_invalid_refinement_never_retrieves_sources() -> None:
    """Refined reports must pass the same delivery gate as initial reports."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["editor"] = "**Status**: 🔄 NEEDS REFINEMENT"
    outputs["summarizer"] = [
        VALID_REPORT,
        "The evidence supports a BUY recommendation, but no standalone recommendation line.",
    ]
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
        "editor",
        "summarizer",
    ]
    sources.assert_not_called()
    assert result["messages"][-1].content.startswith("I couldn't complete")


def test_report_without_inline_url_stops_before_editor_or_source_retrieval() -> None:
    """An otherwise valid report without inline evidence never reaches editorial review."""
    calls: list[tuple[str, str]] = []
    report_without_url = VALID_REPORT.replace(
        "(https://www.sec.gov/Archives/edgar/data/1318605/)", ""
    )
    graph = _create_graph(calls, _workflow_outputs(report_without_url))

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
    ]
    sources.assert_not_called()
    assert result["messages"][-1].content.startswith("I couldn't complete")


@pytest.mark.parametrize(
    "feedback",
    [
        "**Status**: ✅ APPROVED\n**Status**: 🔄 NEEDS REFINEMENT",
        "**Status**: ✅ APPROVED\n**Status**: APPROVED",
        "**Status**: ",
        "**Status** ✅ APPROVED",
        "Please provide a task or question.",
        "**Status**: PENDING REVIEW",
    ],
)
def test_ambiguous_or_invalid_editor_status_fails_without_sources(feedback: str) -> None:
    """Only one recognized, nonblank Status field permits workflow continuation."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["editor"] = feedback
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
        "editor",
    ]
    sources.assert_not_called()
    assert result["messages"][-1].content.startswith("I couldn't complete")


def test_approved_status_ignores_incidental_refinement_prose() -> None:
    """Only the anchored Status field determines approved-report routing."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["editor"] = (
        "**Status**: ✅ APPROVED\n\n"
        "No changes are needed; do not interpret this prose as needs refinement."
    )
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources",
        return_value="## Sources Used in Analysis",
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls][-2:] == ["summarizer", "editor"]
    sources.assert_called_once_with()
    assert "## Sources Used in Analysis" in result["messages"][-1].content


def test_generic_task_fallback_stops_at_its_stage_without_sources() -> None:
    """A normalized generic fallback never reaches the next analysis stage."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["fundamental-analyst"] = " \n Please provide a task or question for analysis. "
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == ["fundamental-analyst"]
    sources.assert_not_called()
    assert result["messages"][-1].content == (
        "I couldn't complete this stock analysis safely. Please try again shortly."
    )


def test_heading_only_stage_output_stops_at_its_stage_without_sources() -> None:
    """A truncated heading cannot reach synthesis or source delivery."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["technical-analyst"] = "**TECHNICAL**"
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == ["fundamental-analyst", "technical-analyst"]
    sources.assert_not_called()
    assert result["messages"][-1].content.startswith("I couldn't complete")


def test_stage_exception_is_safe_and_stops_downstream_workflow() -> None:
    """Provider errors are logged internally and never exposed to the user."""
    calls: list[tuple[str, str]] = []
    outputs = _workflow_outputs()
    outputs["technical-analyst"] = RuntimeError("provider secret")
    graph = _create_graph(calls, outputs)

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == ["fundamental-analyst", "technical-analyst"]
    sources.assert_not_called()
    assert "provider secret" not in result["messages"][-1].content
    assert result["messages"][-1].content.startswith("I couldn't complete")


@pytest.mark.parametrize(
    "report",
    [
        "",
        "Please provide a task or question to continue.",
        "The evidence supports a BUY recommendation, but this report has no standalone "
        "recommendation line and contains enough additional prose to be substantive only "
        "in length rather than in the required explicit format for final delivery.",
    ],
)
def test_invalid_report_never_retrieves_sources(report: str) -> None:
    """Empty, fallback, and inline-only recommendations fail before editorial review."""
    calls: list[tuple[str, str]] = []
    graph = _create_graph(calls, _workflow_outputs(report))

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources"
    ) as sources:
        result = _run(graph)

    assert [name for name, _ in calls] == [
        "fundamental-analyst",
        "technical-analyst",
        "risk-analyst",
        "summarizer",
    ]
    sources.assert_not_called()
    assert result["messages"][-1].content.startswith("I couldn't complete")


def test_invalid_request_stops_before_source_or_research_calls() -> None:
    """Non-stock input returns the extractor response without starting a session."""
    calls: list[tuple[str, str]] = []

    def agent_factory(definition: dict[str, Any], _: FakeModel) -> FakeAgent:
        return FakeAgent(definition["name"], calls, _workflow_outputs())

    graph = create_stock_analysis_graph(
        model=FakeModel(
            {
                "is_stock_request": False,
                "invalid_response": "Please ask about a publicly traded company.",
            }
        ),
        agent_factory=agent_factory,
        enable_tracing=False,
    )

    with (
        patch("stock_analysis.orchestrator.research_orchestrator.start_new_analysis") as start,
        patch("stock_analysis.orchestrator.research_orchestrator.get_analysis_sources") as sources,
    ):
        result = asyncio.run(
            graph.ainvoke({"messages": [{"role": "user", "content": "What is the weather?"}]})
        )

    assert calls == []
    start.assert_not_called()
    sources.assert_not_called()
    assert result["messages"][-1].content == "Please ask about a publicly traded company."


def test_bare_ticker_report_bypasses_structured_extraction() -> None:
    """A single bare ticker with investment intent starts the deterministic workflow."""
    calls: list[tuple[str, str]] = []

    def agent_factory(definition: dict[str, Any], _: Any) -> FakeAgent:
        return FakeAgent(definition["name"], calls, _workflow_outputs())

    graph = create_stock_analysis_graph(
        model=FailingStructuredOutputModel(),
        agent_factory=agent_factory,
        enable_tracing=False,
    )
    started: list[tuple[str, str]] = []

    with (
        patch(
            "stock_analysis.orchestrator.research_orchestrator.start_new_analysis",
            side_effect=lambda company, ticker: started.append((company, ticker)),
        ),
        patch(
            "stock_analysis.orchestrator.research_orchestrator.get_analysis_sources",
            return_value="## Sources Used in Analysis",
        ),
    ):
        _run_request(graph, "Generate me a report on TSLA to make an investment decision")

    assert started == [("TSLA", "TSLA")]
    assert "TSLA (TSLA)" in calls[0][1]


@pytest.mark.parametrize(
    "user_request",
    [
        "What is the weather in Paris (P)?",
        "Where is ACME headquartered?",
        "Generate a stock analysis for Q1",
        "Read the annual report for TSLA.",
    ],
)
def test_noneligible_ticker_requests_use_structured_extraction(user_request: str) -> None:
    """Unqualified uppercase text never starts an investment-analysis session."""
    calls: list[tuple[str, str]] = []

    def agent_factory(definition: dict[str, Any], _: FakeModel) -> FakeAgent:
        return FakeAgent(definition["name"], calls, _workflow_outputs())

    graph = create_stock_analysis_graph(
        model=FakeModel(
            {
                "is_stock_request": False,
                "invalid_response": "Please ask about a publicly traded company.",
            }
        ),
        agent_factory=agent_factory,
        enable_tracing=False,
    )

    with (
        patch("stock_analysis.orchestrator.research_orchestrator.start_new_analysis") as start,
        patch("stock_analysis.orchestrator.research_orchestrator.get_analysis_sources") as sources,
    ):
        result = _run_request(graph, user_request)

    assert calls == []
    start.assert_not_called()
    sources.assert_not_called()
    assert result["messages"][-1].content == "Please ask about a publicly traded company."


@pytest.mark.parametrize(
    "user_request",
    [
        "Generate a stock analysis for TSLA_2025",
        "Generate a stock analysis for XTSLAX",
    ],
)
def test_bare_ticker_rejects_alphanumeric_or_underscore_substrings(user_request: str) -> None:
    """Only standalone uppercase-letter tokens qualify as deterministic bare tickers."""
    assert _bare_ticker(user_request) is None


def test_sec_filing_display_includes_authoritative_provenance_and_partial_failure() -> None:
    """Tool output exposes selected SEC metadata and contained content failures."""
    source = Source(
        title="AAPL 10-Q filed 2025-02-01",
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019325000045/aapl.htm",
        source_type="sec_filing",
        form="10-Q",
        filed_date="2025-02-01",
        period_end="2024-12-28",
        cik="320193",
        accession_number="0000320193-25-000045",
        primary_document="aapl.htm",
        summary="=== Management Discussion ===\nBounded digest",
    )
    retrieval = FilingRetrievalResult(
        sources=[source], failures=["Content unavailable for https://www.sec.gov/example.htm."]
    )

    with patch(
        "stock_analysis.orchestrator.research_orchestrator.filing_tool_instance.get_recent_filings",
        new=AsyncMock(return_value=retrieval),
    ):
        output = asyncio.run(get_sec_filings("AAPL"))

    for field in ("Form", "Filed", "Period end", "CIK", "Accession", "Primary document"):
        assert f"**{field}**" in output
    assert "Retrieval notes" in output
    assert source.url in output


def test_sec_filing_display_reports_metadata_failure_without_sources() -> None:
    """No official metadata result is explicit and does not register a substitute source."""
    retrieval = FilingRetrievalResult(
        failures=["Official SEC metadata could not be retrieved."]
    )

    with (
        patch(
            "stock_analysis.orchestrator.research_orchestrator.filing_tool_instance.get_recent_filings",
            new=AsyncMock(return_value=retrieval),
        ),
        patch(
            "stock_analysis.orchestrator.research_orchestrator.source_tracker.register_sources"
        ) as register_sources,
    ):
        output = asyncio.run(get_sec_filings("AAPL"))

    register_sources.assert_not_called()
    assert output == (
        "## SEC Filings for AAPL\n\nNo results. "
        "Official SEC metadata could not be retrieved."
    )
