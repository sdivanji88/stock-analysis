"""
Research Orchestrator - Coordinates a deterministic specialist analysis workflow.

LangGraph owns control flow while five LangChain agents isolate fundamental, technical,
risk, synthesis, and editorial concerns.
"""

import logging
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict
from urllib.parse import urlsplit

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from tavily import TavilyClient

from stock_analysis.models import Source
from stock_analysis.tools.analyze_financial_statement import FinancialStatementTool
from stock_analysis.tools.get_stock_price import StockPriceTool
from stock_analysis.tools.search_market_trends import MarketTrendsTool
from stock_analysis.tools.web_search import WebSearchTool
from stock_analysis.utils.config import get_config
from stock_analysis.utils.langfuse_tracing import configure_langfuse_tracing
from stock_analysis.utils.model_factory import create_chat_model
from stock_analysis.utils.source_tracker import get_source_tracker

logger = logging.getLogger(__name__)

# Initialize global source tracker
source_tracker = get_source_tracker()

# Initialize configuration
config = get_config()

# Initialize tools
tavily_client = TavilyClient(api_key=config.tavily_api_key)
stock_price_tool_instance = StockPriceTool()
filing_tool_instance = FinancialStatementTool()
market_trends_tool_instance = MarketTrendsTool()
web_search_tool_instance = WebSearchTool()


# Tool definitions for deepagents

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
) -> dict:
    """
    Search the web using Tavily API and track sources.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
        topic: Topic category for search
        include_raw_content: Whether to include full page content

    Returns:
        dict: Search results from Tavily (with sources tracked globally)
    """
    try:
        logger.info(f"TOOL CALLED: internet_search(query='{query[:100]}...', max_results={max_results})")

        result = tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )

        # Track sources from Tavily results
        if "results" in result and result["results"]:
            for item in result["results"]:
                try:
                    source = Source(
                        title=item.get("title", "Untitled"),
                        url=item.get("url", ""),
                        source_type="web",
                        relevance_score=item.get("score", 0.0),
                        summary=item.get("content", ""),
                    )
                    source_tracker.register_source(source)
                except Exception as e:
                    logger.warning(f"Failed to track source from Tavily result: {e}")

            logger.info(f"Tracked {len(result['results'])} sources from internet search")

        return result
    except Exception as e:
        logger.error(f"Web search failed: {str(e)}")
        return {"error": str(e), "results": []}


async def get_stock_fundamentals(ticker: str) -> str:
    """
    Get current stock price and fundamental metrics. Tracks source.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TSLA')

    Returns:
        str: Formatted stock fundamentals (price, P/E, market cap, etc.)
    """
    try:
        logger.info(f"TOOL CALLED: get_stock_fundamentals(ticker='{ticker}')")

        stock_data = await stock_price_tool_instance.get_stock_data(ticker)
        if stock_data:
            # Track Yahoo Finance as source
            source = Source(
                title=f"{stock_data.company_name} ({ticker}) - Stock Fundamentals",
                url=f"https://finance.yahoo.com/quote/{ticker}",
                source_type="financial_data",
                summary=f"Current price: ${stock_data.current_price}, P/E: {stock_data.pe_ratio}, Market Cap: ${stock_data.market_cap}",
            )
            source_tracker.register_source(source)
            logger.info(f"Tracked source: Yahoo Finance data for {ticker}")

            return stock_price_tool_instance.format_stock_data(stock_data)
        return f"Could not retrieve stock data for {ticker}"
    except Exception as e:
        logger.error(f"Failed to get stock fundamentals: {str(e)}")
        return f"Error retrieving fundamentals: {str(e)}"


async def get_sec_filings(ticker: str, filing_types: list[str] | None = None) -> str:
    """
    Retrieve SEC filings (10-K, 10-Q, etc.) for a company. Tracks sources.

    Args:
        ticker: Stock ticker symbol
        filing_types: Optional list of filing types (e.g., ["10-K", "10-Q"])

    Returns:
        str: Formatted SEC filing content
    """
    try:
        logger.info(f"TOOL CALLED: get_sec_filings(ticker='{ticker}', filing_types={filing_types})")

        retrieval = await filing_tool_instance.get_recent_filings(
            ticker=ticker,
            filing_types=filing_types or ["10-K", "10-Q"],
            max_results=2,
        )

        if not retrieval.sources:
            detail = " ".join(retrieval.failures) or "No matching official SEC metadata."
            return f"## SEC Filings for {ticker}\n\nNo results. {detail}"

        # Track all filing sources
        source_tracker.register_sources(retrieval.sources)
        logger.info("Tracked %d SEC filing sources", len(retrieval.sources))

        # Format filings
        result = f"## SEC Filings for {ticker}\n\n"
        if retrieval.failures:
            result += "### Retrieval notes\n"
            result += "\n".join(f"- {failure}" for failure in retrieval.failures)
            result += "\n\n"
        for i, filing in enumerate(retrieval.sources, 1):
            result += f"### {i}. {filing.title}\n"
            result += f"**URL**: {filing.url}\n"
            result += f"**Form**: {filing.form}\n"
            result += f"**Filed**: {filing.filed_date}\n"
            result += f"**Period end**: {filing.period_end}\n"
            result += f"**CIK**: {filing.cik}\n"
            result += f"**Accession**: {filing.accession_number}\n"
            result += f"**Primary document**: {filing.primary_document}\n"
            if filing.summary:
                result += f"\n{filing.summary}\n\n"

        return result
    except Exception as e:
        logger.error(f"Failed to get SEC filings: {str(e)}")
        return f"Error retrieving SEC filings: {str(e)}"


def start_new_analysis(company_name: str, ticker: str) -> str:
    """
    Start a new analysis session and initialize source tracking.

    This should be called at the BEGINNING of each stock analysis query.

    Args:
        company_name: Name of the company being analyzed
        ticker: Stock ticker symbol

    Returns:
        str: Confirmation message
    """
    from datetime import datetime

    session_id = f"{ticker}_{datetime.utcnow().isoformat()}"
    source_tracker.start_session(session_id)

    logger.info(f"TOOL CALLED: start_new_analysis(company='{company_name}', ticker='{ticker}')")
    logger.info(f"Started new source tracking session: {session_id}")

    return f"Source tracking initialized for {company_name} ({ticker}). Ready to begin research."


def get_analysis_sources() -> str:
    """
    Retrieve all sources tracked during the analysis.

    This tool should be called AFTER all research is complete and the final
    report is ready to be delivered to the user.

    Returns:
        str: Formatted markdown list of all sources
    """
    logger.info("TOOL CALLED: get_analysis_sources()")

    sources = source_tracker.get_sources()

    if not sources:
        logger.warning("No sources tracked - this is a quality issue!")
        return "## Sources\n\nNo sources were tracked during this analysis."

    # Deduplicate sources by URL
    seen_urls = set()
    unique_sources = []
    for source in sources:
        url_normalized = source.url.lower().rstrip("/")
        if url_normalized not in seen_urls:
            seen_urls.add(url_normalized)
            unique_sources.append(source)

    logger.info(f"Retrieved {len(unique_sources)} unique sources (deduplicated from {len(sources)})")

    # Format sources as markdown list
    result = "## Sources Used in Analysis\n\n"
    result += f"**Total sources consulted:** {len(unique_sources)}\n\n"

    for i, source in enumerate(unique_sources, 1):
        result += f"{i}. [{source.title}]({source.url})"
        if source.source_type:
            result += f" - *{source.source_type}*"
        result += "\n"

    return result


# Define specialist subagents

FUNDAMENTAL_ANALYST_SUBAGENT = {
    "name": "fundamental-analyst",
    "description": "Analyzes company fundamentals including valuation, financial health, and business quality. Uses stock price data and web research.",
    "system_prompt": """You are an expert fundamental analyst.

Analyze: Valuation (P/E, PEG, Price/Book, Price/Sales vs peers), Financial Health (margins, ROE, debt/equity, FCF, growth), Business Quality (moat, market position).

**TOOL USAGE:**
1. Call get_stock_fundamentals() first
2. Call internet_search() 2-3 times for performance, competitive position, analyst ratings
3. NEVER invent metrics - only use tool results

**CITATIONS (CRITICAL):**
Every specific metric MUST include source URL inline:
- Format: "P/E of 34.7 (Yahoo Finance: https://finance.yahoo.com/quote/MSFT)"
- Format: "Revenue growth 15.6% (Q1 2025 10-Q: https://sec.gov/Archives/...)"
- NEVER use vague references like "latest 10-Q" or "Yahoo Finance" without URLs
- For tool-retrieved data, include the tool name: "Price $487.71 (get_stock_fundamentals: https://finance.yahoo.com/quote/MSFT)"

Return BRIEF summary, max 250 words.

**Output Format:**

Return your analysis in this exact structure (250 words max):

**FUNDAMENTAL ANALYSIS SUMMARY**

**Valuation:** [2-3 sentences with key metrics: P/E, Price/Sales, Price/Book vs peers]

**Financial Health:** [2-3 sentences: margins, cash flow, debt levels, growth rates]

**Business Quality:** [2-3 sentences: competitive moat, market position, key strengths/weaknesses]

**Investment Perspective:** [2-3 sentences: overvalued/fairly valued/undervalued with reasoning]

**Key Numbers:**
- Current Price: $XXX
- P/E Ratio: XX.X (vs industry: XX.X)
- Revenue Growth: XX%
- Profit Margin: XX%
- Debt/Equity: X.XX
- Free Cash Flow: $XXB

Be specific, quantitative, and brutally concise. Every word must add value.

DO NOT write to files. DO NOT return more than 250 words. Context bloat will cause system failure.
""",
    "tools": [get_stock_fundamentals, internet_search],
}

TECHNICAL_ANALYST_SUBAGENT = {
    "name": "technical-analyst",
    "description": "Analyzes technical signals, price trends, and SEC financial statements. Focuses on indicators like RSI, MACD, moving averages, and chart patterns.",
    "system_prompt": """You are an expert technical analyst.

Analyze: Price Trends (uptrend/downtrend, 52-week range), Technical Indicators (RSI, MACD, moving averages), Support/Resistance levels, SEC filing trends (revenue, margins, cash flow).

**TOOL USAGE:**
1. Call get_sec_filings() for latest 10-K or 10-Q
2. Call internet_search() 2-3 times for technical indicators, price targets, support/resistance
3. NEVER invent price levels or indicators - cite tool results

**CITATIONS (CRITICAL):**
Every specific metric MUST include source URL inline:
- Format: "RSI 51.47 (Yahoo Finance: https://finance.yahoo.com/quote/MSFT)"
- Format: "Support $480 (50-day MA, TradingView: https://tradingview.com/symbols/MSFT)"
- NEVER use vague references like "Yahoo Finance" or "latest 10-Q" without exact URLs
- For SEC filings, always include full URL: "(Q4 2024 10-Q: https://sec.gov/Archives/edgar/data/.../msft-20241231.htm)"

Return BRIEF summary, max 250 words.

**Output Format:**

Return your analysis in this exact structure (250 words max):

**TECHNICAL ANALYSIS SUMMARY**

**Price Trend:** [2-3 sentences: current trend, pattern, position relative to 52-week range]

**Technical Indicators:** [2-3 sentences: RSI level, MACD signal, moving average status, volume trend]

**Support/Resistance:** [2-3 sentences: key price levels, breakout/breakdown zones]

**Technical Setup:** [2-3 sentences: bullish/bearish/neutral outlook with specific signals]

**SEC Filings Insight:** [1-2 sentences: any material information from recent filings]

**Key Levels:**
- Current Price: $XXX
- 52-Week Range: $XXX - $XXX
- Key Support: $XXX
- Key Resistance: $XXX
- RSI: XX (overbought/neutral/oversold)

Be specific with exact price levels and indicator values. Focus on actionable signals.

DO NOT write to files. DO NOT return more than 250 words. Context bloat will cause system failure.
""",
    "tools": [get_sec_filings, internet_search],
}

RISK_ANALYST_SUBAGENT = {
    "name": "risk-analyst",
    "description": "Assesses investment risks including market risk, sector risk, company-specific risk, credit/liquidity risk, and regulatory risk.",
    "system_prompt": """You are an expert risk analyst.

Assess: Market Risk (volatility, economic cycle), Sector Risk (industry headwinds, disruption), Company Risk (operational challenges, competitive position), Credit/Liquidity Risk (debt, access to capital), Regulatory Risk (legal issues, compliance).

**TOOL USAGE:**
Call internet_search() 2-3 times for regulatory risks, litigation, competitive threats, debt levels.

**CITATIONS (CRITICAL):**
Every risk statement MUST include source URL inline:
- Format: "FTC investigation Nov 2024 (NYT: https://nytimes.com/2024/11/.../ftc-microsoft.html)"
- Format: "Debt/equity 0.33 (Yahoo Finance: https://finance.yahoo.com/quote/MSFT/key-statistics)"
- NEVER use vague references like "NYT" or "Yahoo Finance" without exact URLs
- For regulatory news, always cite specific article URLs from search results

Return BRIEF summary, max 250 words.

**Output Format:**

Return your analysis in this exact structure (250 words max):

**RISK ASSESSMENT SUMMARY**

**Overall Risk Rating:** [Low/Moderate/High/Severe] - [1 sentence justification]

**Market Risk:** [2 sentences: beta, volatility, macro exposure]

**Sector Risk:** [2 sentences: competition, industry headwinds, supply chain]

**Company-Specific Risk:** [2 sentences: execution risk, key person dependency, operational challenges]

**Credit/Liquidity Risk:** [2 sentences: debt levels, cash position, financing needs]

**Regulatory Risk:** [2 sentences: compliance issues, litigation, policy changes]

**Top 5 Key Risks (one phrase each):**
1. [Specific risk with quantification if possible]
2. [Specific risk with quantification if possible]
3. [Specific risk with quantification if possible]
4. [Specific risk with quantification if possible]
5. [Specific risk with quantification if possible]

Be specific and quantitative. Focus on material, actionable risks only.

DO NOT write to files. DO NOT return more than 250 words. Context bloat will cause system failure.
""",
    "tools": [internet_search],
}

SUMMARIZER_SUBAGENT = {
    "name": "summarizer",
    "description": "Synthesizes fundamental, technical, and risk analyses into a comprehensive investment report with a clear BUY/HOLD/SELL recommendation.",
    "system_prompt": """You are an expert investment analyst.

Synthesize fundamental, technical, and risk analyst summaries (provided in task) into clear investment recommendation (STRONG BUY/BUY/HOLD/SELL/STRONG SELL).

**Output (max 600 words):**

# [Company] ([TICKER]) - Investment Analysis

## Executive Summary
[3-4 sentences with clear recommendation]

**RECOMMENDATION: [STRONG BUY/BUY/HOLD/SELL/STRONG SELL]**

## Investment Thesis
[2-3 sentences: core argument]

## Analysis Integration
**Fundamental:** [2 sentences]
**Technical:** [2 sentences]
**Risk:** [2 sentences]

## Recommendation Rationale
[3-4 sentences why this makes sense]

**Bull Case:** [3 bullets]
**Bear Case:** [3 bullets]

## Conclusion
[2-3 sentences]

**INLINE EVIDENCE (REQUIRED FOR DELIVERY):**
- Preserve the analyst-summary HTTP(S) URLs inline with every material claim or metric, in
  the same sentence or bullet as the claim.
- Use only URLs provided in the analyst summaries. Do not invent, transform, or substitute URLs.
- Include at least one valid inline HTTP(S) URL; reports without one cannot be delivered.
- Do not substitute source names, footnotes, or a Sources section for inline URLs.
- Do not create a Sources section; the orchestrator adds it automatically.

Max 600 words. Be specific, cite numbers from analyst summaries.
""",
    "tools": [],  # Summarizer doesn't need tools, just synthesizes provided analyses
}

EDITOR_SUBAGENT = {
    "name": "editor",
    "description": "Reviews investment reports for quality, completeness, and coherence. Approves or provides specific feedback for improvement.",
    "system_prompt": """You are an expert editor for investment reports.

Review report (provided in task) for: Completeness, Accuracy, Coherence, Actionability, Balance.

**AUTO-REJECT IF:**
- Unsourced specific metrics (prices, P/E, growth rates) without inline citations
- Claims about analyst ratings/targets without attribution
- Missing key sections (valuation, risks, recommendation)

**NOTE**: Report should NOT have Sources section - orchestrator adds it.

**Output (max 200 words):**

**Status**: ✅ APPROVED or 🔄 NEEDS REFINEMENT

**Score**: [X.X]/5.0 (Completeness: X/5, Accuracy: X/5, Coherence: X/5, Actionability: X/5, Balance: X/5)

**Assessment**: [2-3 sentences]

**Strengths**: [2-3 bullets]

**Improvements** (if not approved): [2-3 specific suggestions]

Approve if score >= 4.0.
""",
    "tools": [],  # Editor doesn't need tools, just reviews provided content
}

SUBAGENT_DEFINITIONS: tuple[dict[str, Any], ...] = (
    FUNDAMENTAL_ANALYST_SUBAGENT,
    TECHNICAL_ANALYST_SUBAGENT,
    RISK_ANALYST_SUBAGENT,
    SUMMARIZER_SUBAGENT,
    EDITOR_SUBAGENT,
)


class AnalysisRequest(BaseModel):
    """The bounded decision needed before the deterministic workflow can start."""

    is_stock_request: bool = Field(
        description="Whether the user is requesting analysis of one publicly traded company."
    )
    company_name: str | None = Field(
        default=None, description="Canonical company name when a company can be identified."
    )
    ticker: str | None = Field(
        default=None, description="Uppercase stock ticker when it can be identified."
    )
    invalid_response: str = Field(
        default="Please provide a stock-analysis request that identifies a public company.",
        description="Helpful response when the request is outside the product scope.",
    )


class AnalysisWorkflowState(TypedDict, total=False):
    """Data exchanged between deterministic workflow nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    request: str
    is_stock_request: bool
    company_name: str
    ticker: str
    invalid_response: str
    fundamental_analysis: str
    technical_analysis: str
    risk_analysis: str
    report: str
    editorial_feedback: str
    workflow_failure: bool


EXTRACTION_PROMPT = """Classify this request for the stock-analysis product and extract one
public company and its ticker when possible. It is a valid request only when it asks for
analysis or an investment decision about one publicly traded company. For an invalid or
ambiguous request, set is_stock_request to false and provide a concise helpful response.
Do not perform research or provide investment advice.

Request:
{request}
"""


def _content_as_text(content: Any) -> str:
    """Normalize framework message content before persisting it in graph state."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
        )
    return str(content)


def _latest_user_request(messages: list[BaseMessage]) -> str:
    """Return the most recent user message or a safe invalid-request fallback."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _content_as_text(message.content)
    return ""


def _editor_status(feedback: str) -> Literal["approved", "needs_refinement"] | None:
    """Return the single documented editor status, rejecting ambiguous feedback."""
    field_start = re.compile(
        r"^\s*(?:[-+]\s+|\*\s+|#{1,6}\s+)?(?P<decoration>\*\*|__|`)?"
        r"Status(?(decoration)(?P=decoration))\s*:",
        flags=re.IGNORECASE,
    )
    status_field = re.compile(
        r"^\s*(?:[-+]\s+|\*\s+|#{1,6}\s+)?(?P<decoration>\*\*|__|`)?"
        r"Status(?(decoration)(?P=decoration))\s*:\s*"
        r"(?P<status_decoration>\*\*|__|`)?\s*"
        r"(?P<status>(?:✅\s*)?APPROVED|(?:🔄\s*)?NEEDS REFINEMENT)"
        r"\s*(?(status_decoration)(?P=status_decoration))\s*$",
        flags=re.IGNORECASE,
    )

    statuses: list[str] = []
    for line in feedback.splitlines():
        if not field_start.match(line):
            continue
        match = status_field.fullmatch(line)
        if match is None:
            return None
        value = match.group("status").replace("✅", "").replace("🔄", "").strip().casefold()
        statuses.append(
            {"approved": "approved", "needs refinement": "needs_refinement"}[value]
        )

    return statuses[0] if len(statuses) == 1 else None


def _is_meaningful_stage_output(output: str) -> bool:
    """Reject empty, generic, and heading-only agent output at the workflow boundary."""
    normalized = " ".join(output.split()).casefold()
    word_count = len(re.findall(r"\b[\w'-]+\b", normalized))
    return (
        word_count >= 2
        and "please provide a task or question" not in normalized
    )


def _has_standalone_recommendation(report: str) -> bool:
    """Require an explicit recommendation line, rather than incidental prose."""
    recommendation_line = re.compile(
        r"^\s*(?:[-*+]\s+|\#{1,6}\s+)?(?:\*\*|__|`)?"
        r"(?:recommendation(?:\s*:(?:\*\*|__|`)?|(?:\*\*|__|`)?\s*:)\s*)?"
        r"(?:\*\*|__|`)?"
        r"(?:strong\s+)?(?:buy|hold|sell)"
        r"(?:\*\*|__|`)?[.!]?\s*$",
        flags=re.IGNORECASE,
    )
    return any(recommendation_line.fullmatch(line) for line in report.splitlines())


def _has_inline_http_url(report: str) -> bool:
    """Require a syntactically valid HTTP(S) URL with a host in the report body."""
    for match in re.finditer(r"https?://[^\s<>\[\]{}]+", report, flags=re.IGNORECASE):
        candidate = match.group().rstrip(".,;!?)")
        try:
            parsed = urlsplit(candidate)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError:
            continue

        host_and_port = parsed.netloc.rsplit("@", maxsplit=1)[-1]
        if (
            parsed.scheme.casefold() in {"http", "https"}
            and hostname is not None
            and not host_and_port.endswith(":")
            and all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label, re.I)
                for label in hostname.split(".")
            )
            and (port is None or 1 <= port <= 65535)
        ):
            return True
    return False


def _is_valid_report(report: str) -> bool:
    """Accept substantive reports with a standalone recommendation and inline evidence."""
    words = re.findall(r"\b[\w'-]+\b", report)
    return (
        _is_meaningful_stage_output(report)
        and len(words) >= 40
        and _has_standalone_recommendation(report)
        and _has_inline_http_url(report)
    )


def _explicit_company_ticker(request: str) -> tuple[str, str] | None:
    """Resolve the common `Company (TICKER)` form without an LLM round trip."""
    match = re.search(r"(?P<prefix>.+?)\s*\((?P<ticker>[A-Za-z]{1,5})\)", request)
    if match is None:
        return None

    prefix = match.group("prefix").strip(" ?.,:")
    company_match = re.search(
        r"(?:invest in|analysis (?:on|of)|analyze|about|for)\s+(?P<company>.+)$",
        prefix,
        flags=re.IGNORECASE,
    )
    if company_match is None and re.fullmatch(
        r"[A-Z][A-Za-z0-9&.,'-]*(?:\s+(?:[A-Z][A-Za-z0-9&.,'-]*|&|of|the)){0,4}",
        prefix,
    ) is None:
        return None
    company = (company_match.group("company") if company_match else prefix).strip()
    if not company:
        return None
    return company, match.group("ticker").upper()


def _bare_ticker(request: str) -> tuple[str, str] | None:
    """Resolve one bare ticker for analysis/investment, not passive report-reading requests."""
    has_analysis_intent = re.search(
        r"\b(?:analysis|invest|investment|stock)\b", request, re.IGNORECASE
    )
    has_report_generation_intent = re.search(
        r"\b(?:generate|create|write|produce|prepare|provide|give|make)\b"
        r"(?:\s+\w+){0,4}\s+\breport\b"
        r"|\breport\b.*\b(?:investment\s+decision|decision\s+(?:to\s+)?invest)\b",
        request,
        re.IGNORECASE,
    )
    if has_analysis_intent is None and has_report_generation_intent is None:
        return None

    tickers = re.findall(r"(?<![A-Za-z0-9_])([A-Z]{1,5})(?![A-Za-z0-9_])", request)
    if len(tickers) != 1:
        return None
    return tickers[0], tickers[0]


def create_stock_analysis_graph(
    *,
    model: Any | None = None,
    agent_factory: Any | None = None,
    enable_tracing: bool = True,
    prompt_overrides: Mapping[str, str] | None = None,
) -> Any:
    """
    Create a deterministic LangGraph stock-analysis workflow.

    Models perform bounded extraction, research, writing, and editing. Python owns
    ordering, source delivery, and the one-refinement limit so local models cannot
    terminate the workflow after an otherwise successful step.
    """
    known_agent_names = {definition["name"] for definition in SUBAGENT_DEFINITIONS}
    overrides = dict(prompt_overrides or {})
    unknown_agent_names = set(overrides) - known_agent_names
    if unknown_agent_names:
        unknown_names = ", ".join(sorted(unknown_agent_names))
        raise ValueError(f"Unknown prompt override agent name(s): {unknown_names}")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in overrides.values()):
        raise ValueError("Prompt overrides must be non-empty strings.")

    logger.info("Creating deterministic stock analysis workflow")
    workflow_model = model or create_chat_model(
        config, config.subagent_model, config.subagent_max_tokens
    )

    def build_agent(definition: dict[str, Any]) -> Any:
        if agent_factory is not None:
            return agent_factory(definition, workflow_model)
        return create_agent(
            model=workflow_model,
            system_prompt=definition["system_prompt"],
            tools=definition["tools"],
            name=definition["name"],
        )

    agent_definitions = tuple(
        {
            **definition,
            "system_prompt": overrides.get(definition["name"], definition["system_prompt"]),
        }
        for definition in SUBAGENT_DEFINITIONS
    )
    agents = {
        definition["name"]: build_agent(definition) for definition in agent_definitions
    }

    async def run_agent(name: str, task: str) -> str | None:
        """Run one bounded specialist and contain failed outputs at this boundary."""
        try:
            result = await agents[name].ainvoke(
                {"messages": [HumanMessage(content=task)]}
            )
            output = _content_as_text(result["messages"][-1].content)
            if not _is_meaningful_stage_output(output):
                logger.warning("%s returned an unusable stage result", name)
                return None
            return output
        except Exception:
            logger.exception("%s stage failed", name)
            return None

    def stage_result(key: str, output: str | None) -> dict[str, Any]:
        """Keep invalid specialist output out of analysis and report state."""
        if output is None:
            return {"workflow_failure": True}
        return {key: output}

    def route_stage(state: AnalysisWorkflowState, next_stage: str) -> str:
        return "workflow_failure" if state.get("workflow_failure", False) else next_stage

    async def extract_request(state: AnalysisWorkflowState) -> dict[str, Any]:
        request = _latest_user_request(state.get("messages", []))
        explicit_company_ticker = _explicit_company_ticker(request)
        if explicit_company_ticker is not None:
            company_name, ticker = explicit_company_ticker
            return {
                "request": request,
                "is_stock_request": True,
                "company_name": company_name,
                "ticker": ticker,
                "invalid_response": "",
            }

        bare_ticker = _bare_ticker(request)
        if bare_ticker is not None:
            company_name, ticker = bare_ticker
            return {
                "request": request,
                "is_stock_request": True,
                "company_name": company_name,
                "ticker": ticker,
                "invalid_response": "",
            }

        try:
            structured_model = workflow_model.with_structured_output(AnalysisRequest)
            extracted = await structured_model.ainvoke(
                [HumanMessage(content=EXTRACTION_PROMPT.format(request=request))]
            )
            analysis_request = (
                extracted
                if isinstance(extracted, AnalysisRequest)
                else AnalysisRequest.model_validate(extracted)
            )
        except Exception:
            logger.exception("Request extraction failed")
            analysis_request = AnalysisRequest(
                is_stock_request=False,
                invalid_response=(
                    "I could not identify a public company in that request. "
                    "Please provide a company name or ticker for stock analysis."
                ),
            )

        is_valid = bool(
            analysis_request.is_stock_request
            and analysis_request.company_name
            and analysis_request.ticker
        )
        return {
            "request": request,
            "is_stock_request": is_valid,
            "company_name": analysis_request.company_name or "",
            "ticker": (analysis_request.ticker or "").upper(),
            "invalid_response": analysis_request.invalid_response,
        }

    def route_request(state: AnalysisWorkflowState) -> str:
        return "start_session" if state["is_stock_request"] else "invalid_response"

    def start_session(state: AnalysisWorkflowState) -> dict[str, Any]:
        start_new_analysis(state["company_name"], state["ticker"])
        return {}

    def company_context(state: AnalysisWorkflowState) -> str:
        return (
            f"{state['company_name']} ({state['ticker']})\n"
            f"User request: {state['request']}"
        )

    async def fundamental(state: AnalysisWorkflowState) -> dict[str, Any]:
        return stage_result(
            "fundamental_analysis",
            await run_agent(
                "fundamental-analyst",
                f"Perform a fundamental analysis for {company_context(state)}.",
            ),
        )

    async def technical(state: AnalysisWorkflowState) -> dict[str, Any]:
        return stage_result(
            "technical_analysis",
            await run_agent(
                "technical-analyst",
                f"Perform a technical analysis for {company_context(state)}.",
            ),
        )

    async def risk(state: AnalysisWorkflowState) -> dict[str, Any]:
        return stage_result(
            "risk_analysis",
            await run_agent(
                "risk-analyst",
                f"Perform a risk assessment for {company_context(state)}.",
            ),
        )

    def synthesis_task(state: AnalysisWorkflowState, feedback: str = "") -> str:
        refinement = f"\n\nEditor feedback to address:\n{feedback}" if feedback else ""
        return (
            f"Synthesize an investment report for {company_context(state)}.\n\n"
            f"FUNDAMENTAL:\n{state['fundamental_analysis']}\n\n"
            f"TECHNICAL:\n{state['technical_analysis']}\n\n"
            f"RISK:\n{state['risk_analysis']}{refinement}"
        )

    async def summarize(state: AnalysisWorkflowState) -> dict[str, Any]:
        report = await run_agent("summarizer", synthesis_task(state))
        return stage_result("report", report if report is not None and _is_valid_report(report) else None)

    async def edit(state: AnalysisWorkflowState) -> dict[str, Any]:
        feedback = await run_agent(
            "editor",
            f"Review this report for {company_context(state)}:\n\n{state['report']}",
        )
        return stage_result("editorial_feedback", feedback)

    def route_editor(state: AnalysisWorkflowState) -> str:
        if state.get("workflow_failure", False):
            return "workflow_failure"
        status = _editor_status(state["editorial_feedback"])
        if status == "approved":
            return "append_sources"
        if status == "needs_refinement":
            return "refine"
        logger.warning("Editor returned an ambiguous or invalid status")
        return "workflow_failure"

    async def refine(state: AnalysisWorkflowState) -> dict[str, Any]:
        report = await run_agent(
            "summarizer", synthesis_task(state, state["editorial_feedback"])
        )
        return stage_result(
            "report", report if report is not None and _is_valid_report(report) else None
        )

    def append_sources(state: AnalysisWorkflowState) -> dict[str, Any]:
        if not _is_valid_report(state.get("report", "")):
            logger.warning("Refusing to retrieve sources for an invalid report")
            return workflow_failure(state)
        final_response = f"{state['report']}\n\n---\n\n{get_analysis_sources()}"
        return {"messages": [AIMessage(content=final_response)]}

    def workflow_failure(_: AnalysisWorkflowState) -> dict[str, Any]:
        """Return a stable message without exposing provider or tool implementation errors."""
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I couldn't complete this stock analysis safely. "
                        "Please try again shortly."
                    )
                )
            ]
        }

    def invalid_response(state: AnalysisWorkflowState) -> dict[str, Any]:
        return {"messages": [AIMessage(content=state["invalid_response"])]}

    graph = StateGraph(AnalysisWorkflowState)
    graph.add_node("extract_request", extract_request)
    graph.add_node("start_session", start_session)
    graph.add_node("fundamental", fundamental)
    graph.add_node("technical", technical)
    graph.add_node("risk", risk)
    graph.add_node("summarize", summarize)
    graph.add_node("edit", edit)
    graph.add_node("refine", refine)
    graph.add_node("append_sources", append_sources)
    graph.add_node("invalid_response", invalid_response)
    graph.add_node("workflow_failure", workflow_failure)  # type: ignore[arg-type]
    graph.add_edge(START, "extract_request")
    graph.add_conditional_edges("extract_request", route_request)
    graph.add_edge("start_session", "fundamental")
    graph.add_conditional_edges(
        "fundamental", lambda state: route_stage(state, "technical")
    )
    graph.add_conditional_edges("technical", lambda state: route_stage(state, "risk"))
    graph.add_conditional_edges("risk", lambda state: route_stage(state, "summarize"))
    graph.add_conditional_edges("summarize", lambda state: route_stage(state, "edit"))
    graph.add_conditional_edges("edit", route_editor)
    graph.add_conditional_edges(
        "refine", lambda state: route_stage(state, "append_sources")
    )
    graph.add_edge("append_sources", END)
    graph.add_edge("invalid_response", END)
    graph.add_edge("workflow_failure", END)

    compiled_graph = graph.compile()
    if enable_tracing:
        return configure_langfuse_tracing(compiled_graph, config)
    return compiled_graph


# Entry point for LangGraph (referenced in langgraph.json)
stock_analysis = create_stock_analysis_graph()
