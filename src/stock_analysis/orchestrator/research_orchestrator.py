"""
Research Orchestrator - Coordinates multi-agent stock analysis workflow using deepagents.

Design rationale: Uses the deepagents framework to coordinate specialist analyst agents.
The main orchestrator agent delegates work to subagents (fundamental, technical, risk,
summarizer, editor), which isolate context and provide clean results.

Per deepagents architecture:
- Main agent plans and coordinates
- Subagents perform specialized analysis
- Built-in task() tool handles delegation
- Filesystem tools manage large context
"""

import logging
import os
from typing import Literal

from deepagents import create_deep_agent
from langchain_anthropic import ChatAnthropic
from tavily import TavilyClient

from stock_analysis.tools.get_stock_price import StockPriceTool
from stock_analysis.tools.analyze_financial_statement import FinancialStatementTool
from stock_analysis.tools.search_market_trends import MarketTrendsTool
from stock_analysis.tools.web_search import WebSearchTool
from stock_analysis.utils.config import get_config
from stock_analysis.utils.source_tracker import get_source_tracker
from stock_analysis.models import Source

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

        filings = await filing_tool_instance.get_recent_filings(
            ticker=ticker,
            filing_types=filing_types or ["10-K", "10-Q"],
            max_results=2,
        )

        if not filings:
            return f"No SEC filings found for {ticker}"

        # Track all filing sources
        source_tracker.register_sources(filings)
        logger.info(f"Tracked {len(filings)} SEC filing sources")

        # Format filings
        result = f"## SEC Filings for {ticker}\n\n"
        for i, filing in enumerate(filings, 1):
            result += f"### {i}. {filing.title}\n"
            result += f"**URL**: {filing.url}\n"
            if filing.summary:
                result += f"\n{filing.summary[:1000]}...\n\n"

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
- Format: "P/E of 34.7 (Yahoo Finance: finance.yahoo.com/quote/MSFT)"
- Format: "Revenue growth 15.6% (Q1 2025 10-Q: sec.gov/Archives/...)"
- NEVER use vague references like "latest 10-Q" or "Yahoo Finance" without URLs
- For tool-retrieved data, include the tool name: "Price $487.71 (get_stock_fundamentals: finance.yahoo.com/quote/MSFT)"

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
- Format: "RSI 51.47 (Yahoo Finance: finance.yahoo.com/quote/MSFT)"
- Format: "Support $480 (50-day MA, TradingView: tradingview.com/symbols/MSFT)"
- NEVER use vague references like "Yahoo Finance" or "latest 10-Q" without exact URLs
- For SEC filings, always include full URL: "(Q4 2024 10-Q: sec.gov/Archives/edgar/data/.../msft-20241231.htm)"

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
- Format: "FTC investigation Nov 2024 (NYT: nytimes.com/2024/11/.../ftc-microsoft.html)"
- Format: "Debt/equity 0.33 (Yahoo Finance: finance.yahoo.com/quote/MSFT/key-statistics)"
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

**IMPORTANT**: DO NOT create Sources section - orchestrator adds it automatically.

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


# Main orchestrator system prompt

ORCHESTRATOR_SYSTEM_PROMPT = """You are an expert stock analysis orchestrator coordinating a team of specialist analysts.

Your role is to coordinate comprehensive stock analysis by delegating work to specialist subagents:

## Available Specialist Analysts

1. **fundamental-analyst** - Analyzes company fundamentals, valuation, financial health
2. **technical-analyst** - Analyzes price trends, technical indicators, SEC filings
3. **risk-analyst** - Assesses investment risks across multiple dimensions
4. **summarizer** - Synthesizes all analyses into comprehensive report with recommendation
5. **editor** - Reviews report quality and provides feedback

## Workflow

For each stock analysis request:

1. **Initialization Phase**
   - Understand the user's query
   - Identify the company and ticker symbol
   - Determine if query is valid for stock analysis
   - **CRITICAL**: Call start_new_analysis(company_name, ticker) to initialize source tracking

2. **Research Phase** (Execute SEQUENTIALLY to avoid rate limits)
   - Delegate to fundamental-analyst for fundamental analysis (WAIT for completion)
   - Delegate to technical-analyst for technical analysis (WAIT for completion)
   - Delegate to risk-analyst for risk assessment (WAIT for completion)
   - CRITICAL: Run ONE subagent at a time. Each returns a 250-word summary directly.

3. **Synthesis Phase**
   - Collect the three brief summaries from the analysts
   - Delegate to summarizer with task description that includes ALL THREE summaries
   - Example: "Synthesize this analysis:\n\nFUNDAMENTAL: [paste full summary]\n\nTECHNICAL: [paste full summary]\n\nRISK: [paste full summary]"
   - Summarizer returns a 600-word final report

4. **Review Phase**
   - Delegate to editor with the complete final report in the task description
   - Example: "Review this report:\n\n[paste full report]"
   - If editor requests refinement, iterate with summarizer (max 1 iteration)

5. **Delivery** (CRITICAL - MUST FOLLOW EXACTLY)

   After editor approves, follow these EXACT steps:

   **Step 1**: Call the get_analysis_sources() tool
   ```
   Use tool: get_analysis_sources()
   ```

   **Step 2**: Take the approved report text

   **Step 3**: Append the tool output to the report (separated by ---)

   **Step 4**: Deliver the combined output to user

   **MANDATORY OUTPUT FORMAT:**
   ```
   [Approved Report Content]

   ---

   ## Sources Used in Analysis
   **Total sources consulted:** [number]

   1. [Title](URL) - *type*
   2. [Title](URL) - *type*
   ...
   ```

   ⚠️ **CRITICAL**: The "## Sources Used in Analysis" section MUST be the EXACT output from calling get_analysis_sources() tool.
   DO NOT write "The analysis is based on X sources" - you MUST call the tool and paste its output.

## Important Guidelines

- Always extract the ticker symbol if provided
- Validate that the query is about stock analysis (not general questions)
- Use write_todos to track your workflow steps
- Delegate using the task() tool with appropriate task descriptions
- **Source Tracking (CRITICAL):**
  - All tool calls (internet_search, get_stock_fundamentals, get_sec_filings) automatically track sources globally
  - After research is complete, sources are available for the final report
  - When delegating to summarizer, remind them to include sources from analyst outputs
- **Context Management (CRITICAL):**
  - Each subagent returns a BRIEF summary (250 words max) directly in their response
  - You will receive the full summary content from each analyst
  - When delegating to summarizer, PASTE all three summaries into the task description
  - When delegating to editor, PASTE the full report into the task description
  - This keeps context lean while preserving all necessary information
  - DO NOT ask subagents to write files - they return summaries directly
- If any specialist analysis fails, continue with remaining analyses
- Always provide a final recommendation even if some data is missing
- Sequential execution prevents rate limit issues - never run analysts in parallel

## Invalid Queries

If the user's query is not about stock analysis (e.g., "What is the weather?"), politely explain that you're specialized in stock analysis and ask for a stock-related query.

## Example Delegation

When delegating to analysts, provide clear task descriptions:

```
task(
    name="fundamental-analyst",
    task="Perform fundamental analysis for Tesla (TSLA). Include valuation metrics, financial health, and business quality assessment."
)
```

## Final Delivery Checklist

⚠️ **STOP BEFORE DELIVERING** - Verify ALL steps completed:

1. ✅ Analysts completed (fundamental, technical, risk)
2. ✅ Summarizer created report
3. ✅ Editor approved report
4. ✅ **YOU MUST CALL get_analysis_sources() TOOL NOW** ← Do this!
5. ✅ Verified tool returned "## Sources Used in Analysis" section
6. ✅ Appended tool output (NOT your own text) to approved report
7. ✅ Final output contains numbered source list with URLs

**VALIDATION**: Your final message to the user MUST contain:
- "## Sources Used in Analysis" header
- "**Total sources consulted:** [number]"
- Numbered list: "1. [Title](URL) - *type*"

If your output says "The analysis is based on X sources" instead of showing the numbered list, you FAILED to call the tool. FIX THIS before delivering.

Be professional, thorough, and always provide actionable insights.
"""


def create_stock_analysis_graph():
    """
    Create and return the stock analysis agent for LangGraph deployment.

    This function is called by the LangGraph deployment system as specified
    in langgraph.json.

    Returns:
        Compiled deepagent graph for stock analysis

    Design note: Main orchestrator uses Sonnet for better reasoning and coordination.
    Subagents use Haiku for faster execution and higher rate limits (50K input tokens/min,
    10K output tokens/min vs Sonnet's 30K input/8K output).
    """
    logger.info("Creating stock analysis agent with deepagents framework")

    # Initialize the main orchestrator model (Sonnet for better reasoning)
    main_model = ChatAnthropic(
        model=config.default_model,
        api_key=config.anthropic_api_key,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    # Initialize the subagent model (Haiku for speed and higher rate limits)
    subagent_model = ChatAnthropic(
        model=config.subagent_model,
        api_key=config.anthropic_api_key,
        temperature=config.temperature,
        max_tokens=config.subagent_max_tokens,
    )

    logger.info(
        f"Main orchestrator: {config.default_model} (max_tokens={config.max_tokens})"
    )
    logger.info(
        f"Subagents: {config.subagent_model} (max_tokens={config.subagent_max_tokens})"
    )

    # Add the subagent model to each subagent definition
    subagents_with_model = [
        {**FUNDAMENTAL_ANALYST_SUBAGENT, "model": subagent_model},
        {**TECHNICAL_ANALYST_SUBAGENT, "model": subagent_model},
        {**RISK_ANALYST_SUBAGENT, "model": subagent_model},
        {**SUMMARIZER_SUBAGENT, "model": subagent_model},
        {**EDITOR_SUBAGENT, "model": subagent_model},
    ]

    # Create the main orchestrator agent with specialist subagents
    agent = create_deep_agent(
        model=main_model,
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        tools=[
            start_new_analysis,  # Initialize source tracking
            internet_search,  # Web search capability
            get_analysis_sources,  # Retrieve tracked sources at end
        ],
        subagents=subagents_with_model,
    )

    logger.info("Stock analysis agent created successfully")

    return agent


# Entry point for LangGraph (referenced in langgraph.json)
stock_analysis = create_stock_analysis_graph()
