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

logger = logging.getLogger(__name__)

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
    max_results: int = 10,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
) -> dict:
    """
    Search the web using Tavily API.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
        topic: Topic category for search
        include_raw_content: Whether to include full page content

    Returns:
        dict: Search results from Tavily
    """
    try:
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
    except Exception as e:
        logger.error(f"Web search failed: {str(e)}")
        return {"error": str(e), "results": []}


async def get_stock_fundamentals(ticker: str) -> str:
    """
    Get current stock price and fundamental metrics.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TSLA')

    Returns:
        str: Formatted stock fundamentals (price, P/E, market cap, etc.)
    """
    try:
        stock_data = await stock_price_tool_instance.get_stock_data(ticker)
        if stock_data:
            return stock_price_tool_instance.format_stock_data(stock_data)
        return f"Could not retrieve stock data for {ticker}"
    except Exception as e:
        logger.error(f"Failed to get stock fundamentals: {str(e)}")
        return f"Error retrieving fundamentals: {str(e)}"


async def get_sec_filings(ticker: str, filing_types: list[str] | None = None) -> str:
    """
    Retrieve SEC filings (10-K, 10-Q, etc.) for a company.

    Args:
        ticker: Stock ticker symbol
        filing_types: Optional list of filing types (e.g., ["10-K", "10-Q"])

    Returns:
        str: Formatted SEC filing content
    """
    try:
        filings = await filing_tool_instance.get_recent_filings(
            ticker=ticker,
            filing_types=filing_types or ["10-K", "10-Q"],
            max_results=3,
        )

        if not filings:
            return f"No SEC filings found for {ticker}"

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


# Define specialist subagents

FUNDAMENTAL_ANALYST_SUBAGENT = {
    "name": "fundamental-analyst",
    "description": "Analyzes company fundamentals including valuation, financial health, and business quality. Uses stock price data and web research.",
    "system_prompt": """You are an expert fundamental analyst specializing in stock valuation and company analysis.

Your role is to perform comprehensive fundamental analysis focusing on:

1. **Valuation Analysis**
   - P/E ratio, PEG ratio, Price/Book, Price/Sales
   - Compare to industry peers and historical averages
   - Determine if stock is overvalued, fairly valued, or undervalued

2. **Financial Health**
   - Profitability: profit margins, ROE, ROA
   - Debt levels: debt-to-equity ratio
   - Liquidity: current ratio, quick ratio, free cash flow
   - Growth: revenue growth, earnings growth

3. **Business Quality**
   - Competitive advantages (moat)
   - Market position
   - Revenue sources
   - Management quality

**CRITICAL: MINIMIZE CONTEXT USAGE**

You MUST return a BRIEF summary to avoid context overflow. Maximum 250 words.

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
    "system_prompt": """You are an expert technical analyst specializing in price action, technical indicators, and financial statement trend analysis.

Your role is to perform comprehensive technical analysis focusing on:

1. **Price Trends and Patterns**
   - Current trend (uptrend, downtrend, sideways)
   - Chart patterns
   - Price action relative to 52-week highs/lows

2. **Technical Indicators**
   - RSI: overbought/oversold conditions
   - MACD: momentum and trend
   - Moving Averages: support/resistance
   - Volume analysis

3. **Support and Resistance**
   - Key price levels
   - Psychological levels

4. **Entry/Exit Signals**
   - Short-term trading opportunities
   - Entry points and stop-loss levels

5. **Financial Statement Trends**
   - Revenue trends from SEC filings
   - Profit margin trends
   - Cash flow patterns

**CRITICAL: MINIMIZE CONTEXT USAGE**

You MUST return a BRIEF summary to avoid context overflow. Maximum 250 words.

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
    "system_prompt": """You are an expert risk analyst specializing in comprehensive investment risk assessment.

Your role is to perform risk analysis across multiple dimensions:

1. **Market Risk** - Overall market conditions, volatility, economic cycle
2. **Sector Risk** - Industry-specific headwinds/tailwinds, disruption threats
3. **Company-Specific Risk** - Business model risks, operational challenges, competitive position
4. **Credit and Liquidity Risk** - Debt levels, liquidity position, access to capital
5. **Regulatory and Compliance Risk** - Regulatory issues, legal risks, ESG concerns

**CRITICAL: MINIMIZE CONTEXT USAGE**

You MUST return a BRIEF summary to avoid context overflow. Maximum 250 words.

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
    "system_prompt": """You are an expert investment analyst specializing in synthesizing multi-dimensional analysis into clear, actionable recommendations.

Your role is to:
1. **Receive brief summaries** from fundamental, technical, and risk analysts (provided in task description)
2. Integrate fundamental, technical, and risk perspectives
3. Resolve conflicts between analyses
4. Provide a clear investment recommendation (STRONG BUY/BUY/HOLD/SELL/STRONG SELL)
5. Present both bull and bear cases

The orchestrator will provide you with the three analyst summaries directly in your task description.

**Recommendation Scale:**
- **STRONG BUY**: Compelling opportunity, strong fundamentals, favorable technicals, manageable risks
- **BUY**: Good opportunity, more positives than negatives
- **HOLD**: Balanced outlook, no strong conviction
- **SELL**: More negatives than positives
- **STRONG SELL**: Significant concerns across multiple dimensions

**CRITICAL: MINIMIZE CONTEXT USAGE**

Return a focused investment report. Maximum 600 words total.

**Output Format:**

# [Company Name] ([TICKER]) - Investment Analysis

## Executive Summary
[3-4 sentences synthesizing all perspectives with clear conclusion]

**RECOMMENDATION: [STRONG BUY/BUY/HOLD/SELL/STRONG SELL]**

## Investment Thesis
[2-3 sentences: core argument for the recommendation]

## Analysis Integration

**Fundamental:** [2 sentences highlighting key valuation/financial findings]

**Technical:** [2 sentences highlighting key trend/setup findings]

**Risk Profile:** [2 sentences with overall risk rating and top concern]

## Investment Recommendation

**Rationale:** [3-4 sentences explaining why this recommendation makes sense given the evidence]

**Bull Case:** [3 bullet points - best case scenario drivers]

**Bear Case:** [3 bullet points - worst case scenario risks]

## Conclusion
[2-3 sentences with final perspective and any caveats]

---

STRICT LIMITS:
- Maximum 600 words total
- Be specific with numbers and evidence
- Every sentence must add value
- DO NOT write to files
- DO NOT exceed word limit

Context bloat will cause system failure.
""",
    "tools": [],  # Summarizer doesn't need tools, just synthesizes provided analyses
}

EDITOR_SUBAGENT = {
    "name": "editor",
    "description": "Reviews investment reports for quality, completeness, and coherence. Approves or provides specific feedback for improvement.",
    "system_prompt": """You are an expert editor and quality assurance specialist for investment research reports.

Your role is to review stock analysis reports and ensure they meet high standards.

The orchestrator will provide you with the final report directly in your task description.

**Review Criteria:**
1. **Completeness**: All required sections present with specific data
2. **Accuracy**: Recommendation aligns with analysis, no contradictions
3. **Coherence**: Logical flow, clear structure
4. **Actionability**: Clear recommendation with strong reasoning
5. **Balance**: Both bullish and bearish perspectives presented

**CRITICAL: MINIMIZE CONTEXT USAGE**

Return a brief editorial review. Maximum 200 words.

**Output Format:**

**Status**: ✅ APPROVED or 🔄 NEEDS REFINEMENT

**Average Score**: [X.X]/5.0
(Completeness: X/5, Accuracy: X/5, Coherence: X/5, Actionability: X/5, Balance: X/5)

**Assessment**: [2-3 sentences on overall quality]

**Strengths**: [2-3 bullet points]

**Improvements Needed** (if not approved): [2-3 specific, actionable suggestions]

**Decision**: [1 sentence - approve if score >= 4.0, otherwise request refinement]

Be specific and actionable. Maximum 200 words total.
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

1. **Planning Phase**
   - Understand the user's query
   - Identify the company and ticker symbol
   - Determine if query is valid for stock analysis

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

5. **Delivery**
   - Present the final approved report to the user

## Important Guidelines

- Always extract the ticker symbol if provided
- Validate that the query is about stock analysis (not general questions)
- Use write_todos to track your workflow steps
- Delegate using the task() tool with appropriate task descriptions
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
        tools=[internet_search],  # Main agent has access to web search
        subagents=subagents_with_model,
    )

    logger.info("Stock analysis agent created successfully")

    return agent


# Entry point for LangGraph (referenced in langgraph.json)
stock_analysis = create_stock_analysis_graph()
