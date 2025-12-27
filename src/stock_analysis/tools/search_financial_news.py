"""
Financial news search tool.

Design rationale: This is a specialized wrapper around the web search tool that
focuses specifically on financial news from authoritative sources. It provides
a simpler interface for agents that just need news without configuring search parameters.

Note from CLAUDE.md: Call this tool only once per query, unless specifically asked
for additional news. If news results are already available, do not call again.
"""

import logging
from typing import Optional

from stock_analysis.models import Source
from stock_analysis.tools.web_search import WebSearchTool
from stock_analysis.utils.config import get_config

logger = logging.getLogger(__name__)


class FinancialNewsTool:
    """
    Tool for searching financial news from authoritative sources.

    This tool is optimized for finding recent news and analysis about companies
    from trusted financial news sources.

    Usage:
        tool = FinancialNewsTool()
        news = await tool.search_news("Tesla", topics=["earnings", "production"])
    """

    def __init__(self) -> None:
        """Initialize the financial news tool."""
        self.web_search = WebSearchTool()
        self.config = get_config()
        self.authoritative_domains = self.config.get_authoritative_domains()

    async def search_news(
        self,
        company: str,
        topics: Optional[list[str]] = None,
        max_results: int = 10,
        recent_only: bool = True,
    ) -> list[Source]:
        """
        Search for financial news about a company.

        Args:
            company: Company name or ticker symbol
            topics: Optional list of topics to focus on (e.g., ["earnings", "merger"])
            max_results: Maximum number of news articles to return
            recent_only: If True, prioritize recent news

        Returns:
            list[Source]: List of financial news sources

        Design note: This method constructs an optimized query for financial news
        and restricts results to authoritative domains, making it easier for agents
        to get high-quality news without knowing search optimization techniques.
        """
        # Build search query
        query_parts = [company]

        if topics:
            query_parts.extend(topics)

        if recent_only:
            query_parts.append("latest news")

        query = " ".join(query_parts)

        logger.info(f"Searching financial news for: {query}")

        # Search with domain restrictions
        sources = await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_domains=self.authoritative_domains,
        )

        # Filter to only news sources
        news_sources = [
            s for s in sources if s.source_type in ["web", "financial_news"]
        ]

        logger.info(f"Found {len(news_sources)} financial news articles")

        return news_sources

    async def search_earnings_news(
        self, company: str, max_results: int = 5
    ) -> list[Source]:
        """
        Search specifically for earnings-related news.

        Args:
            company: Company name or ticker
            max_results: Maximum number of results

        Returns:
            list[Source]: Earnings-related news sources
        """
        return await self.search_news(
            company=company,
            topics=["earnings", "quarterly results", "revenue"],
            max_results=max_results,
            recent_only=True,
        )

    async def search_analyst_reports(
        self, company: str, max_results: int = 5
    ) -> list[Source]:
        """
        Search for analyst reports and ratings.

        Args:
            company: Company name or ticker
            max_results: Maximum number of results

        Returns:
            list[Source]: Analyst report sources
        """
        return await self.search_news(
            company=company,
            topics=["analyst rating", "price target", "stock analysis"],
            max_results=max_results,
            recent_only=True,
        )
