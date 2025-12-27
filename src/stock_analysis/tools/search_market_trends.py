"""
Market trends research tool.

Design rationale: This tool helps the Risk Analyst assess market, sector, and
industry trends that could impact stock performance. It provides specialized
search capabilities for macroeconomic, sector-specific, and competitive analysis.

Used primarily by the Risk Analyst agent.
"""

import logging
from typing import Optional

from stock_analysis.models import Source
from stock_analysis.tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


class MarketTrendsTool:
    """
    Tool for researching market and sector trends.

    This tool provides specialized search capabilities for:
    - Macroeconomic trends
    - Sector performance and outlook
    - Industry-specific developments
    - Competitive landscape
    - Regulatory changes

    Usage:
        tool = MarketTrendsTool()
        trends = await tool.search_sector_trends("electric vehicles")
    """

    def __init__(self) -> None:
        """Initialize the market trends tool."""
        self.web_search = WebSearchTool()

    async def search_market_trends(
        self,
        topic: str,
        max_results: int = 10,
    ) -> list[Source]:
        """
        Search for general market trends.

        Args:
            topic: Topic to research (e.g., "interest rates", "inflation")
            max_results: Maximum number of results

        Returns:
            list[Source]: Sources about market trends
        """
        query = f"{topic} market trends analysis outlook 2024 2025"
        logger.info(f"Searching market trends for: {topic}")

        return await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

    async def search_sector_trends(
        self,
        sector: str,
        max_results: int = 10,
    ) -> list[Source]:
        """
        Search for sector-specific trends and outlook.

        Args:
            sector: Sector name (e.g., "technology", "electric vehicles", "healthcare")
            max_results: Maximum number of results

        Returns:
            list[Source]: Sources about sector trends
        """
        query = f"{sector} sector trends analysis outlook growth challenges"
        logger.info(f"Searching sector trends for: {sector}")

        return await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

    async def search_competitive_landscape(
        self,
        company: str,
        industry: Optional[str] = None,
        max_results: int = 8,
    ) -> list[Source]:
        """
        Research competitive landscape and market position.

        Args:
            company: Company name
            industry: Optional industry context
            max_results: Maximum number of results

        Returns:
            list[Source]: Sources about competitive landscape
        """
        query_parts = [company, "competitors", "market share", "competitive position"]

        if industry:
            query_parts.append(industry)

        query = " ".join(query_parts)
        logger.info(f"Searching competitive landscape for: {company}")

        return await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

    async def search_regulatory_news(
        self,
        company: str,
        industry: Optional[str] = None,
        max_results: int = 8,
    ) -> list[Source]:
        """
        Search for regulatory developments and compliance issues.

        Args:
            company: Company name
            industry: Optional industry context for broader regulatory news
            max_results: Maximum number of results

        Returns:
            list[Source]: Sources about regulatory matters
        """
        query_parts = [company, "regulatory", "compliance", "government policy"]

        if industry:
            query_parts.extend([industry, "regulation"])

        query = " ".join(query_parts)
        logger.info(f"Searching regulatory news for: {company}")

        return await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

    async def search_macroeconomic_factors(
        self,
        factors: list[str],
        max_results: int = 10,
    ) -> list[Source]:
        """
        Search for macroeconomic factors that could impact investment.

        Args:
            factors: List of macroeconomic factors (e.g., ["interest rates", "GDP growth"])
            max_results: Maximum number of results

        Returns:
            list[Source]: Sources about macroeconomic factors
        """
        query = " ".join(factors) + " economic outlook impact market"
        logger.info(f"Searching macroeconomic factors: {', '.join(factors)}")

        return await self.web_search.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

    async def comprehensive_risk_research(
        self,
        company: str,
        sector: Optional[str] = None,
    ) -> dict[str, list[Source]]:
        """
        Perform comprehensive risk research across multiple dimensions.

        This is a convenience method that searches multiple risk categories
        and returns organized results.

        Args:
            company: Company name
            sector: Optional sector for additional context

        Returns:
            dict: Dictionary with categorized sources
                - "company_specific": Company-specific risks
                - "sector": Sector trends and risks
                - "competitive": Competitive landscape
                - "regulatory": Regulatory developments
                - "macro": Macroeconomic factors

        Design note: This method orchestrates multiple searches to provide
        comprehensive risk context. It's used when the Risk Analyst needs
        a full picture.
        """
        logger.info(f"Performing comprehensive risk research for: {company}")

        results = {}

        # Company-specific risks
        company_query = f"{company} risks challenges issues concerns"
        results["company_specific"] = await self.web_search.search(
            query=company_query,
            max_results=5,
            search_depth="advanced",
        )

        # Sector trends (if sector provided)
        if sector:
            results["sector"] = await self.search_sector_trends(
                sector=sector,
                max_results=5,
            )

        # Competitive landscape
        results["competitive"] = await self.search_competitive_landscape(
            company=company,
            industry=sector,
            max_results=5,
        )

        # Regulatory
        results["regulatory"] = await self.search_regulatory_news(
            company=company,
            industry=sector,
            max_results=5,
        )

        # Macroeconomic factors
        results["macro"] = await self.search_macroeconomic_factors(
            factors=["interest rates", "inflation", "economic growth"],
            max_results=5,
        )

        total_sources = sum(len(sources) for sources in results.values())
        logger.info(
            f"Comprehensive risk research complete: {total_sources} total sources"
        )

        return results
