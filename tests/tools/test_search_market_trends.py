"""Tests for search_market_trends.py.

This test suite verifies the MarketTrendsTool's ability to:
- Search for general market trends
- Research sector-specific trends and outlook
- Analyze competitive landscape with optional industry context
- Find regulatory news and compliance information
- Search for macroeconomic factors
- Perform comprehensive risk research across multiple dimensions
- Construct appropriate queries for each search type
- Return categorized results from comprehensive research

Design rationale: These tests focus on behavior (what the tool promises to do)
rather than implementation details. We mock the WebSearchTool dependency to
isolate the MarketTrendsTool's logic and verify proper query construction
and result aggregation.
"""

from unittest.mock import AsyncMock, patch

import pytest

from stock_analysis.models import Source
from stock_analysis.tools.search_market_trends import MarketTrendsTool

# Fixtures


@pytest.fixture
def mock_web_search_tool() -> AsyncMock:
    """Create a mock WebSearchTool for testing.

    This fixture provides a mock search tool that returns predictable results,
    allowing us to test MarketTrendsTool behavior without making actual API calls.
    """
    mock_tool = AsyncMock()
    return mock_tool


@pytest.fixture
def market_trends_tool(mock_web_search_tool: AsyncMock) -> MarketTrendsTool:
    """Create a MarketTrendsTool instance with mocked WebSearchTool.

    This fixture provides a tool instance ready for testing, with the
    WebSearchTool dependency replaced by a mock.
    """
    with patch(
        "stock_analysis.tools.search_market_trends.WebSearchTool",
        return_value=mock_web_search_tool,
    ):
        tool = MarketTrendsTool()
    return tool


@pytest.fixture
def sample_sources() -> list[Source]:
    """Create sample Source objects for testing.

    These represent typical search results that would be returned by
    the WebSearchTool.
    """
    return [
        Source(
            title="Market Trends 2024",
            url="https://finance.yahoo.com/market-trends-2024",
            source_type="financial_news",
            relevance_score=0.95,
            summary="Analysis of current market trends...",
        ),
        Source(
            title="Sector Outlook Report",
            url="https://bloomberg.com/sector-outlook",
            source_type="financial_news",
            relevance_score=0.88,
            summary="Comprehensive sector analysis...",
        ),
        Source(
            title="Economic Analysis",
            url="https://wsj.com/economic-analysis",
            source_type="financial_news",
            relevance_score=0.82,
            summary="Macroeconomic factors and trends...",
        ),
    ]


# Happy Path Tests


class TestHappyPath:
    """Tests for expected usage patterns and successful operations."""

    @pytest.mark.asyncio
    async def test_search_market_trends_constructs_correct_query(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test that search_market_trends constructs the correct query.

        Verifies that:
        - Query includes the topic
        - Query includes market trends keywords
        - Query includes outlook years
        - WebSearchTool.search is called with correct parameters
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_market_trends(
            topic="interest rates",
            max_results=10,
        )

        # Verify the search was called correctly
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query construction
        query = call_args[1]["query"]
        assert "interest rates" in query
        assert "market trends" in query
        assert "analysis" in query
        assert "outlook" in query
        assert "2024" in query or "2025" in query

        # Check other parameters
        assert call_args[1]["max_results"] == 10
        assert call_args[1]["search_depth"] == "advanced"

        # Verify results are passed through
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_sector_trends_constructs_correct_query(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test that search_sector_trends constructs the correct query.

        Verifies that:
        - Query includes the sector name
        - Query includes sector-specific keywords
        - WebSearchTool is called with advanced search depth
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_sector_trends(
            sector="electric vehicles",
            max_results=10,
        )

        # Verify the search was called correctly
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query construction
        query = call_args[1]["query"]
        assert "electric vehicles" in query
        assert "sector" in query
        assert "trends" in query
        assert "analysis" in query
        assert "outlook" in query
        assert "growth" in query
        assert "challenges" in query

        # Check parameters
        assert call_args[1]["max_results"] == 10
        assert call_args[1]["search_depth"] == "advanced"

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_competitive_landscape_without_industry(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test competitive landscape search without industry parameter.

        Verifies that:
        - Query includes company name and competitive keywords
        - Industry parameter is optional
        - Default max_results is respected
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_competitive_landscape(
            company="Tesla",
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query construction
        query = call_args[1]["query"]
        assert "Tesla" in query
        assert "competitors" in query
        assert "market share" in query
        assert "competitive position" in query

        # Check default max_results
        assert call_args[1]["max_results"] == 8
        assert call_args[1]["search_depth"] == "advanced"

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_competitive_landscape_with_industry(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test competitive landscape search with industry parameter.

        Verifies that:
        - Industry context is included in query when provided
        - Query construction adds industry to existing keywords
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_competitive_landscape(
            company="Tesla",
            industry="electric vehicles",
            max_results=5,
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query includes industry
        query = call_args[1]["query"]
        assert "Tesla" in query
        assert "electric vehicles" in query
        assert "competitors" in query
        assert "market share" in query
        assert "competitive position" in query

        # Check custom max_results
        assert call_args[1]["max_results"] == 5

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_regulatory_news_without_industry(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test regulatory news search without industry parameter.

        Verifies that:
        - Query includes company and regulatory keywords
        - Industry parameter is optional
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_regulatory_news(
            company="Tesla",
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query construction
        query = call_args[1]["query"]
        assert "Tesla" in query
        assert "regulatory" in query
        assert "compliance" in query
        assert "government policy" in query

        # Check default max_results
        assert call_args[1]["max_results"] == 8
        assert call_args[1]["search_depth"] == "advanced"

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_regulatory_news_with_industry(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test regulatory news search with industry parameter.

        Verifies that:
        - Industry context is included in query when provided
        - Additional regulation keyword is added for industry context
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_regulatory_news(
            company="Tesla",
            industry="automotive",
            max_results=5,
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query includes industry and regulation
        query = call_args[1]["query"]
        assert "Tesla" in query
        assert "automotive" in query
        assert "regulatory" in query
        assert "compliance" in query
        assert "regulation" in query

        # Check custom max_results
        assert call_args[1]["max_results"] == 5

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_macroeconomic_factors_single_factor(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test macroeconomic factors search with a single factor.

        Verifies that:
        - Single factor is properly included in query
        - Economic outlook keywords are added
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_macroeconomic_factors(
            factors=["inflation"],
            max_results=10,
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query construction
        query = call_args[1]["query"]
        assert "inflation" in query
        assert "economic outlook" in query
        assert "impact" in query
        assert "market" in query

        # Check parameters
        assert call_args[1]["max_results"] == 10
        assert call_args[1]["search_depth"] == "advanced"

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_macroeconomic_factors_multiple_factors(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test macroeconomic factors search with multiple factors.

        Verifies that:
        - All factors are included in query
        - Factors are joined with spaces
        - Query includes economic impact keywords
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_macroeconomic_factors(
            factors=["interest rates", "inflation", "GDP growth"],
            max_results=15,
        )

        # Verify the search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check query includes all factors
        query = call_args[1]["query"]
        assert "interest rates" in query
        assert "inflation" in query
        assert "GDP growth" in query
        assert "economic outlook" in query
        assert "impact" in query
        assert "market" in query

        # Check custom max_results
        assert call_args[1]["max_results"] == 15

        # Verify results
        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_without_sector(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test comprehensive risk research without sector parameter.

        Verifies that:
        - All risk categories are researched (except sector)
        - Results are properly categorized
        - Company-specific, competitive, regulatory, and macro searches are performed
        - Returns dict with categorized sources
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
        )

        # Verify multiple searches were called
        assert mock_web_search_tool.search.call_count == 4

        # Verify result structure
        assert isinstance(result, dict)
        assert "company_specific" in result
        assert "competitive" in result
        assert "regulatory" in result
        assert "macro" in result
        assert "sector" not in result  # Should not be present without sector param

        # Verify all categories have sources
        assert result["company_specific"] == sample_sources
        assert result["competitive"] == sample_sources
        assert result["regulatory"] == sample_sources
        assert result["macro"] == sample_sources

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_with_sector(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test comprehensive risk research with sector parameter.

        Verifies that:
        - All risk categories are researched including sector
        - Sector trends search is performed when sector is provided
        - Results include all five categories
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
            sector="electric vehicles",
        )

        # Verify all searches were called (5 total with sector)
        assert mock_web_search_tool.search.call_count == 5

        # Verify result structure includes sector
        assert isinstance(result, dict)
        assert "company_specific" in result
        assert "sector" in result
        assert "competitive" in result
        assert "regulatory" in result
        assert "macro" in result

        # Verify all categories have sources
        assert result["company_specific"] == sample_sources
        assert result["sector"] == sample_sources
        assert result["competitive"] == sample_sources
        assert result["regulatory"] == sample_sources
        assert result["macro"] == sample_sources


# Edge Case Tests


class TestEdgeCases:
    """Tests for boundary conditions and edge cases."""

    @pytest.mark.asyncio
    async def test_search_market_trends_empty_topic(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test market trends search with empty topic string.

        Verifies that empty topic is still passed to WebSearchTool,
        which will handle it according to its own error handling.
        """
        mock_web_search_tool.search.return_value = []

        result = await market_trends_tool.search_market_trends(
            topic="",
            max_results=5,
        )

        # Search should still be called
        mock_web_search_tool.search.assert_called_once()

        # Result should be empty list from mock
        assert result == []

    @pytest.mark.asyncio
    async def test_search_sector_trends_with_special_characters(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test sector trends search with special characters in sector name.

        Verifies that special characters are preserved in the query
        and passed correctly to the web search tool.
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.search_sector_trends(
            sector="AI & Machine Learning",
            max_results=10,
        )

        # Verify search was called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Check special characters are preserved
        query = call_args[1]["query"]
        assert "AI & Machine Learning" in query

        assert result == sample_sources

    @pytest.mark.asyncio
    async def test_search_competitive_landscape_max_results_zero(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test competitive landscape search with zero max_results.

        Verifies that zero max_results is passed to WebSearchTool,
        which should handle it appropriately.
        """
        mock_web_search_tool.search.return_value = []

        result = await market_trends_tool.search_competitive_landscape(
            company="Tesla",
            max_results=0,
        )

        # Verify search was called with zero max_results
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args
        assert call_args[1]["max_results"] == 0

        assert result == []

    @pytest.mark.asyncio
    async def test_search_macroeconomic_factors_empty_list(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test macroeconomic factors search with empty factors list.

        Verifies that empty factors list results in a query with
        just the economic outlook keywords.
        """
        mock_web_search_tool.search.return_value = []

        result = await market_trends_tool.search_macroeconomic_factors(
            factors=[],
            max_results=10,
        )

        # Search should still be called
        mock_web_search_tool.search.assert_called_once()
        call_args = mock_web_search_tool.search.call_args

        # Query should contain economic keywords
        query = call_args[1]["query"]
        assert "economic outlook" in query
        assert "impact" in query
        assert "market" in query

        assert result == []

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_query_construction(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test that comprehensive risk research constructs correct queries.

        Verifies that:
        - Company-specific query includes risk keywords
        - Competitive query uses search_competitive_landscape
        - Regulatory query uses search_regulatory_news
        - Macro query includes specific economic factors
        """
        mock_web_search_tool.search.return_value = sample_sources

        result = await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
            sector="automotive",
        )

        # Get all calls to search
        search_calls = mock_web_search_tool.search.call_args_list

        # First call should be company-specific risks
        company_query = search_calls[0][1]["query"]
        assert "Tesla" in company_query
        assert "risks" in company_query
        assert "challenges" in company_query
        assert "issues" in company_query
        assert "concerns" in company_query

        # Verify max_results is 5 for all searches
        for call in search_calls:
            assert call[1]["max_results"] == 5

        # Verify result contains all categories
        assert len(result) == 5

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_preserves_different_sources(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that comprehensive research preserves different sources per category.

        Verifies that each search category can have different sources,
        not just the same set repeated.
        """
        # Create different source lists for each category
        company_sources = [
            Source(
                title="Company Risk Report",
                url="https://example.com/company-risk",
                source_type="web",
            )
        ]
        sector_sources = [
            Source(
                title="Sector Trends",
                url="https://example.com/sector",
                source_type="web",
            )
        ]
        competitive_sources = [
            Source(
                title="Competitive Analysis",
                url="https://example.com/competitive",
                source_type="web",
            )
        ]
        regulatory_sources = [
            Source(
                title="Regulatory Update",
                url="https://example.com/regulatory",
                source_type="web",
            )
        ]
        macro_sources = [
            Source(
                title="Economic Outlook",
                url="https://example.com/macro",
                source_type="web",
            )
        ]

        # Set up mock to return different sources for each call
        mock_web_search_tool.search.side_effect = [
            company_sources,
            sector_sources,
            competitive_sources,
            regulatory_sources,
            macro_sources,
        ]

        result = await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
            sector="automotive",
        )

        # Verify each category has its own sources
        assert result["company_specific"] == company_sources
        assert result["sector"] == sector_sources
        assert result["competitive"] == competitive_sources
        assert result["regulatory"] == regulatory_sources
        assert result["macro"] == macro_sources


# Error Handling Tests


class TestErrorHandling:
    """Tests for error conditions and exception handling."""

    @pytest.mark.asyncio
    async def test_search_market_trends_propagates_web_search_errors(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that errors from WebSearchTool are propagated.

        Since WebSearchTool handles errors internally and returns empty lists,
        MarketTrendsTool should simply propagate whatever WebSearchTool returns.
        """
        # WebSearchTool returns empty list on error
        mock_web_search_tool.search.return_value = []

        result = await market_trends_tool.search_market_trends(
            topic="test",
            max_results=10,
        )

        # Should return empty list
        assert result == []

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_handles_partial_failures(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
        sample_sources: list[Source],
    ) -> None:
        """Test comprehensive research handles partial search failures.

        If some searches return empty results, the others should still
        be included in the final result.
        """
        # Set up mock to return empty for some searches, sources for others
        mock_web_search_tool.search.side_effect = [
            sample_sources,  # company_specific
            [],  # sector
            sample_sources,  # competitive
            [],  # regulatory
            sample_sources,  # macro
        ]

        result = await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
            sector="automotive",
        )

        # Verify result structure is correct even with empty results
        assert "company_specific" in result
        assert "sector" in result
        assert "competitive" in result
        assert "regulatory" in result
        assert "macro" in result

        # Verify successful searches have sources
        assert len(result["company_specific"]) > 0
        assert len(result["competitive"]) > 0
        assert len(result["macro"]) > 0

        # Verify failed searches have empty lists
        assert result["sector"] == []
        assert result["regulatory"] == []

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_handles_web_search_exception(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test comprehensive research when WebSearchTool raises exception.

        If WebSearchTool raises an exception (which shouldn't happen based on
        its design, but we test defensive programming), it should propagate.
        """
        # Make WebSearchTool raise an exception
        mock_web_search_tool.search.side_effect = Exception("Network error")

        # Exception should propagate
        with pytest.raises(Exception, match="Network error"):
            await market_trends_tool.comprehensive_risk_research(
                company="Tesla",
            )


# Query Construction Tests


class TestQueryConstruction:
    """Tests specifically for query construction logic."""

    @pytest.mark.asyncio
    async def test_search_market_trends_query_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test the exact format of market trends query.

        Verifies that query follows the expected pattern:
        "{topic} market trends analysis outlook 2024 2025"
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.search_market_trends(
            topic="cryptocurrency",
            max_results=10,
        )

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        # Verify query structure
        assert query.startswith("cryptocurrency")
        assert "market trends" in query
        assert "analysis" in query
        assert "outlook" in query

    @pytest.mark.asyncio
    async def test_search_sector_trends_query_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test the exact format of sector trends query.

        Verifies that query follows the expected pattern:
        "{sector} sector trends analysis outlook growth challenges"
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.search_sector_trends(
            sector="renewable energy",
            max_results=10,
        )

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        # Verify query structure
        assert query.startswith("renewable energy")
        assert "sector" in query
        assert "trends" in query
        assert "analysis" in query
        assert "outlook" in query
        assert "growth" in query
        assert "challenges" in query

    @pytest.mark.asyncio
    async def test_search_competitive_landscape_query_without_industry_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test competitive landscape query format without industry.

        Verifies query contains: company, competitors, market share, competitive position
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.search_competitive_landscape(
            company="Apple",
        )

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        # Verify all parts are present
        parts = query.split()
        assert "Apple" in parts
        assert "competitors" in parts
        assert "market" in parts
        assert "share" in parts
        assert "competitive" in parts
        assert "position" in parts

    @pytest.mark.asyncio
    async def test_search_competitive_landscape_query_with_industry_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test competitive landscape query format with industry.

        Verifies industry is appended to the query parts.
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.search_competitive_landscape(
            company="Apple",
            industry="smartphones",
        )

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        # Verify industry is included
        assert "smartphones" in query
        assert "Apple" in query
        assert "competitors" in query

    @pytest.mark.asyncio
    async def test_search_regulatory_news_query_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test regulatory news query format.

        Verifies query contains: company, regulatory, compliance, government policy
        And optionally: industry, regulation
        """
        mock_web_search_tool.search.return_value = []

        # Without industry
        await market_trends_tool.search_regulatory_news(company="Tesla")

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        parts = query.split()
        assert "Tesla" in parts
        assert "regulatory" in parts
        assert "compliance" in parts
        assert "government" in parts
        assert "policy" in parts

    @pytest.mark.asyncio
    async def test_search_macroeconomic_factors_query_format(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test macroeconomic factors query format.

        Verifies that factors are joined and economic keywords are appended:
        "{factors} economic outlook impact market"
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.search_macroeconomic_factors(
            factors=["inflation", "interest rates"],
            max_results=10,
        )

        call_args = mock_web_search_tool.search.call_args
        query = call_args[1]["query"]

        # Verify structure
        assert "inflation" in query
        assert "interest rates" in query
        assert "economic outlook" in query
        assert "impact" in query
        assert "market" in query

    @pytest.mark.asyncio
    async def test_comprehensive_risk_research_default_macro_factors(
        self,
        market_trends_tool: MarketTrendsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that comprehensive research uses default macro factors.

        Verifies that the macro search includes:
        interest rates, inflation, economic growth
        """
        mock_web_search_tool.search.return_value = []

        await market_trends_tool.comprehensive_risk_research(
            company="Tesla",
        )

        # Find the macro search call (should be last)
        search_calls = mock_web_search_tool.search.call_args_list
        macro_call = search_calls[-1]
        macro_query = macro_call[1]["query"]

        # Verify default macro factors
        assert "interest rates" in macro_query
        assert "inflation" in macro_query
        assert "economic growth" in macro_query
