"""Tests for search_financial_news.py.

This test suite verifies the FinancialNewsTool's ability to:
- Search for financial news about companies
- Apply domain filtering to authoritative sources
- Filter results to only news source types (web/financial_news)
- Construct optimized search queries with topics
- Handle recent_only parameter for temporal filtering
- Provide convenience methods for earnings and analyst reports
- Integrate correctly with WebSearchTool
- Handle edge cases (empty inputs, no results)

Design rationale: These tests focus on behavior (the tool's interface promises)
rather than implementation details. The tool wraps WebSearchTool with
financial-news-specific intelligence, so we mock WebSearchTool and verify
that the correct parameters are passed through and results are filtered.
"""

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from stock_analysis.models import Source
from stock_analysis.tools.search_financial_news import FinancialNewsTool

# Fixtures


@pytest.fixture
def mock_config() -> Any:
    """Create a mock configuration object.

    Provides consistent authoritative domains for testing without
    requiring environment variables.
    """
    config = Mock()
    config.get_authoritative_domains.return_value = [
        "yahoo.com",
        "finance.yahoo.com",
        "bloomberg.com",
        "reuters.com",
        "wsj.com",
        "marketwatch.com",
        "sec.gov",
    ]
    return config


@pytest.fixture
def mock_web_search_tool() -> AsyncMock:
    """Create a mock WebSearchTool.

    This allows us to isolate FinancialNewsTool testing from the
    complexity of actual web search API calls.
    """
    mock_tool = AsyncMock()
    return mock_tool


@pytest.fixture
def financial_news_tool(mock_config: Any, mock_web_search_tool: AsyncMock) -> FinancialNewsTool:
    """Create a FinancialNewsTool instance with mocked dependencies.

    This fixture provides a tool ready for testing with both config
    and web search dependencies satisfied.
    """
    with patch("stock_analysis.tools.search_financial_news.get_config", return_value=mock_config):
        with patch(
            "stock_analysis.tools.search_financial_news.WebSearchTool",
            return_value=mock_web_search_tool,
        ):
            tool = FinancialNewsTool()
    return tool


@pytest.fixture
def sample_news_sources() -> list[Source]:
    """Create sample news sources with various source_type values.

    Includes a mix of web, financial_news, pdf, and filing-document sources
    to test filtering behavior.
    """
    return [
        Source(
            title="Tesla Q4 Earnings Beat Expectations",
            url="https://finance.yahoo.com/tesla-earnings-q4",
            source_type="financial_news",
            relevance_score=0.95,
        ),
        Source(
            title="Tesla Stock Analysis Report",
            url="https://bloomberg.com/tesla-stock-analysis",
            source_type="web",
            relevance_score=0.88,
        ),
        Source(
            title="Tesla 10-K Filing 2024",
            url="https://sec.gov/tesla-10k-2024.pdf",
            source_type="filing_document",
            relevance_score=0.85,
        ),
        Source(
            title="Tesla Research Report PDF",
            url="https://research.example.com/tesla-report.pdf",
            source_type="pdf",
            relevance_score=0.80,
        ),
        Source(
            title="Latest Tesla News Update",
            url="https://reuters.com/tesla-news-update",
            source_type="financial_news",
            relevance_score=0.78,
        ),
    ]


@pytest.fixture
def sample_all_web_sources() -> list[Source]:
    """Create sample sources that are all web/financial_news types.

    Used to test scenarios where filtering doesn't remove any results.
    """
    return [
        Source(
            title="Tesla Earnings Report",
            url="https://yahoo.com/tesla-earnings",
            source_type="web",
        ),
        Source(
            title="Tesla Stock News",
            url="https://bloomberg.com/tesla-news",
            source_type="financial_news",
        ),
        Source(
            title="Tesla Market Analysis",
            url="https://reuters.com/tesla-analysis",
            source_type="web",
        ),
    ]


# Happy Path Tests


class TestSearchNews:
    """Tests for the search_news() method with various parameter combinations."""

    @pytest.mark.asyncio
    async def test_basic_search_with_company_only(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_news_sources: list[Source],
    ) -> None:
        """Test basic news search with only company name provided.

        Verifies that:
        - Query is constructed with company name and 'latest news'
        - Authoritative domains are included
        - WebSearchTool is called with correct parameters
        - Results are filtered to only web/financial_news sources
        """
        mock_web_search_tool.search.return_value = sample_news_sources

        result = await financial_news_tool.search_news(company="Tesla")

        # Verify web search was called correctly
        mock_web_search_tool.search.assert_called_once()
        call_kwargs = mock_web_search_tool.search.call_args.kwargs

        assert call_kwargs["query"] == "Tesla latest news"
        assert call_kwargs["max_results"] == 10
        assert call_kwargs["search_depth"] == "advanced"
        assert "yahoo.com" in call_kwargs["include_domains"]
        assert "bloomberg.com" in call_kwargs["include_domains"]

        # Verify filtering: should exclude sec_filing and pdf types
        assert len(result) == 3  # Only web and financial_news sources
        assert all(s.source_type in ["web", "financial_news"] for s in result)

    @pytest.mark.asyncio
    async def test_search_with_single_topic(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test news search with a single topic specified.

        Verifies that topics are incorporated into the search query.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        result = await financial_news_tool.search_news(
            company="Apple",
            topics=["earnings"],
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["query"] == "Apple earnings latest news"

        # All sources should be returned (all are web/financial_news)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_search_with_multiple_topics(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test news search with multiple topics.

        Verifies that all topics are included in query construction.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Microsoft",
            topics=["earnings", "cloud revenue", "AI"],
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        # Topics should be joined into query
        assert "Microsoft" in call_kwargs["query"]
        assert "earnings" in call_kwargs["query"]
        assert "cloud revenue" in call_kwargs["query"]
        assert "AI" in call_kwargs["query"]
        assert "latest news" in call_kwargs["query"]

    @pytest.mark.asyncio
    async def test_search_with_custom_max_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test that max_results parameter is correctly passed through.

        Verifies parameter forwarding to underlying WebSearchTool.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Amazon",
            max_results=5,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["max_results"] == 5

    @pytest.mark.asyncio
    async def test_search_with_recent_only_false(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test search with recent_only=False.

        Verifies that 'latest news' is NOT added to query when recent_only is False.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Netflix",
            recent_only=False,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        # Should only contain company name, no "latest news"
        assert call_kwargs["query"] == "Netflix"

    @pytest.mark.asyncio
    async def test_search_with_recent_only_true_explicit(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test search with recent_only=True explicitly set.

        Verifies that 'latest news' IS added when recent_only is True.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Google",
            recent_only=True,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert "latest news" in call_kwargs["query"]

    @pytest.mark.asyncio
    async def test_search_applies_domain_filtering(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        mock_config: Any,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test that authoritative domains are correctly passed to web search.

        Verifies that the tool restricts searches to authoritative sources.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(company="Meta")

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        expected_domains = mock_config.get_authoritative_domains.return_value

        assert call_kwargs["include_domains"] == expected_domains

    @pytest.mark.asyncio
    async def test_search_uses_advanced_search_depth(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test that search_depth is always set to 'advanced'.

        Verifies that financial news searches use deep search for quality.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(company="Nvidia")

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["search_depth"] == "advanced"


class TestSearchEarningsNews:
    """Tests for the search_earnings_news() convenience method."""

    @pytest.mark.asyncio
    async def test_earnings_news_basic(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test basic earnings news search.

        Verifies that earnings-specific topics are included in the query.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_earnings_news(company="Tesla")

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        query = call_kwargs["query"]

        # Should include company and earnings-related topics
        assert "Tesla" in query
        assert "earnings" in query
        assert "quarterly results" in query
        assert "revenue" in query
        assert "latest news" in query  # recent_only=True by default

    @pytest.mark.asyncio
    async def test_earnings_news_custom_max_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test earnings news search with custom max_results.

        Verifies that max_results parameter is forwarded correctly.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_earnings_news(
            company="Apple",
            max_results=3,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["max_results"] == 3

    @pytest.mark.asyncio
    async def test_earnings_news_returns_filtered_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_news_sources: list[Source],
    ) -> None:
        """Test that earnings news results are filtered to web/financial_news.

        Verifies that non-news sources (PDFs, SEC filings) are excluded.
        """
        mock_web_search_tool.search.return_value = sample_news_sources

        result = await financial_news_tool.search_earnings_news(company="Microsoft")

        # Should filter out sec_filing and pdf types
        assert len(result) == 3
        assert all(s.source_type in ["web", "financial_news"] for s in result)


class TestSearchAnalystReports:
    """Tests for the search_analyst_reports() convenience method."""

    @pytest.mark.asyncio
    async def test_analyst_reports_basic(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test basic analyst reports search.

        Verifies that analyst-specific topics are included in the query.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_analyst_reports(company="Amazon")

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        query = call_kwargs["query"]

        # Should include company and analyst-related topics
        assert "Amazon" in query
        assert "analyst rating" in query
        assert "price target" in query
        assert "stock analysis" in query
        assert "latest news" in query

    @pytest.mark.asyncio
    async def test_analyst_reports_custom_max_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test analyst reports search with custom max_results.

        Verifies parameter forwarding.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_analyst_reports(
            company="Google",
            max_results=7,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["max_results"] == 7

    @pytest.mark.asyncio
    async def test_analyst_reports_returns_filtered_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_news_sources: list[Source],
    ) -> None:
        """Test that analyst report results are filtered correctly.

        Verifies filtering to web/financial_news source types.
        """
        mock_web_search_tool.search.return_value = sample_news_sources

        result = await financial_news_tool.search_analyst_reports(company="Netflix")

        # Should only include web and financial_news types
        assert len(result) == 3
        assert all(s.source_type in ["web", "financial_news"] for s in result)


# Edge Case Tests


class TestEdgeCases:
    """Tests for boundary conditions and edge cases."""

    @pytest.mark.asyncio
    async def test_search_with_empty_company_name(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test search with empty company name.

        The tool should still call web search (which may handle it),
        and return whatever results come back after filtering.
        """
        mock_web_search_tool.search.return_value = []

        result = await financial_news_tool.search_news(company="")

        # Should still call web search
        mock_web_search_tool.search.assert_called_once()
        assert result == []

    @pytest.mark.asyncio
    async def test_search_with_no_results_from_web_search(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test behavior when web search returns no results.

        Verifies graceful handling of empty result sets.
        """
        mock_web_search_tool.search.return_value = []

        result = await financial_news_tool.search_news(company="NonexistentCompany")

        assert result == []

    @pytest.mark.asyncio
    async def test_search_with_all_non_news_sources(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test filtering when all results are non-news source types.

        Verifies that filtering can reduce results to empty list.
        """
        non_news_sources = [
            Source(
                title="PDF Report",
                url="https://example.com/report.pdf",
                source_type="pdf",
            ),
            Source(
                title="SEC Filing",
                url="https://sec.gov/filing",
                source_type="filing_document",
            ),
            Source(
                title="Research Paper",
                url="https://example.com/paper",
                source_type="academic",
            ),
        ]
        mock_web_search_tool.search.return_value = non_news_sources

        result = await financial_news_tool.search_news(company="SomeCompany")

        # All should be filtered out
        assert result == []

    @pytest.mark.asyncio
    async def test_search_with_empty_topics_list(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test search with explicitly empty topics list.

        Verifies that empty topics list behaves same as None (no topics added).
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Walmart",
            topics=[],
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        # Should just be company + latest news
        assert call_kwargs["query"] == "Walmart latest news"

    @pytest.mark.asyncio
    async def test_search_with_max_results_zero(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test search with max_results=0.

        Verifies that parameter is passed through (web search may handle it).
        """
        mock_web_search_tool.search.return_value = []

        _ = await financial_news_tool.search_news(
            company="Target",
            max_results=0,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["max_results"] == 0

    @pytest.mark.asyncio
    async def test_search_with_very_large_max_results(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_all_web_sources: list[Source],
    ) -> None:
        """Test search with very large max_results value.

        Verifies that large values are passed through without issue.
        """
        mock_web_search_tool.search.return_value = sample_all_web_sources

        _ = await financial_news_tool.search_news(
            company="Intel",
            max_results=1000,
        )

        call_kwargs = mock_web_search_tool.search.call_args.kwargs
        assert call_kwargs["max_results"] == 1000

    @pytest.mark.asyncio
    async def test_search_preserves_source_metadata(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that source metadata is preserved through filtering.

        Verifies that filtering doesn't lose important source attributes.
        """
        sources_with_metadata = [
            Source(
                title="Test Article",
                url="https://yahoo.com/article",
                source_type="financial_news",
                relevance_score=0.95,
                summary="Test summary content",
                authors=["John Doe"],
            ),
        ]
        mock_web_search_tool.search.return_value = sources_with_metadata

        result = await financial_news_tool.search_news(company="Oracle")

        assert len(result) == 1
        assert result[0].title == "Test Article"
        assert result[0].relevance_score == 0.95
        assert result[0].summary == "Test summary content"
        assert result[0].authors == ["John Doe"]


# Source Type Filtering Tests


class TestSourceTypeFiltering:
    """Tests specifically focused on source_type filtering behavior."""

    @pytest.mark.asyncio
    async def test_filters_include_web_type(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that 'web' source_type is included in results.

        Verifies that generic web sources pass the filter.
        """
        sources = [
            Source(
                title="Web Article",
                url="https://example.com/article",
                source_type="web",
            ),
        ]
        mock_web_search_tool.search.return_value = sources

        result = await financial_news_tool.search_news(company="Cisco")

        assert len(result) == 1
        assert result[0].source_type == "web"

    @pytest.mark.asyncio
    async def test_filters_include_financial_news_type(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that 'financial_news' source_type is included in results.

        Verifies that financial news sources pass the filter.
        """
        sources = [
            Source(
                title="Financial News",
                url="https://bloomberg.com/news",
                source_type="financial_news",
            ),
        ]
        mock_web_search_tool.search.return_value = sources

        result = await financial_news_tool.search_news(company="Adobe")

        assert len(result) == 1
        assert result[0].source_type == "financial_news"

    @pytest.mark.asyncio
    async def test_filters_exclude_pdf_type(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that 'pdf' source_type is excluded from results.

        Verifies that PDF sources are filtered out.
        """
        sources = [
            Source(
                title="PDF Document",
                url="https://example.com/doc.pdf",
                source_type="pdf",
            ),
        ]
        mock_web_search_tool.search.return_value = sources

        result = await financial_news_tool.search_news(company="SAP")

        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_filters_exclude_sec_filing_type(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that 'sec_filing' source_type is excluded from results.

        Verifies that SEC filings are filtered out (not considered news).
        """
        sources = [
            Source(
                title="10-K Filing",
                url=(
                    "https://www.sec.gov/Archives/edgar/data/320193/"
                    "000032019324000123/aapl-20240928.htm"
                ),
                source_type="sec_filing",
                form="10-K",
                filed_date="2024-11-01",
                period_end="2024-09-28",
                cik="320193",
                accession_number="0000320193-24-000123",
                primary_document="aapl-20240928.htm",
            ),
        ]
        mock_web_search_tool.search.return_value = sources

        result = await financial_news_tool.search_news(company="IBM")

        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_filters_exclude_unknown_types(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
    ) -> None:
        """Test that unknown source types are excluded.

        Verifies that only explicitly allowed types pass through.
        """
        sources = [
            Source(
                title="Academic Paper",
                url="https://example.com/paper",
                source_type="academic",
            ),
            Source(
                title="Book",
                url="https://example.com/book",
                source_type="book",
            ),
        ]
        mock_web_search_tool.search.return_value = sources

        result = await financial_news_tool.search_news(company="HP")

        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_filters_mixed_types_correctly(
        self,
        financial_news_tool: FinancialNewsTool,
        mock_web_search_tool: AsyncMock,
        sample_news_sources: list[Source],
    ) -> None:
        """Test filtering with mixed source types.

        Verifies correct filtering when results contain multiple types.
        This is a comprehensive test using the sample_news_sources fixture.
        """
        mock_web_search_tool.search.return_value = sample_news_sources

        result = await financial_news_tool.search_news(company="Dell")

        # Should have 3 results: 2 financial_news + 1 web (excludes pdf and sec_filing)
        assert len(result) == 3

        result_types = {s.source_type for s in result}
        assert result_types == {"web", "financial_news"}
