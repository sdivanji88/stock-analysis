"""Tests for web_search.py.

This test suite verifies the WebSearchTool's ability to:
- Perform web searches via the Tavily API
- Parse API responses into Source objects
- Deduplicate results by URL
- Filter results by domain (include/exclude)
- Handle errors gracefully (HTTP errors, timeouts, API failures)
- Provide convenience methods for financial news searches

Design rationale: These tests focus on behavior (what the tool promises to do)
rather than implementation details. If the internal structure changes but the
interface behavior remains the same, these tests should still pass.
"""

from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from stock_analysis.models import Source
from stock_analysis.tools.web_search import SearchResult, WebSearchTool

# Fixtures


@pytest.fixture
def mock_config() -> Any:
    """Create a mock configuration object.

    This fixture provides consistent test configuration without needing
    environment variables. Isolates tests from external configuration changes.
    """
    config = Mock()
    config.tavily_api_key = "test_api_key_12345"
    config.timeout_seconds = 30
    config.get_authoritative_domains.return_value = [
        "yahoo.com",
        "bloomberg.com",
        "reuters.com",
        "wsj.com",
    ]
    return config


@pytest.fixture
def web_search_tool(mock_config: Any) -> WebSearchTool:
    """Create a WebSearchTool instance with mocked configuration.

    This fixture provides a tool instance ready for testing, with
    configuration dependency already satisfied.
    """
    with patch("stock_analysis.tools.web_search.get_config", return_value=mock_config):
        tool = WebSearchTool()
    return tool


@pytest.fixture
def sample_tavily_response() -> dict[str, Any]:
    """Create a sample Tavily API response.

    This represents a typical successful response from Tavily's search API,
    including multiple results with varying metadata completeness.
    """
    return {
        "results": [
            {
                "title": "Tesla Q4 2024 Earnings Report",
                "url": "https://finance.yahoo.com/tesla-earnings-q4-2024",
                "content": "Tesla reported strong Q4 2024 earnings...",
                "score": 0.95,
                "published_date": "2024-01-15T10:30:00Z",
            },
            {
                "title": "Tesla Stock Analysis",
                "url": "https://bloomberg.com/tesla-analysis",
                "content": "Analysis of Tesla's market position...",
                "score": 0.87,
                "published_date": "2024-01-14T15:45:00Z",
            },
            {
                "title": "Electric Vehicle Market Trends",
                "url": "https://example.com/ev-trends",
                "content": "Overview of EV market dynamics...",
                "score": 0.72,
            },
        ]
    }


@pytest.fixture
def sample_tavily_response_with_duplicates() -> dict[str, Any]:
    """Create a Tavily API response containing duplicate URLs.

    This tests the deduplication logic by including the same URL
    with different trailing slashes and case variations.
    """
    return {
        "results": [
            {
                "title": "Tesla Analysis",
                "url": "https://example.com/tesla-analysis",
                "content": "First instance",
                "score": 0.95,
            },
            {
                "title": "Tesla Analysis (duplicate)",
                "url": "https://example.com/tesla-analysis/",  # Trailing slash
                "content": "Duplicate instance",
                "score": 0.90,
            },
            {
                "title": "Tesla Analysis (case variation)",
                "url": "https://EXAMPLE.com/tesla-analysis",  # Different case
                "content": "Another duplicate",
                "score": 0.85,
            },
            {
                "title": "Different Article",
                "url": "https://example.com/different-article",
                "content": "Unique content",
                "score": 0.80,
            },
        ]
    }


@pytest.fixture
def sample_tavily_response_with_sec_filing() -> dict[str, Any]:
    """Create a Tavily response including an SEC filing.

    Tests source type determination for regulatory filings.
    """
    return {
        "results": [
            {
                "title": "Tesla 10-K Annual Report 2024",
                "url": "https://www.sec.gov/edgar/browse/?CIK=1318605",
                "content": "Annual report filing...",
                "score": 0.98,
                "published_date": "2024-02-01T00:00:00Z",
            },
            {
                "title": "Tesla Financial Analysis PDF",
                "url": "https://example.com/tesla-analysis.pdf",
                "content": "PDF analysis document...",
                "score": 0.85,
            },
        ]
    }


# Happy Path Tests


class TestHappyPath:
    """Tests for expected usage patterns and successful operations."""

    @pytest.mark.asyncio
    async def test_successful_search_returns_sources(
        self, web_search_tool: WebSearchTool, sample_tavily_response: dict[str, Any]
    ) -> None:
        """Test that a successful search returns properly formatted Source objects.

        Verifies that:
        - API response is correctly parsed
        - Source objects contain expected data
        - Relevance scores are preserved
        - Results are returned in order
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla Q4 2024 earnings")

            assert len(results) == 3
            assert all(isinstance(source, Source) for source in results)
            assert results[0].title == "Tesla Q4 2024 Earnings Report"
            assert results[0].url == "https://finance.yahoo.com/tesla-earnings-q4-2024"
            assert results[0].relevance_score == 0.95
            assert results[0].source_type == "financial_news"

    @pytest.mark.asyncio
    async def test_search_with_max_results_limit(
        self, web_search_tool: WebSearchTool, sample_tavily_response: dict[str, Any]
    ) -> None:
        """Test that max_results parameter correctly limits returned sources.

        Even if Tavily returns more results, we should only return up to
        max_results items.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla", max_results=2)

            assert len(results) == 2
            # Should return the highest-scored results first
            assert results[0].relevance_score == 0.95
            assert results[1].relevance_score == 0.87

    @pytest.mark.asyncio
    async def test_search_with_domain_filters(self, web_search_tool: WebSearchTool) -> None:
        """Test that include_domains and exclude_domains are passed to API.

        Verifies that domain filtering parameters are correctly included
        in the Tavily API request payload.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value={"results": []})
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            await web_search_tool.search(
                "Tesla",
                include_domains=["yahoo.com", "bloomberg.com"],
                exclude_domains=["example.com"],
            )

            # Verify the API call included domain filters
            call_args = mock_client.post.call_args
            payload = call_args[1]["json"]

            assert "include_domains" in payload
            assert payload["include_domains"] == ["yahoo.com", "bloomberg.com"]
            assert "exclude_domains" in payload
            assert payload["exclude_domains"] == ["example.com"]

    @pytest.mark.asyncio
    async def test_search_with_publication_dates(
        self, web_search_tool: WebSearchTool, sample_tavily_response: dict[str, Any]
    ) -> None:
        """Test that publication dates are correctly parsed from ISO format.

        Verifies datetime parsing handles ISO 8601 format with Z suffix.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            assert results[0].publication_date is not None
            assert isinstance(results[0].publication_date, datetime)
            assert results[0].publication_date.year == 2024
            assert results[0].publication_date.month == 1
            assert results[0].publication_date.day == 15

    @pytest.mark.asyncio
    async def test_search_financial_news_uses_authoritative_domains(
        self, web_search_tool: WebSearchTool, sample_tavily_response: dict[str, Any]
    ) -> None:
        """Test that search_financial_news restricts to authoritative domains.

        This convenience method should automatically filter to high-quality
        financial news sources without requiring the caller to specify domains.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            await web_search_tool.search_financial_news("Tesla", max_results=10)

            # Verify domain filtering was applied
            call_args = mock_client.post.call_args
            payload = call_args[1]["json"]

            assert "include_domains" in payload
            assert "yahoo.com" in payload["include_domains"]
            assert "bloomberg.com" in payload["include_domains"]

            # Verify search query was enhanced
            assert "stock analysis news earnings" in payload["query"]
            assert "Tesla" in payload["query"]


# Edge Case Tests


class TestEdgeCases:
    """Tests for boundary conditions and edge cases."""

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test that empty or whitespace-only queries return empty list.

        Following "define errors out of existence" principle - no exception
        is raised, just an empty result set.
        """
        results = await web_search_tool.search("")
        assert results == []

        results = await web_search_tool.search("   ")
        assert results == []

    @pytest.mark.asyncio
    async def test_no_results_from_api_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test handling of API responses with no results.

        Tavily may return an empty results array for very specific queries.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value={"results": []})
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("extremely specific query 12345")

            assert results == []

    @pytest.mark.asyncio
    async def test_deduplication_removes_duplicate_urls(
        self, web_search_tool: WebSearchTool, sample_tavily_response_with_duplicates: dict[str, Any]
    ) -> None:
        """Test that duplicate URLs are removed, keeping highest-scored version.

        Deduplication should handle:
        - Trailing slashes
        - Case differences in domain/path
        - Keeping the first (highest-scored) occurrence
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response_with_duplicates)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            # Should have only 2 unique URLs
            assert len(results) == 2

            # First result should be the highest-scored one
            assert results[0].title == "Tesla Analysis"
            assert results[0].relevance_score == 0.95

            # Second result should be the different article
            assert results[1].title == "Different Article"
            assert results[1].url == "https://example.com/different-article"

    @pytest.mark.asyncio
    async def test_missing_optional_fields_handled_gracefully(self, web_search_tool: WebSearchTool) -> None:
        """Test that results missing optional fields are parsed correctly.

        Not all Tavily results include publication_date or score.
        These should default to None/0.0 without causing errors.
        """
        response_missing_fields = {
            "results": [
                {
                    "title": "Article Without Metadata",
                    "url": "https://example.com/article",
                    "content": "Content here",
                    # Missing: score, published_date
                }
            ]
        }

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=response_missing_fields)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("query")

            assert len(results) == 1
            assert results[0].title == "Article Without Metadata"
            assert results[0].publication_date is None
            assert results[0].relevance_score == 0.0

    @pytest.mark.asyncio
    async def test_malformed_date_does_not_crash(self, web_search_tool: WebSearchTool) -> None:
        """Test that malformed publication dates are handled gracefully.

        If date parsing fails, the source should still be created with
        publication_date set to None.
        """
        response_bad_date = {
            "results": [
                {
                    "title": "Article With Bad Date",
                    "url": "https://example.com/article",
                    "content": "Content",
                    "score": 0.85,
                    "published_date": "not-a-valid-date",
                }
            ]
        }

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=response_bad_date)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("query")

            assert len(results) == 1
            assert results[0].publication_date is None

    @pytest.mark.asyncio
    async def test_sec_hosted_search_result_is_not_labelled_as_a_filing(
        self, web_search_tool: WebSearchTool, sample_tavily_response_with_sec_filing: dict[str, Any]
    ) -> None:
        """Search results cannot establish the SEC provenance required for filings.

        The official EDGAR metadata boundary is the only producer of ``sec_filing`` sources.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response_with_sec_filing)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla 10-K")

            assert results[0].source_type == "web"
            assert "sec.gov" in results[0].url

    @pytest.mark.asyncio
    async def test_source_type_determination_pdf(
        self, web_search_tool: WebSearchTool, sample_tavily_response_with_sec_filing: dict[str, Any]
    ) -> None:
        """Test that PDF files are correctly identified.

        URLs ending with '.pdf' should be classified as 'pdf'.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response_with_sec_filing)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla analysis")

            # Second result is the PDF
            assert results[1].source_type == "pdf"
            assert results[1].url.endswith(".pdf")

    @pytest.mark.asyncio
    async def test_source_type_determination_financial_news(
        self, web_search_tool: WebSearchTool, sample_tavily_response: dict[str, Any]
    ) -> None:
        """Test that financial news sites are correctly identified.

        URLs from yahoo.com, bloomberg.com, reuters.com, wsj.com should
        be classified as 'financial_news'.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=sample_tavily_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            # First two results are from financial news sites
            assert results[0].source_type == "financial_news"  # yahoo.com
            assert results[1].source_type == "financial_news"  # bloomberg.com
            # Third result is from example.com, should be 'web'
            assert results[2].source_type == "web"


# Error Handling Tests


class TestErrorHandling:
    """Tests for error conditions and exception handling."""

    @pytest.mark.asyncio
    async def test_http_error_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test that HTTP errors return empty list instead of raising exception.

        Following "define errors out of existence" - the caller doesn't need
        to handle exceptions, they just get an empty result set.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.raise_for_status = Mock(
                side_effect=httpx.HTTPStatusError(
                    "API Error",
                    request=Mock(),
                    response=Mock(status_code=429),
                )
            )

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            assert results == []

    @pytest.mark.asyncio
    async def test_timeout_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test that timeout exceptions return empty list.

        Network timeouts should not crash the application - gracefully
        return empty results instead.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post.side_effect = httpx.TimeoutException("Request timeout")
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            assert results == []

    @pytest.mark.asyncio
    async def test_network_error_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test that network errors return empty list.

        Generic network failures (DNS, connection errors) should be handled
        gracefully.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.post.side_effect = httpx.NetworkError("Network unreachable")
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            assert results == []

    @pytest.mark.asyncio
    async def test_malformed_json_response_returns_empty_list(self, web_search_tool: WebSearchTool) -> None:
        """Test that malformed JSON responses are handled gracefully.

        If Tavily returns invalid JSON, we should log the error and
        return empty results rather than crashing.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(side_effect=ValueError("Invalid JSON"))
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            assert results == []

    @pytest.mark.asyncio
    async def test_unexpected_api_response_structure(self, web_search_tool: WebSearchTool) -> None:
        """Test handling of API responses with unexpected structure.

        If Tavily changes their API format, we should handle it gracefully
        rather than crashing.
        """
        unexpected_response = {
            "data": [],  # Expected 'results', got 'data'
            "status": "success",
        }

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=unexpected_response)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            # Should return empty list when 'results' key is missing
            assert results == []

    @pytest.mark.asyncio
    async def test_partial_result_parsing_failure_continues(self, web_search_tool: WebSearchTool) -> None:
        """Test that parsing failures on individual results don't stop processing.

        If one result in the list fails to parse, we should log it and
        continue processing remaining results.
        """
        response_with_bad_result = {
            "results": [
                {
                    "title": "Good Result",
                    "url": "https://example.com/good",
                    "content": "Valid content",
                    "score": 0.95,
                },
                {
                    "title": None,  # This will cause parsing to fail
                    "url": None,
                    "content": "Bad content",
                    "score": "not-a-number",
                },
                {
                    "title": "Another Good Result",
                    "url": "https://example.com/good2",
                    "content": "More valid content",
                    "score": 0.85,
                },
            ]
        }

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value=response_with_bad_result)
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await web_search_tool.search("Tesla")

            # Should have parsed 2 good results, skipped 1 bad result
            assert len(results) == 2
            assert results[0].title == "Good Result"
            assert results[1].title == "Another Good Result"


# Integration-Style Tests


class TestAPIIntegration:
    """Tests verifying correct API request construction."""

    @pytest.mark.asyncio
    async def test_api_request_includes_all_required_fields(self, web_search_tool: WebSearchTool) -> None:
        """Test that API requests include all required Tavily fields.

        Verifies the payload structure matches Tavily's API specification.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value={"results": []})
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            await web_search_tool.search(
                query="Tesla earnings",
                max_results=5,
                search_depth="basic",
            )

            # Verify API call structure
            call_args = mock_client.post.call_args
            assert call_args[0][0] == "https://api.tavily.com/search"

            payload = call_args[1]["json"]
            assert payload["api_key"] == "test_api_key_12345"
            assert payload["query"] == "Tesla earnings"
            assert payload["max_results"] == 5
            assert payload["search_depth"] == "basic"
            assert payload["include_answer"] is False
            assert payload["include_raw_content"] is False

    @pytest.mark.asyncio
    async def test_timeout_configuration_applied(self, web_search_tool: WebSearchTool) -> None:
        """Test that configured timeout is applied to HTTP client.

        Verifies that the timeout from configuration is properly passed
        to the httpx.AsyncClient.
        """
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.json = Mock(return_value={"results": []})
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            await web_search_tool.search("Tesla")

            # Verify timeout was passed to AsyncClient constructor
            assert mock_client_class.call_args[1]["timeout"] == 30


# Model Validation Tests


class TestSearchResultModel:
    """Tests for the SearchResult Pydantic model."""

    def test_search_result_creation_with_all_fields(self) -> None:
        """Test creating SearchResult with all fields populated."""
        result = SearchResult(
            title="Test Article",
            url="https://example.com/article",
            content="Article content here",
            score=0.85,
            published_date="2024-01-15T10:30:00Z",
        )

        assert result.title == "Test Article"
        assert result.url == "https://example.com/article"
        assert result.content == "Article content here"
        assert result.score == 0.85
        assert result.published_date == "2024-01-15T10:30:00Z"

    def test_search_result_score_validation(self) -> None:
        """Test that score is validated to be between 0.0 and 1.0."""
        # Valid scores
        SearchResult(
            title="Test",
            url="https://example.com",
            content="content",
            score=0.0,
        )
        SearchResult(
            title="Test",
            url="https://example.com",
            content="content",
            score=1.0,
        )

        # Invalid scores should raise validation error
        with pytest.raises(ValueError):
            SearchResult(
                title="Test",
                url="https://example.com",
                content="content",
                score=1.5,
            )

        with pytest.raises(ValueError):
            SearchResult(
                title="Test",
                url="https://example.com",
                content="content",
                score=-0.1,
            )

    def test_search_result_optional_published_date(self) -> None:
        """Test that published_date is optional."""
        result = SearchResult(
            title="Test",
            url="https://example.com",
            content="content",
            score=0.85,
            # published_date omitted
        )

        assert result.published_date is None
