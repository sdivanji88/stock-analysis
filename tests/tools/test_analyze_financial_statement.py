"""Tests for analyze_financial_statement.py.

This test suite verifies the FinancialStatementTool's ability to:
- Retrieve SEC filings (10-K, 10-Q, S-1, etc.) via web search
- Fetch and parse HTML content from SEC filings
- Extract and parse PDF content from SEC filings
- Extract filing periods from titles
- Extract key sections (Business, Risk Factors, MD&A, Financial Statements)
- Handle HTTP errors, timeouts, and malformed content gracefully
- Limit content length to stay within LLM context limits (50k characters)
- Provide convenience methods for annual and quarterly reports

Design rationale: These tests focus on behavior (what the tool promises to do)
rather than implementation details. Mocks are used for external dependencies
(httpx, pypdf, web search) to isolate the unit under test.
"""

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from stock_analysis.models import Source
from stock_analysis.tools.analyze_financial_statement import (
    FilingDocument,
    FinancialStatementTool,
)

# Fixtures


@pytest.fixture
def mock_config() -> Any:
    """Create a mock configuration object.

    This fixture provides consistent test configuration without needing
    environment variables. Isolates tests from external configuration changes.
    """
    config = Mock()
    config.timeout_seconds = 30
    return config


@pytest.fixture
def mock_web_search() -> Any:
    """Create a mock WebSearchTool for testing.

    This fixture mocks the web search dependency used to find SEC filings,
    allowing us to test the financial statement tool in isolation.
    """
    mock_search = AsyncMock()
    return mock_search


@pytest.fixture
def financial_statement_tool(mock_config: Any, mock_web_search: Any) -> FinancialStatementTool:
    """Create a FinancialStatementTool instance with mocked dependencies.

    This fixture provides a tool instance ready for testing, with
    configuration and web search dependencies already satisfied.
    """
    with patch("stock_analysis.tools.analyze_financial_statement.get_config", return_value=mock_config):
        with patch("stock_analysis.tools.analyze_financial_statement.WebSearchTool", return_value=mock_web_search):
            tool = FinancialStatementTool()
    return tool


@pytest.fixture
def sample_sec_filing_sources() -> list[Source]:
    """Create sample SEC filing sources from web search.

    This represents typical search results from looking for SEC filings,
    including both HTML and PDF formats.
    """
    return [
        Source(
            title="Tesla Inc. - 10-K Annual Report - Q4 2024",
            url="https://www.sec.gov/Archives/edgar/data/1318605/0001628280-24-00001.htm",
            source_type="web",
            relevance_score=0.98,
        ),
        Source(
            title="Tesla Inc. - 10-Q Quarterly Report - Q3 2024",
            url="https://www.sec.gov/Archives/edgar/data/1318605/0001628280-24-00002.html",
            source_type="web",
            relevance_score=0.95,
        ),
        Source(
            title="Tesla Inc. - 10-Q Q2 2024",
            url="https://www.sec.gov/Archives/edgar/data/1318605/0001628280-24-00003.pdf",
            source_type="web",
            relevance_score=0.92,
        ),
    ]


@pytest.fixture
def sample_html_filing_content() -> str:
    """Create sample HTML content from an SEC filing.

    This represents a simplified version of actual SEC filing HTML,
    including common sections and structure.
    """
    return """
    <html>
    <head><title>Tesla Inc. 10-K</title></head>
    <body>
        <script>console.log('analytics');</script>
        <style>.header { color: blue; }</style>

        <h1>ITEM 1. BUSINESS</h1>
        <p>Tesla, Inc. is an American multinational automotive and clean energy company.
        We design, develop, manufacture, sell and lease high-performance fully electric
        vehicles and energy generation and storage systems.</p>

        <h1>ITEM 1A. RISK FACTORS</h1>
        <p>Our business is subject to numerous risks and uncertainties, including those
        highlighted in this section. Competition in the automotive industry is intense.
        Changes in government incentives for electric vehicles could materially impact demand.</p>

        <h1>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS</h1>
        <p>During fiscal year 2024, we achieved record deliveries of 1.8 million vehicles
        globally, representing a 38% increase year-over-year. Revenue increased to $96.8
        billion, up from $81.5 billion in 2023.</p>

        <h1>ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA</h1>
        <p>CONSOLIDATED BALANCE SHEETS</p>
        <table>
            <tr><td>Total Assets</td><td>$96.5 billion</td></tr>
            <tr><td>Total Liabilities</td><td>$42.3 billion</td></tr>
        </table>

        <p>CONSOLIDATED STATEMENTS OF OPERATIONS</p>
        <table>
            <tr><td>Revenue</td><td>$96.8 billion</td></tr>
            <tr><td>Net Income</td><td>$15.0 billion</td></tr>
        </table>

        <p>CONSOLIDATED STATEMENTS OF CASH FLOWS</p>
        <table>
            <tr><td>Operating Cash Flow</td><td>$13.7 billion</td></tr>
        </table>
    </body>
    </html>
    """


@pytest.fixture
def sample_html_filing_content_minimal() -> str:
    """Create minimal HTML content without section headers.

    This tests the fallback behavior when key sections cannot be identified.
    """
    return """
    <html>
    <head><title>Filing</title></head>
    <body>
        <p>This is a simple filing without standard section headers.
        It contains some financial data but not in the standard format.</p>
    </body>
    </html>
    """


@pytest.fixture
def sample_pdf_content() -> bytes:
    """Create sample PDF content for testing.

    This is a minimal valid PDF that can be parsed by pypdf.
    In real tests, we'll mock the PDF parsing anyway.
    """
    # Minimal PDF header
    pdf_content = b"""%PDF-1.4
1 0 obj
<<
/Type /Catalog
/Pages 2 0 R
>>
endobj
2 0 obj
<<
/Type /Pages
/Kids [3 0 R]
/Count 1
>>
endobj
3 0 obj
<<
/Type /Page
/Parent 2 0 R
/Resources <<
/Font <<
/F1 <<
/Type /Font
/Subtype /Type1
/BaseFont /Helvetica
>>
>>
>>
/MediaBox [0 0 612 792]
/Contents 4 0 R
>>
endobj
4 0 obj
<<
/Length 44
>>
stream
BT
/F1 12 Tf
100 700 Td
(ITEM 1. BUSINESS) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000315 00000 n
trailer
<<
/Size 5
/Root 1 0 R
>>
startxref
408
%%EOF
"""
    return pdf_content


# Happy Path Tests


class TestHappyPath:
    """Tests for expected usage patterns and successful operations."""

    @pytest.mark.asyncio
    async def test_get_recent_filings_returns_sources_with_content(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_sec_filing_sources: list[Source],
        sample_html_filing_content: str,
    ) -> None:
        """Test that get_recent_filings returns SEC filings with content.

        Verifies that:
        - Web search is called with correct query
        - Filings are filtered to HTML/PDF documents
        - Content is fetched and added to sources
        - Source type is set to 'sec_filing'
        """
        # Mock web search to return SEC filing sources
        financial_statement_tool.web_search.search = AsyncMock(  # type: ignore[method-assign]
            return_value=sample_sec_filing_sources
        )

        # Mock HTTP client to return HTML content
        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = sample_html_filing_content
            mock_response.content = b""
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await financial_statement_tool.get_recent_filings("TSLA", max_results=3)

            # Verify web search was called correctly
            financial_statement_tool.web_search.search.assert_called_once()
            call_args = financial_statement_tool.web_search.search.call_args
            assert "TSLA" in call_args[1]["query"]
            assert "10-K" in call_args[1]["query"] or "10-Q" in call_args[1]["query"]
            assert "sec.gov" in call_args[1]["include_domains"]

            # Verify results
            assert len(results) > 0
            assert all(isinstance(source, Source) for source in results)

            # Verify first source has content
            assert results[0].source_type == "sec_filing"
            assert results[0].summary is not None
            assert len(results[0].summary) > 0

    @pytest.mark.asyncio
    async def test_get_annual_reports_filters_to_10k(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that get_annual_reports only requests 10-K filings.

        This convenience method should automatically filter to annual reports.
        """
        financial_statement_tool.web_search.search = AsyncMock(return_value=[])  # type: ignore[method-assign]

        await financial_statement_tool.get_annual_reports("TSLA", max_results=3)

        # Verify web search was called with 10-K filing type
        call_args = financial_statement_tool.web_search.search.call_args
        assert "10-K" in call_args[1]["query"]
        assert "10-Q" not in call_args[1]["query"]

    @pytest.mark.asyncio
    async def test_get_quarterly_reports_filters_to_10q(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that get_quarterly_reports only requests 10-Q filings.

        This convenience method should automatically filter to quarterly reports.
        """
        financial_statement_tool.web_search.search = AsyncMock(return_value=[])  # type: ignore[method-assign]

        await financial_statement_tool.get_quarterly_reports("TSLA", max_results=4)

        # Verify web search was called with 10-Q filing type
        call_args = financial_statement_tool.web_search.search.call_args
        assert "10-Q" in call_args[1]["query"]
        assert "10-K" not in call_args[1]["query"]

    @pytest.mark.asyncio
    async def test_fetch_filing_content_html_format(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content: str,
    ) -> None:
        """Test that HTML filing content is correctly fetched and extracted.

        Verifies:
        - HTTP request succeeds
        - HTML is parsed with BeautifulSoup
        - Script and style tags are removed
        - Text content is extracted and cleaned
        """
        url = "https://www.sec.gov/Archives/edgar/data/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = sample_html_filing_content
            mock_response.headers = {"content-type": "text/html; charset=utf-8"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is not None
            assert len(content) > 0
            # Verify script and style tags were removed
            assert "console.log" not in content
            assert "color: blue" not in content
            # Verify actual content is present
            assert "BUSINESS" in content or "Business" in content

    @pytest.mark.asyncio
    async def test_fetch_filing_content_pdf_format(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that PDF filing content is correctly fetched and extracted.

        Verifies:
        - PDF content type is detected
        - pypdf library is used to extract text
        - Text content is returned
        """
        url = "https://www.sec.gov/Archives/edgar/data/test.pdf"

        # Mock PDF content
        pdf_bytes = b"%PDF-1.4 test content"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.content = pdf_bytes
            mock_response.headers = {"content-type": "application/pdf"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            # Mock pypdf PdfReader - need to patch where it's imported (inside the method)
            with patch("pypdf.PdfReader") as mock_pdf:
                mock_page = Mock()
                mock_page.extract_text = Mock(
                    return_value="ITEM 1. BUSINESS\nTest PDF content"
                )

                mock_reader = Mock()
                mock_reader.pages = [mock_page]
                mock_pdf.return_value = mock_reader

                content = await financial_statement_tool.fetch_filing_content(url)

                assert content is not None
                assert len(content) > 0
                assert "BUSINESS" in content or "PDF content" in content

    def test_extract_html_content_removes_scripts_and_styles(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content: str,
    ) -> None:
        """Test that HTML extraction removes script and style elements.

        Script and style tags should be completely removed from the output
        to reduce noise in the extracted content.
        """
        url = "https://www.sec.gov/test.htm"
        content = financial_statement_tool._extract_html_content(sample_html_filing_content, url)

        assert "console.log" not in content
        assert "color: blue" not in content
        assert "<script>" not in content
        assert "<style>" not in content

    def test_extract_html_content_cleans_whitespace(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that HTML extraction cleans up excessive whitespace.

        Multiple spaces and blank lines should be normalized.
        """
        html_with_whitespace = """
        <html>
        <body>
            <p>Line  with    multiple     spaces</p>


            <p>Another paragraph</p>
        </body>
        </html>
        """

        url = "https://www.sec.gov/test.htm"
        content = financial_statement_tool._extract_html_content(html_with_whitespace, url)

        # Whitespace should be normalized
        assert content is not None
        lines = content.split("\n")
        # Should not have excessive blank lines
        blank_line_count = sum(1 for line in lines if line.strip() == "")
        assert blank_line_count < len(lines) // 2

    def test_extract_key_sections_finds_business_section(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content: str,
    ) -> None:
        """Test that key section extraction finds ITEM 1 BUSINESS section.

        Verifies the regex pattern correctly identifies standard SEC section headers.
        """
        url = "https://www.sec.gov/test.htm"
        full_text = financial_statement_tool._extract_html_content(
            sample_html_filing_content, url
        )

        sections = financial_statement_tool._extract_key_sections(full_text)

        assert len(sections) > 0
        # Should find business section
        business_section = [s for s in sections if "Business" in s]
        assert len(business_section) > 0
        assert "automotive" in business_section[0] or "electric" in business_section[0]

    def test_extract_key_sections_finds_risk_factors(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content: str,
    ) -> None:
        """Test that key section extraction finds ITEM 1A RISK FACTORS section.

        Risk factors section is critical for stock analysis.
        """
        url = "https://www.sec.gov/test.htm"
        full_text = financial_statement_tool._extract_html_content(
            sample_html_filing_content, url
        )

        sections = financial_statement_tool._extract_key_sections(full_text)

        # Should find risk factors section
        risk_section = [s for s in sections if "Risk" in s]
        assert len(risk_section) > 0
        assert "competition" in risk_section[0].lower() or "risk" in risk_section[0].lower()

    def test_extract_key_sections_finds_financial_statements(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content: str,
    ) -> None:
        """Test that key section extraction finds financial statement sections.

        Should identify balance sheet, income statement, and cash flow statement.
        """
        url = "https://www.sec.gov/test.htm"
        full_text = financial_statement_tool._extract_html_content(
            sample_html_filing_content, url
        )

        sections = financial_statement_tool._extract_key_sections(full_text)

        # Should find financial statements
        financial_sections = [s for s in sections if "BALANCE" in s or "OPERATIONS" in s or "CASH" in s]
        assert len(financial_sections) > 0

    def test_extract_key_sections_limits_section_length(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that extracted sections are limited to 10,000 characters each.

        This prevents any single section from overwhelming the LLM context.
        """
        # Create very long content
        long_text = "ITEM 1. BUSINESS\n" + ("A" * 50000)

        sections = financial_statement_tool._extract_key_sections(long_text)

        assert len(sections) > 0
        # Each section should be limited
        for section in sections:
            # Account for the section header prefix
            assert len(section) <= 10100  # 10000 + some buffer for header

    def test_extract_filing_period_from_title_quarterly(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test extraction of quarterly filing periods from titles.

        Should extract patterns like 'Q1 2024', 'Q2 2024', etc.
        """
        title1 = "Tesla Inc. - 10-Q Quarterly Report - Q1 2024"
        period1 = financial_statement_tool.extract_filing_period(title1)
        assert period1 == "Q1 2024"

        title2 = "10-Q for Q4 2023 - Apple Inc."
        period2 = financial_statement_tool.extract_filing_period(title2)
        assert period2 == "Q4 2023"

    def test_extract_filing_period_from_title_annual(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test extraction of annual filing periods from titles.

        Should extract patterns like 'FY 2024', 'FY2024', etc.
        """
        title1 = "10-K Annual Report FY 2024"
        period1 = financial_statement_tool.extract_filing_period(title1)
        assert period1 == "FY 2024" or period1 == "FY2024"

        title2 = "Annual Report for FY2023"
        period2 = financial_statement_tool.extract_filing_period(title2)
        assert period2 is not None
        assert "2023" in period2

    def test_extract_filing_period_from_title_date_format(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test extraction of date-format filing periods from titles.

        Should extract ISO date patterns like '2024-01-31' or month names.
        """
        title1 = "10-K for period ending 2024-12-31"
        period1 = financial_statement_tool.extract_filing_period(title1)
        assert period1 == "2024-12-31"

        title2 = "Quarterly Report - December 31, 2024"
        period2 = financial_statement_tool.extract_filing_period(title2)
        assert period2 is not None
        assert "December" in period2
        assert "2024" in period2

    def test_extract_filing_period_returns_none_when_not_found(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that extract_filing_period returns None for titles without periods.

        Following 'define errors out of existence' principle - no exception raised.
        """
        title = "Tesla Inc. SEC Filing"
        period = financial_statement_tool.extract_filing_period(title)
        assert period is None


# Edge Case Tests


class TestEdgeCases:
    """Tests for boundary conditions and edge cases."""

    @pytest.mark.asyncio
    async def test_get_recent_filings_filters_non_document_urls(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that index pages and non-document URLs are filtered out.

        Only actual filing documents (.htm, .html, .pdf) should be included.
        """
        # Mix of document and non-document URLs
        mixed_sources = [
            Source(
                title="SEC Filing Index",
                url="https://www.sec.gov/cgi-bin/browse-edgar",
                source_type="web",
            ),
            Source(
                title="10-K Filing",
                url="https://www.sec.gov/Archives/edgar/data/test.htm",
                source_type="web",
            ),
            Source(
                title="Company Page",
                url="https://www.sec.gov/company/1318605",
                source_type="web",
            ),
            Source(
                title="10-Q PDF",
                url="https://www.sec.gov/Archives/edgar/data/test.pdf",
                source_type="web",
            ),
        ]

        financial_statement_tool.web_search.search = AsyncMock(return_value=mixed_sources)  # type: ignore[method-assign]

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = "<html><body>Test</body></html>"
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await financial_statement_tool.get_recent_filings("TSLA")

            # Should only include .htm and .pdf URLs
            assert all(
                any(ext in source.url.lower() for ext in [".htm", ".html", ".pdf"])
                for source in results
            )

    @pytest.mark.asyncio
    async def test_get_recent_filings_respects_max_results(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that max_results parameter correctly limits returned filings.

        Even if web search returns many results, should only return max_results.
        """
        many_sources = [
            Source(
                title=f"10-K Filing {i}",
                url=f"https://www.sec.gov/Archives/edgar/data/{i}.htm",
                source_type="web",
            )
            for i in range(20)
        ]

        financial_statement_tool.web_search.search = AsyncMock(return_value=many_sources)  # type: ignore[method-assign]

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = "<html><body>Test</body></html>"
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await financial_statement_tool.get_recent_filings("TSLA", max_results=5)

            assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_fetch_filing_content_limits_to_50k_characters(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that HTML content is limited to 50,000 characters.

        This ensures we don't overwhelm the LLM context with excessively long filings.
        """
        # Create very long HTML content without sections
        very_long_html = f"<html><body><p>{'A' * 100000}</p></body></html>"

        url = "https://www.sec.gov/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = very_long_html
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            # Content should be limited
            assert content is not None
            assert len(content) <= 50000

    @pytest.mark.asyncio
    async def test_fetch_filing_content_pdf_limits_page_count(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that PDF extraction limits to 200 pages.

        Very long PDF filings should be truncated to avoid excessive processing.
        """
        url = "https://www.sec.gov/test.pdf"
        pdf_bytes = b"%PDF-1.4 test"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.content = pdf_bytes
            mock_response.headers = {"content-type": "application/pdf"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            with patch("pypdf.PdfReader") as mock_pdf:
                # Create 300 mock pages
                mock_pages = [Mock(extract_text=Mock(return_value="Page text")) for _ in range(300)]

                mock_reader = Mock()
                mock_reader.pages = mock_pages
                mock_pdf.return_value = mock_reader

                content = await financial_statement_tool.fetch_filing_content(url)

                # Should only extract from first 200 pages
                assert content is not None
                # Count how many pages were actually extracted
                extracted_count = sum(
                    1 for page in mock_pages if page.extract_text.called
                )
                assert extracted_count <= 200

    @pytest.mark.asyncio
    async def test_fetch_filing_content_empty_html_returns_empty_string(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that empty HTML content returns empty string.

        Following 'define errors out of existence' - no exception raised.
        """
        url = "https://www.sec.gov/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = ""
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            # Should return empty string, not None
            assert content == ""

    def test_extract_key_sections_returns_empty_for_no_matches(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that _extract_key_sections returns empty list when no sections found.

        Documents without standard section headers should return empty list.
        """
        text_without_sections = "This is a document without any standard SEC section headers."

        sections = financial_statement_tool._extract_key_sections(text_without_sections)

        assert sections == []

    @pytest.mark.asyncio
    async def test_extract_html_content_with_minimal_html(
        self,
        financial_statement_tool: FinancialStatementTool,
        sample_html_filing_content_minimal: str,
    ) -> None:
        """Test HTML extraction with minimal content and no section headers.

        Should fall back to taking first 50k characters when sections not found.
        """
        url = "https://www.sec.gov/test.htm"
        content = financial_statement_tool._extract_html_content(
            sample_html_filing_content_minimal, url
        )

        assert content is not None
        assert len(content) > 0
        # Should still extract the text content
        assert "financial data" in content.lower() or "filing" in content.lower()

    @pytest.mark.asyncio
    async def test_filing_period_extraction_added_to_summary(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that extracted filing periods are added to source summary field.

        When a period is extracted from the title, it should be prepended to the summary.
        """
        sources_with_periods = [
            Source(
                title="Tesla Inc. - 10-Q - Q1 2024",
                url="https://www.sec.gov/test.htm",
                source_type="web",
            ),
        ]

        financial_statement_tool.web_search.search = AsyncMock(  # type: ignore[method-assign]
            return_value=sources_with_periods
        )

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = "<html><body>Content</body></html>"
            mock_response.headers = {"content-type": "text/html"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await financial_statement_tool.get_recent_filings("TSLA")

            assert len(results) > 0
            # Summary should include filing period
            assert results[0].summary is not None
            assert "Q1 2024" in results[0].summary


# Error Handling Tests


class TestErrorHandling:
    """Tests for error conditions and exception handling."""

    @pytest.mark.asyncio
    async def test_http_404_error_returns_none(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that HTTP 404 errors return None instead of raising exception.

        Following 'define errors out of existence' principle - graceful degradation.
        """
        url = "https://www.sec.gov/nonexistent.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.status_code = 404
            mock_response.raise_for_status = Mock(
                side_effect=httpx.HTTPStatusError(
                    "Not Found",
                    request=Mock(),
                    response=mock_response,
                )
            )

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is None

    @pytest.mark.asyncio
    async def test_http_500_error_returns_none(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that HTTP 500 errors return None.

        Server errors should be handled gracefully.
        """
        url = "https://www.sec.gov/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.status_code = 500
            mock_response.raise_for_status = Mock(
                side_effect=httpx.HTTPStatusError(
                    "Server Error",
                    request=Mock(),
                    response=mock_response,
                )
            )

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is None

    @pytest.mark.asyncio
    async def test_timeout_error_returns_none(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that timeout exceptions return None.

        Network timeouts should not crash the application.
        """
        url = "https://www.sec.gov/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get.side_effect = httpx.TimeoutException("Request timeout")
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is None

    @pytest.mark.asyncio
    async def test_network_error_returns_none(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that network errors return None.

        Generic network failures should be handled gracefully.
        """
        url = "https://www.sec.gov/test.htm"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get.side_effect = httpx.NetworkError("Network unreachable")
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is None

    @pytest.mark.asyncio
    async def test_unknown_content_type_returns_none(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that unknown content types return None.

        If SEC serves an unexpected format, handle gracefully.
        """
        url = "https://www.sec.gov/test.xml"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.text = "<xml>data</xml>"
            mock_response.headers = {"content-type": "application/xml"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            content = await financial_statement_tool.fetch_filing_content(url)

            assert content is None

    def test_extract_html_content_with_malformed_html(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that malformed HTML is parsed gracefully.

        BeautifulSoup should handle malformed HTML without crashing.
        """
        malformed_html = "<html><body><p>Unclosed paragraph<div>Mixed tags</body></html>"

        url = "https://www.sec.gov/test.htm"
        content = financial_statement_tool._extract_html_content(malformed_html, url)

        # Should not crash, should extract some text
        assert content is not None
        assert "Unclosed paragraph" in content or "Mixed tags" in content

    def test_extract_html_content_with_parsing_exception_returns_empty(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that parsing exceptions in HTML extraction return empty string.

        If BeautifulSoup fails completely, return empty string instead of crashing.
        """
        url = "https://www.sec.gov/test.htm"

        with patch("stock_analysis.tools.analyze_financial_statement.BeautifulSoup") as mock_bs:
            mock_bs.side_effect = Exception("Parsing failed")

            content = financial_statement_tool._extract_html_content("<html></html>", url)

            assert content == ""

    @pytest.mark.asyncio
    async def test_pdf_extraction_without_pypdf_returns_error_message(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that PDF extraction without pypdf library returns helpful error.

        If pypdf is not installed, should return clear error message instead of crashing.
        """
        url = "https://www.sec.gov/test.pdf"
        pdf_bytes = b"%PDF-1.4 test"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.content = pdf_bytes
            mock_response.headers = {"content-type": "application/pdf"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            # Mock ImportError when trying to import pypdf
            import builtins
            original_import = builtins.__import__

            def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "pypdf":
                    raise ImportError("No module named 'pypdf'")
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=mock_import):
                content = await financial_statement_tool.fetch_filing_content(url)

                assert content is not None
                assert "ERROR" in content
                assert "pypdf" in content

    @pytest.mark.asyncio
    async def test_pdf_extraction_with_corrupted_pdf_returns_empty(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that corrupted PDF content returns empty string.

        If PDF parsing fails, should handle gracefully.
        """
        url = "https://www.sec.gov/test.pdf"
        corrupted_pdf = b"Not a real PDF file"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.content = corrupted_pdf
            mock_response.headers = {"content-type": "application/pdf"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            with patch("pypdf.PdfReader") as mock_pdf:
                mock_pdf.side_effect = Exception("Invalid PDF")

                content = await financial_statement_tool.fetch_filing_content(url)

                assert content == ""

    @pytest.mark.asyncio
    async def test_pdf_page_extraction_failure_continues(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that PDF page extraction failures don't stop processing.

        If one page fails to extract, should continue with remaining pages.
        """
        url = "https://www.sec.gov/test.pdf"
        pdf_bytes = b"%PDF-1.4 test"

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_response = Mock()
            mock_response.content = pdf_bytes
            mock_response.headers = {"content-type": "application/pdf"}
            mock_response.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_class.return_value.__aenter__.return_value = mock_client

            with patch("pypdf.PdfReader") as mock_pdf:
                # Create pages where middle one fails
                mock_page1 = Mock()
                mock_page1.extract_text = Mock(return_value="Page 1 content")

                mock_page2 = Mock()
                mock_page2.extract_text = Mock(side_effect=Exception("Page 2 corrupt"))

                mock_page3 = Mock()
                mock_page3.extract_text = Mock(return_value="Page 3 content")

                mock_reader = Mock()
                mock_reader.pages = [mock_page1, mock_page2, mock_page3]
                mock_pdf.return_value = mock_reader

                content = await financial_statement_tool.fetch_filing_content(url)

                # Should still get content from pages 1 and 3
                assert content is not None
                assert "Page 1 content" in content or "Page 3 content" in content

    @pytest.mark.asyncio
    async def test_get_recent_filings_continues_after_content_fetch_failure(
        self,
        financial_statement_tool: FinancialStatementTool,
    ) -> None:
        """Test that filing retrieval continues when individual content fetches fail.

        If one filing's content can't be fetched (returns None), it is skipped,
        but processing continues for remaining filings.
        """
        sources = [
            Source(
                title="Filing 1",
                url="https://www.sec.gov/filing1.htm",
                source_type="web",
            ),
            Source(
                title="Filing 2",
                url="https://www.sec.gov/filing2.htm",
                source_type="web",
            ),
        ]

        financial_statement_tool.web_search.search = AsyncMock(return_value=sources)  # type: ignore[method-assign]

        with patch("httpx.AsyncClient") as mock_client_class:
            # First request fails, second succeeds
            mock_response_fail = Mock()
            mock_response_fail.raise_for_status = Mock(
                side_effect=httpx.HTTPStatusError(
                    "Error", request=Mock(), response=Mock(status_code=500)
                )
            )

            mock_response_success = Mock()
            mock_response_success.text = "<html><body>Content</body></html>"
            mock_response_success.headers = {"content-type": "text/html"}
            mock_response_success.raise_for_status = Mock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(
                side_effect=[mock_response_fail, mock_response_success]
            )
            mock_client_class.return_value.__aenter__.return_value = mock_client

            results = await financial_statement_tool.get_recent_filings("TSLA")

            # Should return only the successful filing (first one returned None, skipped)
            assert len(results) == 1
            assert results[0].title == "Filing 2"
            assert results[0].summary is not None


# Model Validation Tests


class TestFilingDocumentModel:
    """Tests for the FilingDocument Pydantic model."""

    def test_filing_document_creation_with_all_fields(self) -> None:
        """Test creating FilingDocument with all fields populated."""
        from datetime import datetime

        doc = FilingDocument(
            ticker="TSLA",
            filing_type="10-K",
            filing_date=datetime(2024, 2, 1),
            period_ending="Q4 2024",
            url="https://www.sec.gov/test.htm",
            format="html",
            content="Filing content here",
            title="Tesla 10-K Annual Report",
        )

        assert doc.ticker == "TSLA"
        assert doc.filing_type == "10-K"
        assert doc.filing_date is not None
        assert doc.filing_date.year == 2024
        assert doc.period_ending == "Q4 2024"
        assert doc.url == "https://www.sec.gov/test.htm"
        assert doc.format == "html"
        assert doc.content == "Filing content here"
        assert doc.title == "Tesla 10-K Annual Report"

    def test_filing_document_optional_fields(self) -> None:
        """Test that FilingDocument optional fields can be None."""
        doc = FilingDocument(
            ticker="AAPL",
            filing_type="10-Q",
            url="https://www.sec.gov/test.htm",
            format="pdf",
            content="Content",
            title="Apple 10-Q",
            # filing_date and period_ending omitted
        )

        assert doc.filing_date is None
        assert doc.period_ending is None

    def test_filing_document_format_values(self) -> None:
        """Test that FilingDocument accepts valid format values."""
        doc_html = FilingDocument(
            ticker="MSFT",
            filing_type="10-K",
            url="https://www.sec.gov/test.htm",
            format="html",
            content="Content",
            title="Microsoft 10-K",
        )

        doc_pdf = FilingDocument(
            ticker="MSFT",
            filing_type="10-K",
            url="https://www.sec.gov/test.pdf",
            format="pdf",
            content="Content",
            title="Microsoft 10-K",
        )

        assert doc_html.format == "html"
        assert doc_pdf.format == "pdf"
