"""
Financial statement analysis tool for SEC filings.

Design rationale: This tool retrieves and analyzes SEC filings (10-K, 10-Q, S-1, etc.)
for the Technical Analyst. It fetches the actual filing content in HTML or PDF format,
converting PDFs to text for agent analysis.

Used primarily by the Technical Analyst agent.
"""

import logging
import re
from typing import Optional
from datetime import datetime

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

from stock_analysis.models import Source
from stock_analysis.tools.web_search import WebSearchTool
from stock_analysis.utils.config import get_config

logger = logging.getLogger(__name__)


class FilingDocument(BaseModel):
    """
    Represents a retrieved SEC filing document with content.
    """
    ticker: str
    filing_type: str
    filing_date: Optional[datetime] = None
    period_ending: Optional[str] = None
    url: str
    format: str  # "html" or "pdf"
    content: str  # Extracted text content
    title: str


class FinancialStatementTool:
    """
    Tool for retrieving and analyzing SEC financial statements and filings.

    This tool:
    1. Searches for SEC filings (10-K, 10-Q, 8-K, S-1, etc.)
    2. Retrieves filing content in HTML format (preferred)
    3. Falls back to PDF format if HTML not available
    4. Converts PDF to text for agent analysis
    5. Extracts key financial data and sections

    Usage:
        tool = FinancialStatementTool()
        filings = await tool.get_recent_filings("TSLA", filing_types=["10-K", "10-Q"])
    """

    def __init__(self) -> None:
        """Initialize the financial statement tool."""
        self.web_search = WebSearchTool()
        self.config = get_config()

    async def get_recent_filings(
        self,
        ticker: str,
        filing_types: Optional[list[str]] = None,
        max_results: int = 5,
    ) -> list[Source]:
        """
        Get recent SEC filings for a company with actual content.

        Args:
            ticker: Stock ticker symbol
            filing_types: Optional list of filing types (e.g., ["10-K", "10-Q"])
                        If None, searches for all major filing types
            max_results: Maximum number of filings to retrieve

        Returns:
            list[Source]: List of SEC filing sources with content in summary field

        Design note: We prioritize HTML format for easier parsing, but fall back
        to PDF if needed. The content is stored in the Source.summary field.
        """
        if filing_types is None:
            filing_types = ["10-K", "10-Q"]

        # Build query for SEC filings
        filing_query = " OR ".join(filing_types)
        query = f"{ticker} {filing_query} SEC filing site:sec.gov"

        logger.info(f"Searching SEC filings for {ticker}: {filing_types}")

        # Search for filing URLs
        sources = await self.web_search.search(
            query=query,
            max_results=max_results * 2,  # Get more results to filter
            search_depth="advanced",
            include_domains=["sec.gov"],
        )

        # Filter to actual filing documents
        filing_sources = []
        for source in sources:
            # Look for filing documents (not index pages)
            if any(pattern in source.url.lower() for pattern in ['.htm', '.html', '.pdf']):
                source.source_type = "sec_filing"

                # Try to extract filing period
                period = self.extract_filing_period(source.title)
                if period:
                    source.summary = f"Filing period: {period}\n\n"

                filing_sources.append(source)

                if len(filing_sources) >= max_results:
                    break

        logger.info(f"Found {len(filing_sources)} SEC filings for {ticker}")

        # Fetch content for each filing
        enriched_sources = []
        for source in filing_sources:
            try:
                content = await self.fetch_filing_content(source.url)
                if content:
                    # Add content to summary field
                    existing_summary = source.summary or ""
                    source.summary = existing_summary + content
                    enriched_sources.append(source)
                    logger.info(f"Successfully retrieved content for {source.title[:50]}...")
            except Exception as e:
                logger.warning(f"Failed to fetch content for {source.url}: {str(e)}")
                # Still include the source even if we can't fetch content
                enriched_sources.append(source)

        return enriched_sources

    async def fetch_filing_content(self, url: str) -> Optional[str]:
        """
        Fetch the actual content of a SEC filing.

        Tries to get HTML format first, falls back to PDF if needed.

        Args:
            url: URL of the SEC filing

        Returns:
            Optional[str]: Extracted text content, or None if failed

        Design note: We limit content length to avoid overwhelming the LLM context.
        We extract key sections and summarize when needed.
        """
        try:
            # SEC.gov requires proper User-Agent headers per robots.txt
            # See: https://www.sec.gov/os/accessing-edgar-data
            headers = {
                "User-Agent": "StockAnalysisTool/1.0 (research purposes; compliance@example.com)",
                "Accept": "text/html,application/xhtml+xml,application/pdf,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Encoding": "gzip, deflate",
                "Host": "www.sec.gov",
            }

            async with httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                headers=headers,
            ) as client:
                # Add rate limiting delay to respect SEC.gov (max 10 requests/second)
                import asyncio
                await asyncio.sleep(0.11)  # 110ms delay = ~9 requests/second

                # Try to fetch the document
                response = await client.get(url, follow_redirects=True)
                response.raise_for_status()

                content_type = response.headers.get("content-type", "").lower()

                # Handle HTML format
                if "html" in content_type:
                    return self._extract_html_content(response.text, url)

                # Handle PDF format
                elif "pdf" in content_type or url.lower().endswith(".pdf"):
                    return await self._extract_pdf_content(response.content, url)

                else:
                    logger.warning(f"Unknown content type for {url}: {content_type}")
                    return None

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching {url}: {e.response.status_code}")
            return None
        except Exception as e:
            logger.error(f"Error fetching filing content from {url}: {str(e)}")
            return None

    def _extract_html_content(self, html: str, url: str) -> str:
        """
        Extract meaningful content from HTML SEC filing.

        Args:
            html: Raw HTML content
            url: Source URL for reference

        Returns:
            str: Extracted and cleaned text content

        Design note: SEC filings are very long. We extract key sections and
        limit total length to stay within reasonable LLM context limits.
        """
        try:
            soup = BeautifulSoup(html, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text
            text = soup.get_text()

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = "\n".join(chunk for chunk in chunks if chunk)

            # Extract key sections (look for common SEC filing section headers)
            sections = self._extract_key_sections(text)

            if sections:
                content = "\n\n".join(sections)
            else:
                # If we can't find sections, just take first portion
                content = text[:50000]  # Limit to ~50k characters

            logger.debug(f"Extracted {len(content)} characters from HTML filing")
            return content

        except Exception as e:
            logger.error(f"Error parsing HTML content: {str(e)}")
            return ""

    async def _extract_pdf_content(self, pdf_bytes: bytes, url: str) -> str:
        """
        Extract text content from PDF SEC filing.

        Args:
            pdf_bytes: PDF file bytes
            url: Source URL for reference

        Returns:
            str: Extracted text content

        Design note: Uses pypdf library to extract text from PDF. If extraction
        fails, we log the error and return empty string rather than failing completely.
        """
        try:
            # Import pypdf here to avoid import errors if not installed
            try:
                from pypdf import PdfReader
                from io import BytesIO
            except ImportError:
                logger.error(
                    "pypdf library not installed. Install with: uv add pypdf"
                )
                return "ERROR: PDF parsing library not available. Please install pypdf."

            # Create PDF reader from bytes
            pdf_file = BytesIO(pdf_bytes)
            reader = PdfReader(pdf_file)

            # Extract text from all pages (with limit)
            max_pages = 200  # Limit to avoid excessive processing
            num_pages = min(len(reader.pages), max_pages)

            logger.info(f"Extracting text from {num_pages} pages of PDF filing")

            text_parts = []
            for page_num in range(num_pages):
                try:
                    page = reader.pages[page_num]
                    text_parts.append(page.extract_text())
                except Exception as e:
                    logger.warning(f"Error extracting page {page_num}: {str(e)}")
                    continue

            full_text = "\n\n".join(text_parts)

            # Extract key sections
            sections = self._extract_key_sections(full_text)

            if sections:
                content = "\n\n".join(sections)
            else:
                # Limit length if no sections found
                content = full_text[:50000]

            logger.debug(f"Extracted {len(content)} characters from PDF filing")
            return content

        except Exception as e:
            logger.error(f"Error extracting PDF content: {str(e)}")
            return ""

    def _extract_key_sections(self, text: str) -> list[str]:
        """
        Extract key sections from SEC filing text.

        Args:
            text: Full filing text

        Returns:
            list[str]: List of extracted sections

        Design note: SEC filings have standard sections. We extract the most
        relevant ones for stock analysis to reduce content length.
        """
        sections = []

        # Common section headers in SEC filings (case insensitive)
        section_patterns = [
            # 10-K/10-Q sections
            (r"ITEM\s+1\.?\s*BUSINESS", "Business Overview"),
            (r"ITEM\s+1A\.?\s*RISK\s+FACTORS", "Risk Factors"),
            (r"ITEM\s+7\.?\s*MANAGEMENT'?S?\s+DISCUSSION", "Management Discussion & Analysis"),
            (r"ITEM\s+8\.?\s*FINANCIAL\s+STATEMENTS", "Financial Statements"),
            (r"CONSOLIDATED\s+BALANCE\s+SHEETS?", "Balance Sheet"),
            (r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+OPERATIONS", "Income Statement"),
            (r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+CASH\s+FLOWS?", "Cash Flow Statement"),
        ]

        text_upper = text.upper()

        for pattern, section_name in section_patterns:
            match = re.search(pattern, text_upper)
            if match:
                start_pos = match.start()
                # Extract up to 10,000 characters after section header
                section_text = text[start_pos : start_pos + 10000]
                sections.append(f"=== {section_name} ===\n{section_text}")
                logger.debug(f"Extracted section: {section_name}")

        return sections

    async def get_annual_reports(
        self, ticker: str, max_results: int = 3
    ) -> list[Source]:
        """
        Get recent 10-K annual reports with content.

        Args:
            ticker: Stock ticker symbol
            max_results: Maximum number of reports

        Returns:
            list[Source]: List of 10-K filing sources with content
        """
        return await self.get_recent_filings(
            ticker=ticker,
            filing_types=["10-K"],
            max_results=max_results,
        )

    async def get_quarterly_reports(
        self, ticker: str, max_results: int = 4
    ) -> list[Source]:
        """
        Get recent 10-Q quarterly reports with content.

        Args:
            ticker: Stock ticker symbol
            max_results: Maximum number of reports

        Returns:
            list[Source]: List of 10-Q filing sources with content
        """
        return await self.get_recent_filings(
            ticker=ticker,
            filing_types=["10-Q"],
            max_results=max_results,
        )

    def extract_filing_period(self, filing_title: str) -> Optional[str]:
        """
        Extract the filing period from a filing title.

        Args:
            filing_title: Title of the SEC filing

        Returns:
            Optional[str]: Extracted period (e.g., "Q4 2024") or None
        """
        # Look for patterns like "Q1 2024", "Q4 2023", "FY 2024", dates
        patterns = [
            r"Q[1-4]\s+\d{4}",  # Q1 2024
            r"FY\s*\d{4}",  # FY 2024
            r"\d{4}-\d{2}-\d{2}",  # 2024-01-31
            r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}",
        ]

        for pattern in patterns:
            match = re.search(pattern, filing_title, re.IGNORECASE)
            if match:
                return match.group(0)

        return None


# Add missing import
from pydantic import BaseModel
