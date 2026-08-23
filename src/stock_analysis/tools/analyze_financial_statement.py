"""
Financial statement analysis tool for SEC filings.

Design rationale: This tool retrieves and analyzes SEC filings (10-K, 10-Q, S-1, etc.)
for the Technical Analyst. It fetches the actual filing content in HTML or PDF format,
converting PDFs to text for agent analysis.

Used primarily by the Technical Analyst agent.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

from stock_analysis.models import Source
from stock_analysis.tools.sec_edgar import (
    SecEdgarClient,
    SecFilingLookup,
    is_canonical_archives_url,
)
from stock_analysis.utils.config import get_config

logger = logging.getLogger(__name__)

DIGEST_MAX_CHARS = 4_800
DIGEST_SECTION_MAX_CHARS = 1_200
DIGEST_MIN_SUBSTANTIVE_CHARS = 250
DIGEST_SECTION_PATTERNS = (
    (r"ITEM\s+1A\.?\s*RISK\s+FACTORS", "Risk Factors"),
    (r"ITEM\s+2\.?\s*MANAGEMENT'?S?\s+DISCUSSION", "Management Discussion"),
    (r"ITEM\s+7\.?\s*MANAGEMENT'?S?\s+DISCUSSION", "Management Discussion"),
    (r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+OPERATIONS", "Income Statement"),
    (r"CONSOLIDATED\s+STATEMENTS?\s+OF\s+CASH\s+FLOWS?", "Cash Flow Statement"),
)


class FilingDocument(BaseModel):
    """
    Represents a retrieved SEC filing document with content.
    """
    ticker: str
    filing_type: str
    filing_date: datetime | None = None
    period_ending: str | None = None
    url: str
    format: str  # "html" or "pdf"
    content: str  # Extracted text content
    title: str


@dataclass
class FilingRetrievalResult:
    """Selected SEC sources and contained metadata/content retrieval failures."""

    sources: list[Source] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def is_partial(self) -> bool:
        return bool(self.sources and self.failures)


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

    def __init__(self, edgar_client: SecEdgarClient | None = None) -> None:
        """Initialize the financial statement tool."""
        self.config = get_config()
        self.edgar_client = edgar_client or SecEdgarClient(self.config)
        self._is_canonical_archives_url = is_canonical_archives_url

    async def get_recent_filings(
        self,
        ticker: str,
        filing_types: list[str] | None = None,
        max_results: int = 5,
    ) -> FilingRetrievalResult:
        """
        Get recent SEC filings for a company with actual content.

        Args:
            ticker: Stock ticker symbol
            filing_types: Optional list of filing types (e.g., ["10-K", "10-Q"])
                        If None, searches for all major filing types
            max_results: Maximum number of filings to retrieve

        Returns:
            FilingRetrievalResult: Official SEC sources and any contained failures.

        Design note: We prioritize HTML format for easier parsing, but fall back
        to PDF if needed. The content is stored in the Source.summary field.
        """
        if filing_types is None:
            filing_types = ["10-K", "10-Q"]

        logger.info("Selecting official SEC filings for %s: %s", ticker, filing_types)
        selection: SecFilingLookup = await self.edgar_client.select_filings(
            ticker, filing_types, max_results
        )
        result = FilingRetrievalResult(failures=list(selection.failures))
        for selected in selection.filings:
            source = selected.to_source()
            try:
                content = await self.fetch_filing_content(source.url)
                if content:
                    source.summary = self._digest_content(content)
                else:
                    result.failures.append(f"Content unavailable for {source.url}.")
            except Exception:
                logger.exception("SEC filing content retrieval failed for %s", source.url)
                result.failures.append(f"Content retrieval failed for {source.url}.")
            result.sources.append(source)
        return result

    async def fetch_filing_content(self, url: str) -> str | None:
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
        validator = getattr(self, "_is_canonical_archives_url", is_canonical_archives_url)
        if not validator(url):
            logger.warning("Refusing noncanonical SEC filing URL: %s", url)
            return None
        try:
            headers = {
                "User-Agent": self.config.sec_user_agent,
                "Accept": "text/html,application/xhtml+xml,application/pdf,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Encoding": "gzip, deflate",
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
                if not validator(str(response.url)):
                    logger.warning("SEC filing redirect escaped canonical Archives URL: %s", response.url)
                    return None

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

            # Digest selection needs the original ordering to reject table-of-contents copies.
            content = text[:50000]

            logger.debug(f"Extracted {len(content)} characters from HTML filing")
            return content

        except Exception as e:
            logger.error(f"Error parsing HTML content: {str(e)}")
            return ""

    def _digest_content(self, content: str) -> str:
        """Produce a bounded, non-overlapping filing digest with section provenance."""
        upper = content.upper()
        matches: list[tuple[int, str]] = []
        for pattern, label in DIGEST_SECTION_PATTERNS:
            for match in re.finditer(pattern, upper):
                matches.append((match.start(), label))
        matches.sort()

        selected: list[tuple[int, str]] = []
        for label in dict.fromkeys(label for _, label in matches):
            candidates = [position for position, candidate_label in matches if candidate_label == label]
            for start in reversed(candidates):
                next_starts = [position for position, _ in matches if position > start]
                boundary = min(next_starts) if next_starts else len(content)
                if boundary - start >= DIGEST_MIN_SUBSTANTIVE_CHARS:
                    selected.append((start, label))
                    break
        selected.sort()

        parts: list[str] = []
        for index, (start, label) in enumerate(selected):
            next_start = selected[index + 1][0] if index + 1 < len(selected) else len(content)
            end = min(next_start, start + DIGEST_SECTION_MAX_CHARS)
            excerpt = content[start:end].strip()
            if excerpt:
                parts.append(f"=== {label} [characters {start}:{end}] ===\n{excerpt}")
        if not parts:
            parts.append(content[:DIGEST_MAX_CHARS].strip())
        return "\n\n".join(parts)[:DIGEST_MAX_CHARS]

    async def _extract_pdf_content(self, pdf_bytes: bytes, url: str) -> str | None:
        """
        Extract text content from PDF SEC filing.

        Args:
            pdf_bytes: PDF file bytes
            url: Source URL for reference

        Returns:
            str: Extracted text content

        Design note: Uses pypdf library to extract text from PDF. If extraction
        fails, we log the error and return None rather than creating a misleading digest.
        """
        try:
            # Import pypdf here to avoid import errors if not installed
            try:
                from io import BytesIO

                from pypdf import PdfReader
            except ImportError:
                logger.error(
                    "pypdf library not installed. Install with: uv add pypdf"
                )
                return None

            # Create PDF reader from bytes
            pdf_file = BytesIO(pdf_bytes)
            reader = PdfReader(pdf_file)

            # Extract text from all pages (with limit)
            max_pages = 200  # Limit to avoid excessive processing
            num_pages = min(len(reader.pages), max_pages)

            logger.info(f"Extracting text from {num_pages} pages of PDF filing")

            text_parts: list[str] = []
            for page_num in range(num_pages):
                try:
                    page = reader.pages[page_num]
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
                except Exception as e:
                    logger.warning(f"Error extracting page {page_num}: {str(e)}")
                    continue

            full_text = "\n\n".join(text_parts)
            if not full_text.strip():
                logger.warning("PDF filing contained no extractable text: %s", url)
                return None

            content = full_text[:50000]

            logger.debug(f"Extracted {len(content)} characters from PDF filing")
            return content

        except Exception as e:
            logger.error(f"Error extracting PDF content: {str(e)}")
            return None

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
    ) -> FilingRetrievalResult:
        """
        Get recent 10-K annual reports with content.

        Args:
            ticker: Stock ticker symbol
            max_results: Maximum number of reports

        Returns:
            FilingRetrievalResult: Official 10-K filing sources and failures
        """
        return await self.get_recent_filings(
            ticker=ticker,
            filing_types=["10-K"],
            max_results=max_results,
        )

    async def get_quarterly_reports(
        self, ticker: str, max_results: int = 4
    ) -> FilingRetrievalResult:
        """
        Get recent 10-Q quarterly reports with content.

        Args:
            ticker: Stock ticker symbol
            max_results: Maximum number of reports

        Returns:
            FilingRetrievalResult: Official 10-Q filing sources and failures
        """
        return await self.get_recent_filings(
            ticker=ticker,
            filing_types=["10-Q"],
            max_results=max_results,
        )

    def extract_filing_period(self, filing_title: str) -> str | None:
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
