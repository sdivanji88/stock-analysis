"""
Web search tool using Tavily API.

Design rationale: This is a deep module that hides all the complexity of web search
(API calls, result parsing, error handling, deduplication) behind a simple interface.
Agents just call search() with a query and get back clean results.

All agents have access to this tool for gathering real-time information.
"""

import logging
from datetime import datetime
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from stock_analysis.models import Source
from stock_analysis.utils.cache import ToolCache
from stock_analysis.utils.config import get_config

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    """
    Internal model for parsing Tavily API responses.

    Design note: This is separate from the Source model because Tavily's response
    format doesn't match our internal Source structure exactly. We transform
    Tavily results into Source objects for consistency across the system.
    """

    title: str
    url: str
    content: str
    score: float = Field(ge=0.0, le=1.0)
    published_date: Optional[str] = None


class WebSearchTool:
    """
    Web search tool using Tavily API for real-time information retrieval.

    This tool provides:
    - Real-time web search capability
    - Automatic result ranking by relevance
    - Deduplication of results
    - Conversion to standardized Source objects
    - Error handling and fallback behavior

    Usage:
        tool = WebSearchTool()
        sources = await tool.search("Tesla Q4 2024 earnings")
    """

    def __init__(self) -> None:
        """Initialize the web search tool with API configuration."""
        self.config = get_config()
        self.api_key = self.config.tavily_api_key
        self.base_url = "https://api.tavily.com/search"
        self.timeout = self.config.timeout_seconds
        self._cache = ToolCache()

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "advanced",
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> list[Source]:
        """
        Search the web using Tavily API.

        Args:
            query: Search query string
            max_results: Maximum number of results to return (default 10)
            search_depth: "basic" or "advanced" (default "advanced" for higher quality)
            include_domains: Optional list of domains to restrict search to
            exclude_domains: Optional list of domains to exclude from search

        Returns:
            list[Source]: List of Source objects with search results

        Design note: Returns empty list on error rather than raising exceptions.
        This follows "define errors out of existence" - the caller doesn't need
        special error handling, they just get fewer results.
        """
        if not query or not query.strip():
            logger.warning("Empty search query provided")
            return []

        # Check cache first
        cached_result = self._cache.get(
            "web_search",
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        if cached_result is not None:
            return cached_result

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                payload = {
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": search_depth,
                    "include_answer": False,  # We don't need Tavily's AI answer
                    "include_raw_content": False,  # Just summaries are fine
                }

                # Add domain filters if provided
                if include_domains:
                    payload["include_domains"] = include_domains
                if exclude_domains:
                    payload["exclude_domains"] = exclude_domains

                logger.info(f"Searching web for: {query[:100]}...")

                response = await client.post(self.base_url, json=payload)
                response.raise_for_status()

                data = response.json()
                results = data.get("results", [])

                logger.info(f"Found {len(results)} results for query: {query[:100]}")

                # Convert to Source objects
                sources = self._parse_results(results)

                # Deduplicate by URL
                sources = self._deduplicate_sources(sources)

                # Cache results before returning
                final_results = sources[:max_results]
                self._cache.set(
                    "web_search",
                    final_results,
                    query=query,
                    max_results=max_results,
                    search_depth=search_depth,
                    include_domains=include_domains,
                    exclude_domains=exclude_domains,
                )

                return final_results

        except httpx.HTTPStatusError as e:
            logger.error(
                f"Tavily API HTTP error for query '{query}': {e.response.status_code}",
                exc_info=True,
            )
            return []

        except httpx.TimeoutException:
            logger.error(f"Tavily API timeout for query '{query}'")
            return []

        except Exception as e:
            logger.error(
                f"Unexpected error in web search for query '{query}': {str(e)}",
                exc_info=True,
            )
            return []

    def _parse_results(self, results: list[dict]) -> list[Source]:
        """
        Parse Tavily API results into Source objects.

        Args:
            results: Raw results from Tavily API

        Returns:
            list[Source]: Parsed Source objects

        Design note: This internal method isolates the complexity of handling
        Tavily's response format. If Tavily changes their API, we only need
        to update this method.
        """
        sources = []

        for result in results:
            try:
                # Parse publication date if available
                pub_date = None
                if result.get("published_date"):
                    try:
                        pub_date = datetime.fromisoformat(
                            result["published_date"].replace("Z", "+00:00")
                        )
                    except (ValueError, AttributeError):
                        pass  # If date parsing fails, leave as None

                # Determine source type based on URL
                source_type = self._determine_source_type(result.get("url", ""))

                source = Source(
                    title=result.get("title", "Untitled"),
                    url=result.get("url", ""),
                    source_type=source_type,
                    publication_date=pub_date,
                    relevance_score=result.get("score", 0.0),
                    summary=result.get("content", ""),
                )

                sources.append(source)

            except Exception as e:
                logger.warning(f"Failed to parse search result: {str(e)}")
                continue

        return sources

    def _determine_source_type(self, url: str) -> str:
        """
        Determine the source type based on URL.

        Args:
            url: The source URL

        Returns:
            str: Source type classification

        Design note: This helps categorize sources for evaluation metrics
        (e.g., counting authoritative sources, SEC filings, etc.)
        """
        url_lower = url.lower()

        if "sec.gov" in url_lower:
            return "sec_filing"
        elif url_lower.endswith(".pdf"):
            return "pdf"
        elif any(
            domain in url_lower
            for domain in ["yahoo.com", "bloomberg.com", "reuters.com", "wsj.com"]
        ):
            return "financial_news"
        else:
            return "web"

    def _deduplicate_sources(self, sources: list[Source]) -> list[Source]:
        """
        Remove duplicate sources based on URL.

        Args:
            sources: List of Source objects

        Returns:
            list[Source]: Deduplicated list of sources

        Design note: We keep the first occurrence of each URL, which is typically
        the highest-relevance result since Tavily returns results sorted by relevance.
        """
        seen_urls = set()
        unique_sources = []

        for source in sources:
            url_normalized = source.url.lower().rstrip("/")

            if url_normalized not in seen_urls:
                seen_urls.add(url_normalized)
                unique_sources.append(source)

        if len(sources) > len(unique_sources):
            logger.debug(
                f"Deduplicated {len(sources)} sources to {len(unique_sources)}"
            )

        return unique_sources

    async def search_financial_news(
        self,
        company_name: str,
        max_results: int = 5,
    ) -> list[Source]:
        """
        Search specifically for financial news about a company.

        This is a convenience method that restricts search to authoritative
        financial news domains.

        Args:
            company_name: Name of the company to search for
            max_results: Maximum number of results

        Returns:
            list[Source]: Financial news sources

        Design note: By providing domain-specific search methods, we make it
        easier for agents to get high-quality results without needing to know
        which domains to include.
        """
        authoritative_domains = self.config.get_authoritative_domains()

        query = f"{company_name} stock analysis news earnings"

        return await self.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_domains=authoritative_domains,
        )
