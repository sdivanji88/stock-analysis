"""
In-memory cache for tool results with automatic expiration.

Design rationale: This module provides a "deep" interface (simple get/set) that hides
all complexity of key generation, TTL management, and cleanup. Following Ousterhout's
principle: "Pull complexity downwards" - the cache handles all edge cases internally
rather than requiring callers to manage TTL, keys, or cleanup.

Why caching? Prevents redundant API calls within a single analysis session. For example,
if both fundamental-analyst and technical-analyst need the same stock price data, the
second call returns instantly from cache rather than hitting the API again.

Thread safety: Not thread-safe. Assumes single-threaded execution within LangGraph.
"""

import hashlib
import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Default TTL chosen to balance freshness vs. cache hits:
# - 5 minutes is short enough for stock prices to remain reasonably current
# - Long enough to benefit multiple agents in a single analysis workflow
_DEFAULT_TTL_SECONDS = 300


class ToolCache:
    """
    Simple in-memory cache for tool results.

    Interface design: Callers only need to know get() and set(). All complexity
    (key generation, expiration, cleanup) is hidden internally.

    Usage:
        cache = ToolCache()

        # Check cache before expensive operation
        result = cache.get("get_stock_price", ticker="AAPL")
        if result is None:
            result = expensive_api_call("AAPL")
            cache.set("get_stock_price", result, ticker="AAPL")

        return result
    """

    def __init__(self, default_ttl: int = _DEFAULT_TTL_SECONDS) -> None:
        """
        Initialize cache.

        Args:
            default_ttl: Time-to-live in seconds (default: 5 minutes)

        Design note: TTL is configurable but has a sensible default. Callers
        rarely need to override this, keeping the common case simple.
        """
        self._cache: dict[str, tuple[float, Any]] = {}
        self._default_ttl = default_ttl

    def get(self, tool_name: str, **params: Any) -> Optional[Any]:
        """
        Retrieve cached result if available and not expired.

        Args:
            tool_name: Name of the tool (e.g., "get_stock_price")
            **params: Tool parameters (e.g., ticker="AAPL")

        Returns:
            Cached result if fresh, None otherwise

        Design note: Returns None for both "not found" and "expired" cases.
        Following "define errors out of existence" - callers don't need to
        distinguish between cache miss reasons. They just know: "do I need
        to fetch fresh data?" (result is None).

        Side effect: Automatically cleans up expired entries during lookup.
        This "pull complexity downwards" approach means callers never think
        about cache maintenance.
        """
        key = self._make_key(tool_name, **params)

        # Auto-cleanup: Remove expired entry if found
        if key in self._cache:
            expiry_time, value = self._cache[key]

            if time.time() > expiry_time:
                # Expired - remove and return None
                del self._cache[key]
                logger.debug(f"Cache expired: {tool_name}")
                return None

            # Fresh hit
            logger.info(f"Cache hit: {tool_name}")
            return value

        # Cache miss
        logger.debug(f"Cache miss: {tool_name}")
        return None

    def set(self, tool_name: str, result: Any, **params: Any) -> None:
        """
        Store result in cache.

        Args:
            tool_name: Name of the tool
            result: Result to cache
            **params: Tool parameters used to generate the result

        Design note: TTL is always the default. If you need custom TTL per call,
        that's a sign the cache abstraction is leaking. Instead, create separate
        cache instances with different TTLs for different use cases.

        Why not accept ttl parameter? Keeping the interface minimal. Most callers
        want "just cache this result" without thinking about expiration strategy.
        """
        key = self._make_key(tool_name, **params)
        expiry = time.time() + self._default_ttl
        self._cache[key] = (expiry, result)
        logger.debug(f"Cached: {tool_name} (expires in {self._default_ttl}s)")

    def clear(self) -> None:
        """
        Remove all entries from cache.

        Design note: Useful for testing or session resets. In production, cache
        naturally expires via TTL, so manual clearing is rarely needed.
        """
        self._cache.clear()
        logger.debug("Cache cleared")

    def _make_key(self, tool_name: str, **params: Any) -> str:
        """
        Generate deterministic cache key from tool name and parameters.

        Design rationale: Hidden as private method because callers should never
        need to think about key generation. This is pure implementation detail.

        Why hash-based keys? Handles complex nested parameters (dicts, lists) and
        ensures consistent keys regardless of parameter order.

        Why SHA256? Collision-resistant, fast enough for this use case. We only
        keep first 16 chars to save memory (2^64 keyspace is plenty for a session).
        """
        # Sort params for consistent hashing regardless of kwarg order
        params_json = json.dumps(params, sort_keys=True, default=str)
        key_string = f"{tool_name}:{params_json}"
        return hashlib.sha256(key_string.encode()).hexdigest()[:16]


# Singleton cache instance
# Design rationale: Global singleton ensures all tools share the same cache,
# maximizing hit rate. Alternative (separate cache per tool) would miss
# opportunities when different tools call the same underlying API.
_global_cache: Optional[ToolCache] = None


def get_cache() -> ToolCache:
    """
    Get the global cache instance.

    Returns:
        ToolCache: Singleton cache

    Design note: Lazy initialization pattern. Cache only created when first
    requested, reducing startup overhead if caching isn't used.
    """
    global _global_cache
    if _global_cache is None:
        _global_cache = ToolCache()
    return _global_cache


def reset_cache() -> None:
    """
    Reset global cache instance.

    Design note: Primarily for testing. Allows tests to start with clean state
    without importing private _global_cache variable.
    """
    global _global_cache
    _global_cache = None
