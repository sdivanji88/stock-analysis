"""
Global source tracking for multi-agent workflow.

Design rationale: DeepAgents subagents are context-isolated and return only text.
This module provides a global registry where tools can register sources, and the
orchestrator can retrieve them at the end for evaluation.

This follows "pull complexity downwards" - tools handle source registration,
callers just get clean results.
"""

import logging
from typing import Optional
from datetime import datetime

from stock_analysis.models import Source

logger = logging.getLogger(__name__)


class SourceTracker:
    """
    Global singleton for tracking sources across agent workflow.

    Design note: Uses singleton pattern to ensure all tool calls register
    to the same source collection, even across subagent boundaries.
    """

    _instance: Optional["SourceTracker"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._sources = []
            cls._instance._session_id = None
        return cls._instance

    def start_session(self, session_id: str) -> None:
        """
        Start a new tracking session and clear previous sources.

        Args:
            session_id: Unique identifier for this analysis session
        """
        self._sources = []
        self._session_id = session_id
        logger.info(f"Started source tracking session: {session_id}")

    def register_source(self, source: Source) -> None:
        """
        Register a source used in the analysis.

        Args:
            source: Source object to track
        """
        if self._session_id is None:
            logger.warning("Source registered before session started - auto-starting session")
            self.start_session(f"auto_{datetime.utcnow().isoformat()}")

        self._sources.append(source)
        logger.debug(f"Registered source: {source.title[:50]} - {source.url}")

    def register_sources(self, sources: list[Source]) -> None:
        """
        Register multiple sources at once.

        Args:
            sources: List of Source objects to track
        """
        for source in sources:
            self.register_source(source)

    def get_sources(self) -> list[Source]:
        """
        Get all sources registered in this session.

        Returns:
            list[Source]: All registered sources
        """
        return self._sources.copy()

    def get_source_count(self) -> int:
        """Get count of registered sources."""
        return len(self._sources)

    def clear(self) -> None:
        """Clear all sources (for testing or cleanup)."""
        self._sources = []
        self._session_id = None
        logger.info("Source tracker cleared")


def get_source_tracker() -> SourceTracker:
    """
    Get the global source tracker instance.

    Returns:
        SourceTracker: The singleton source tracker
    """
    return SourceTracker()
