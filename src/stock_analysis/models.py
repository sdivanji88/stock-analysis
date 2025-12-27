"""
Core data models for the stock analysis multi-agent system.

These models use a hybrid approach: structured metadata (Pydantic models) for type safety
and programmatic operations, combined with natural language content for LLM communication.

Design rationale: This separation allows the orchestrator to make routing decisions based
on structured data (status, agent_type) while preserving rich natural language context for
agent-to-agent communication and final output generation.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class AgentType(str, Enum):
    """
    Agent types in the stock analysis workflow.

    Using an enum prevents routing errors from typos and provides IDE autocomplete.
    Each agent has a single, well-defined responsibility.
    """

    PLANNER = "planner"
    FUNDAMENTAL_ANALYST = "fundamental_analyst"
    TECHNICAL_ANALYST = "technical_analyst"
    RISK_ANALYST = "risk_analyst"
    SUMMARIZER = "summarizer"
    EDITOR = "editor"


class TaskStatus(str, Enum):
    """
    Status of an agent task.

    Note: Deliberately omits "CANCELLED" status. Following the principle of "define errors
    out of existence", we don't allow task cancellation - tasks either complete or fail.
    This eliminates the complexity of handling partially-cancelled workflow states.
    """

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class Source(BaseModel):
    """
    Represents a source citation (web page, financial report, SEC filing, etc.).

    Design rationale: Hides the complexity of different source types behind a unified
    interface. Citation formatting logic is pulled into the model rather than scattered
    across agents, following the "deep module" principle.
    """

    title: str
    url: str
    source_type: str = Field(
        default="web",
        description="Type of source: 'web', 'pdf', 'sec_filing', 'financial_report', etc.",
    )
    authors: Optional[list[str]] = None
    publication_date: Optional[datetime] = None
    relevance_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Relevance score from 0.0 to 1.0",
    )
    summary: Optional[str] = Field(
        default=None,
        description="Brief summary of the source content",
    )

    @field_validator("relevance_score")
    @classmethod
    def validate_relevance_score(cls, v: Optional[float]) -> Optional[float]:
        """Ensure relevance score is within valid range if provided."""
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("Relevance score must be between 0.0 and 1.0")
        return v

    def to_citation(self, style: str = "simple") -> str:
        """
        Generate a formatted citation string.

        Args:
            style: Citation style - "simple" (default) or "apa"

        Returns:
            Formatted citation string

        Design note: By centralizing citation formatting here, we ensure consistency
        across all agents and avoid duplicating this logic in multiple places.
        """
        if style == "apa":
            author_str = ""
            if self.authors:
                if len(self.authors) == 1:
                    author_str = f"{self.authors[0]}. "
                elif len(self.authors) == 2:
                    author_str = f"{self.authors[0]} & {self.authors[1]}. "
                else:
                    author_str = f"{self.authors[0]} et al. "

            date_str = ""
            if self.publication_date:
                date_str = f"({self.publication_date.year}). "

            return f"{author_str}{date_str}{self.title}. Retrieved from {self.url}"

        # Simple style (default)
        return f"[{self.title}]({self.url})"


class AgentTask(BaseModel):
    """
    Represents work to be done by an agent.

    Design rationale: This simple interface hides task routing complexity. Agents receive
    clear instructions without needing to understand the full workflow or orchestration
    logic. The orchestrator handles all routing based on agent_type.
    """

    task_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique identifier for this task",
    )
    agent_type: AgentType = Field(
        description="Which agent should handle this task"
    )
    description: str = Field(
        description="Natural language description of the task"
    )
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured context from previous workflow steps (prior agent results, etc.)",
    )
    max_results: Optional[int] = Field(
        default=None,
        description="Optional constraint on number of results to return",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional task-specific metadata",
    )


class AgentResult(BaseModel):
    """
    Result returned after an agent completes a task.

    Design rationale: Hybrid format allows orchestrator to route based on status while
    preserving rich natural language output for downstream consumption. The content field
    contains markdown-formatted analysis, while structured metadata enables programmatic
    decision-making.
    """

    task_id: str = Field(description="ID of the task this result corresponds to")
    agent_type: AgentType = Field(description="Agent that produced this result")
    status: TaskStatus = Field(description="Status of task execution")
    content: str = Field(
        default="",
        description="Natural language markdown-formatted result content",
    )
    sources: list[Source] = Field(
        default_factory=list,
        description="Citations and sources used in this analysis",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Agent-specific structured metadata (metrics, scores, etc.)",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if status is FAILED",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this result was generated",
    )

    @field_validator("error")
    @classmethod
    def validate_error(cls, v: Optional[str], info: Any) -> Optional[str]:
        """
        Ensure error message is provided when status is FAILED.

        Design note: This validator enforces consistency - failed tasks must explain why.
        This prevents silent failures and aids debugging.
        """
        status = info.data.get("status")
        if status == TaskStatus.FAILED and not v:
            raise ValueError("Error message required when status is FAILED")
        return v


class ResearchPlan(BaseModel):
    """
    Structured research plan created by the Planner agent.

    Design rationale: Separates "what to research" (Planner's job) from "how to execute"
    (Orchestrator's job). This follows the single responsibility principle - the Planner
    focuses on query strategy, the Orchestrator handles execution.
    """

    queries: list[str] = Field(
        description="List of search queries to execute for comprehensive analysis"
    )
    focus_areas: list[str] = Field(
        description="Key topics and aspects to emphasize in the analysis"
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Constraints like date ranges, source types, geographic focus, etc.",
    )
    reasoning: str = Field(
        description="Chain-of-thought explanation of the research strategy"
    )
    company_ticker: Optional[str] = Field(
        default=None,
        description="Stock ticker symbol if applicable (e.g., 'TSLA', 'AAPL')",
    )
    analysis_type: str = Field(
        default="comprehensive",
        description="Type of analysis: 'comprehensive', 'fundamental_only', 'technical_only', etc.",
    )


class EditorFeedback(BaseModel):
    """
    Quality assessment from the Editor agent.

    Design rationale: Structured enough for orchestrator to make programmatic decisions
    (e.g., re-research if not approved), while preserving detailed natural language
    feedback for improvement iterations.
    """

    approved: bool = Field(
        description="Whether the analysis meets quality standards for delivery"
    )
    critique: str = Field(
        description="Detailed natural language feedback on the analysis quality"
    )
    missing_topics: list[str] = Field(
        default_factory=list,
        description="Important topics or aspects that are missing from the analysis",
    )
    refinement_suggestions: list[str] = Field(
        default_factory=list,
        description="Specific suggestions for improving the analysis",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the approval decision (0.0 to 1.0)",
    )
    rating: Optional[dict[str, float]] = Field(
        default=None,
        description="Optional dimensional ratings (accuracy, completeness, coherence, etc.)",
    )

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """Ensure confidence score is within valid range."""
        if not (0.0 <= v <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
        return v


class StockRecommendation(str, Enum):
    """
    Investment recommendation classification.

    Used by the Summarizer agent to provide a clear action recommendation.
    """

    STRONG_BUY = "strong_buy"
    BUY = "buy"
    HOLD = "hold"
    SELL = "sell"
    STRONG_SELL = "strong_sell"


class AnalysisReport(BaseModel):
    """
    Final comprehensive stock analysis report.

    This is the end product delivered to the user, containing all analysis results,
    sources, and a clear recommendation.
    """

    company_name: str = Field(description="Name of the company analyzed")
    ticker: Optional[str] = Field(
        default=None,
        description="Stock ticker symbol",
    )
    recommendation: StockRecommendation = Field(
        description="Investment recommendation: strong_buy, buy, hold, sell, strong_sell"
    )
    summary: str = Field(
        description="Executive summary of the analysis (2-3 paragraphs)"
    )
    fundamental_analysis: str = Field(
        description="Detailed fundamental analysis section"
    )
    technical_analysis: str = Field(
        description="Detailed technical analysis section"
    )
    risk_assessment: str = Field(
        description="Detailed risk assessment section"
    )
    conclusion: str = Field(
        description="Final conclusion and actionable insights"
    )
    sources: list[Source] = Field(
        default_factory=list,
        description="All sources cited in the analysis",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (analysis date, model version, etc.)",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this report was generated",
    )
