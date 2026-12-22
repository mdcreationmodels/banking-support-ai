"""Data models for the multi-agent banking customer support system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class ClassificationLabel(str, Enum):
    POSITIVE_FEEDBACK = "Positive Feedback"
    NEGATIVE_FEEDBACK = "Negative Feedback"
    QUERY = "Query"


class TicketStatus(str, Enum):
    UNRESOLVED = "Unresolved"
    IN_PROGRESS = "In Progress"
    RESOLVED = "Resolved"
    ESCALATED = "Escalated"


class TicketRecord(BaseModel):
    ticket_number: str
    customer_name: Optional[str] = None
    issue_summary: str
    category: str = "General Banking"
    status: str = TicketStatus.UNRESOLVED.value
    priority: str = "Normal"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    resolution_note: Optional[str] = None


class DBAction(BaseModel):
    action_type: str  # "NONE" | "INSERT" | "SELECT" | "SELECT_NOT_FOUND" | "UPDATE" | "SKIPPED"
    table: str = "support_tickets"
    ticket_number: Optional[str] = None
    sql_summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class PromptTrace(BaseModel):
    agent_name: str
    prompt_version: str
    provider: str
    system_prompt: str
    user_prompt: str
    raw_output: str
    latency_ms: float
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class ClassificationOutput(BaseModel):
    label: ClassificationLabel
    confidence: float = Field(ge=0.0, le=1.0)
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    topic: str = "General Banking"
    priority: str = "Normal"
    rationale: str = ""


class AgentResult(BaseModel):
    log_id: Optional[int] = None
    session_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    customer_name: Optional[str] = None
    user_message: str
    classification: ClassificationOutput
    agent_path: list[str]
    response_text: str
    ticket_number: Optional[str] = None
    ticket_record: Optional[TicketRecord] = None
    db_action: DBAction
    prompt_traces: list[PromptTrace] = Field(default_factory=list)
    provider: str
    latency_ms: float
    success: bool = True
    error_message: Optional[str] = None


class EvalCase(BaseModel):
    case_id: str
    category: str  # e.g., "prompt_example", "positive", "negative", "query", "edge_case"
    description: str
    user_message: str
    customer_name: Optional[str] = None
    expected_label: ClassificationLabel
    expected_path: list[str]
    expected_ticket_number: Optional[str] = None
    expected_status: Optional[str] = None
    expect_db_insert: bool = False


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    description: str
    user_message: str
    customer_name: Optional[str] = None
    expected_label: str
    actual_label: str
    classification_correct: bool
    expected_path: str
    actual_path: str
    routing_correct: bool
    format_score: float
    empathy_score: float
    clarity_score: float
    personalization_score: float
    db_integrity_ok: bool
    overall_qa_score: float
    confidence: float
    response_text: str
    ticket_number: Optional[str] = None
    notes: str = ""


class EvalSummary(BaseModel):
    run_timestamp: str
    provider: str
    prompt_version: str
    total_cases: int
    classification_accuracy: float
    macro_f1: float
    routing_success_rate: float
    avg_format_score: float
    avg_empathy_score: float
    avg_clarity_score: float
    avg_personalization_score: float
    db_integrity_rate: float
    overall_qa_score: float
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: dict[str, dict[str, int]]
    case_results: list[EvalCaseResult]


class UserFeedbackEntry(BaseModel):
    id: Optional[int] = None
    log_id: int
    rating: str  # "positive" | "negative"
    corrected_label: Optional[str] = None
    comment: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
