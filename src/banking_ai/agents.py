"""Multi-agent orchestration: Classifier Agent, Feedback Handler Agent, and Query Handler Agent."""

from __future__ import annotations

import json
import time
import uuid
from typing import Optional

from .db import SupportDatabase
from .llm import BaseLLMProvider, extract_ticket_number, get_provider, safe_generate
from .models import (
    AgentResult,
    ClassificationLabel,
    ClassificationOutput,
    DBAction,
    PromptTrace,
    TicketRecord,
    TicketStatus,
)
from .prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    CLASSIFIER_USER_TEMPLATE,
    NEGATIVE_FEEDBACK_SYSTEM_PROMPT,
    NEGATIVE_FEEDBACK_USER_TEMPLATE,
    POSITIVE_FEEDBACK_SYSTEM_PROMPT,
    POSITIVE_FEEDBACK_USER_TEMPLATE,
    PROMPT_VERSION,
    QUERY_HANDLER_SYSTEM_PROMPT,
    QUERY_HANDLER_USER_TEMPLATE,
)


class ClassifierAgent:
    """Categorizes incoming messages into Positive Feedback, Negative Feedback, or Query."""

    name = "Classifier Agent"

    def __init__(self, provider: BaseLLMProvider) -> None:
        self.provider = provider

    def run(
        self,
        user_message: str,
        customer_name: Optional[str] = None,
    ) -> tuple[ClassificationOutput, PromptTrace]:
        start = time.perf_counter()
        user_prompt = CLASSIFIER_USER_TEMPLATE.format(
            customer_name=customer_name or "Not provided",
            user_message=user_message,
        )
        raw_output, actual_provider = safe_generate(
            self.provider,
            CLASSIFIER_SYSTEM_PROMPT,
            user_prompt,
            json_mode=True,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        parsed = json.loads(raw_output)
        label = ClassificationLabel(parsed["label"])
        output = ClassificationOutput(
            label=label,
            confidence=float(parsed.get("confidence", 0.75)),
            sentiment_score=float(parsed.get("sentiment_score", 0.0)),
            topic=str(parsed.get("topic", "General Banking")),
            priority=str(parsed.get("priority", "Normal")),
            rationale=str(parsed.get("rationale", "")),
        )
        trace = PromptTrace(
            agent_name=self.name,
            prompt_version=PROMPT_VERSION,
            provider=actual_provider,
            system_prompt=CLASSIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            raw_output=raw_output,
            latency_ms=latency_ms,
        )
        return output, trace


class FeedbackHandlerAgent:
    """Handles Positive Feedback (warm thank-you) and Negative Feedback (ticket creation + empathy)."""

    positive_name = "Positive Feedback Handler"
    negative_name = "Negative Feedback Handler"

    def __init__(self, provider: BaseLLMProvider, db: SupportDatabase) -> None:
        self.provider = provider
        self.db = db

    def handle_positive(
        self,
        user_message: str,
        classification: ClassificationOutput,
        customer_name: Optional[str] = None,
    ) -> tuple[str, DBAction, PromptTrace]:
        start = time.perf_counter()
        user_prompt = POSITIVE_FEEDBACK_USER_TEMPLATE.format(
            customer_name=customer_name or "Not provided",
            topic=classification.topic,
            sentiment_score=classification.sentiment_score,
            user_message=user_message,
        )
        raw_output, actual_provider = safe_generate(
            self.provider,
            POSITIVE_FEEDBACK_SYSTEM_PROMPT,
            user_prompt,
            json_mode=False,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        db_action = DBAction(
            action_type="NONE",
            table="support_tickets",
            sql_summary="No database write required for positive feedback.",
        )
        trace = PromptTrace(
            agent_name=self.positive_name,
            prompt_version=PROMPT_VERSION,
            provider=actual_provider,
            system_prompt=POSITIVE_FEEDBACK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            raw_output=raw_output,
            latency_ms=latency_ms,
        )
        return raw_output, db_action, trace

    def handle_negative(
        self,
        user_message: str,
        classification: ClassificationOutput,
        customer_name: Optional[str] = None,
    ) -> tuple[str, TicketRecord, DBAction, PromptTrace]:
        start = time.perf_counter()
        ticket = self.db.create_ticket(
            issue_summary=user_message,
            customer_name=customer_name,
            category=classification.topic,
            priority=classification.priority,
            status=TicketStatus.UNRESOLVED.value,
        )
        user_prompt = NEGATIVE_FEEDBACK_USER_TEMPLATE.format(
            customer_name=customer_name or "Not provided",
            ticket_number=ticket.ticket_number,
            topic=classification.topic,
            priority=classification.priority,
            user_message=user_message,
        )
        raw_output, actual_provider = safe_generate(
            self.provider,
            NEGATIVE_FEEDBACK_SYSTEM_PROMPT,
            user_prompt,
            json_mode=False,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        db_action = DBAction(
            action_type="INSERT",
            table="support_tickets",
            ticket_number=ticket.ticket_number,
            sql_summary=(
                f"INSERT INTO support_tickets (ticket_number, customer_name, category, status, priority) "
                f"VALUES ('{ticket.ticket_number}', '{ticket.customer_name or 'NULL'}', "
                f"'{ticket.category}', '{ticket.status}', '{ticket.priority}')"
            ),
            details=ticket.model_dump(),
        )
        trace = PromptTrace(
            agent_name=self.negative_name,
            prompt_version=PROMPT_VERSION,
            provider=actual_provider,
            system_prompt=NEGATIVE_FEEDBACK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            raw_output=raw_output,
            latency_ms=latency_ms,
        )
        return raw_output, ticket, db_action, trace


class QueryHandlerAgent:
    """Extracts a ticket number, queries support_tickets, and formats the status response."""

    name = "Query Handler"

    def __init__(self, provider: BaseLLMProvider, db: SupportDatabase) -> None:
        self.provider = provider
        self.db = db

    def run(
        self,
        user_message: str,
        customer_name: Optional[str] = None,
    ) -> tuple[str, Optional[TicketRecord], DBAction, PromptTrace]:
        start = time.perf_counter()
        ticket_number = extract_ticket_number(user_message)
        ticket: Optional[TicketRecord] = None

        if ticket_number is None:
            status_str = "NO_TICKET_ID"
            issue_summary = "N/A"
            resolution_note = "N/A"
            db_action = DBAction(
                action_type="SKIPPED",
                table="support_tickets",
                sql_summary="No ticket number found in message; skipped SELECT query.",
            )
        else:
            ticket = self.db.get_ticket(ticket_number)
            if ticket is None:
                status_str = "NOT_FOUND"
                issue_summary = "N/A"
                resolution_note = "N/A"
                db_action = DBAction(
                    action_type="SELECT_NOT_FOUND",
                    table="support_tickets",
                    ticket_number=ticket_number,
                    sql_summary=f"SELECT * FROM support_tickets WHERE ticket_number = '{ticket_number}' -> 0 rows",
                )
            else:
                status_str = ticket.status
                issue_summary = ticket.issue_summary
                resolution_note = ticket.resolution_note or "N/A"
                db_action = DBAction(
                    action_type="SELECT",
                    table="support_tickets",
                    ticket_number=ticket.ticket_number,
                    sql_summary=(
                        f"SELECT * FROM support_tickets WHERE ticket_number = '{ticket.ticket_number}' "
                        f"-> 1 row (status='{ticket.status}')"
                    ),
                    details=ticket.model_dump(),
                )

        user_prompt = QUERY_HANDLER_USER_TEMPLATE.format(
            customer_name=customer_name or "Not provided",
            ticket_number=ticket_number or "None",
            status=status_str,
            issue_summary=issue_summary,
            resolution_note=resolution_note,
        )
        raw_output, actual_provider = safe_generate(
            self.provider,
            QUERY_HANDLER_SYSTEM_PROMPT,
            user_prompt,
            json_mode=False,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        trace = PromptTrace(
            agent_name=self.name,
            prompt_version=PROMPT_VERSION,
            provider=actual_provider,
            system_prompt=QUERY_HANDLER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            raw_output=raw_output,
            latency_ms=latency_ms,
        )
        return raw_output, ticket, db_action, trace


class SupportOrchestrator:
    """Coordinates Classifier -> Feedback Handler / Query Handler and persists full audit logs."""

    def __init__(
        self,
        db: Optional[SupportDatabase] = None,
        provider_mode: str = "auto",
        provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.db = db or SupportDatabase()
        self.provider = provider or get_provider(provider_mode)
        self.classifier = ClassifierAgent(self.provider)
        self.feedback_handler = FeedbackHandlerAgent(self.provider, self.db)
        self.query_handler = QueryHandlerAgent(self.provider, self.db)

    def handle_message(
        self,
        user_message: str,
        customer_name: Optional[str] = None,
        session_id: Optional[str] = None,
        persist_log: bool = True,
    ) -> AgentResult:
        cleaned_message = (user_message or "").strip()
        cleaned_name = customer_name.strip() if customer_name and customer_name.strip() else None
        sid = session_id or uuid.uuid4().hex[:12]

        total_start = time.perf_counter()
        traces: list[PromptTrace] = []
        agent_path: list[str] = [self.classifier.name]
        ticket: Optional[TicketRecord] = None
        ticket_number: Optional[str] = None
        db_action = DBAction(action_type="NONE", sql_summary="No database action.")
        classification = ClassificationOutput(
            label=ClassificationLabel.NEGATIVE_FEEDBACK,
            confidence=0.0,
            sentiment_score=0.0,
            topic="General Banking",
            rationale="",
        )
        response_text = ""
        success = True
        error_message: Optional[str] = None

        try:
            if not cleaned_message:
                raise ValueError("Customer message cannot be empty.")

            classification, cls_trace = self.classifier.run(cleaned_message, cleaned_name)
            traces.append(cls_trace)

            if classification.label == ClassificationLabel.POSITIVE_FEEDBACK:
                agent_path.append(FeedbackHandlerAgent.positive_name)
                response_text, db_action, handler_trace = self.feedback_handler.handle_positive(
                    cleaned_message, classification, cleaned_name
                )
                traces.append(handler_trace)

            elif classification.label == ClassificationLabel.NEGATIVE_FEEDBACK:
                agent_path.append(FeedbackHandlerAgent.negative_name)
                response_text, ticket, db_action, handler_trace = self.feedback_handler.handle_negative(
                    cleaned_message, classification, cleaned_name
                )
                ticket_number = ticket.ticket_number
                traces.append(handler_trace)

            else:
                agent_path.append(QueryHandlerAgent.name)
                response_text, ticket, db_action, handler_trace = self.query_handler.run(
                    cleaned_message, cleaned_name
                )
                ticket_number = ticket.ticket_number if ticket else db_action.ticket_number
                traces.append(handler_trace)

        except Exception as exc:
            success = False
            error_message = str(exc)
            response_text = (
                "We encountered an internal issue while processing your request. "
                "Please try again shortly."
            )

        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
        active_provider = traces[-1].provider if traces else self.provider.name

        result = AgentResult(
            session_id=sid,
            customer_name=cleaned_name,
            user_message=cleaned_message,
            classification=classification,
            agent_path=agent_path,
            response_text=response_text,
            ticket_number=ticket_number,
            ticket_record=ticket,
            db_action=db_action,
            prompt_traces=traces,
            provider=active_provider,
            latency_ms=total_latency_ms,
            success=success,
            error_message=error_message,
        )

        if persist_log:
            result.log_id = self.db.log_interaction(result)

        return result
