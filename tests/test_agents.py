"""Unit tests for ClassifierAgent, FeedbackHandlerAgent, QueryHandlerAgent, and Orchestrator."""

from __future__ import annotations

import re
from pathlib import Path

from banking_ai.agents import SupportOrchestrator
from banking_ai.db import SupportDatabase
from banking_ai.llm import extract_ticket_number
from banking_ai.models import ClassificationLabel


def test_example_1_positive_feedback_without_name(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    res = orch.handle_message("Thanks for sorting out my net banking login issue.")
    assert res.success is True
    assert res.classification.label == ClassificationLabel.POSITIVE_FEEDBACK
    assert res.agent_path == ["Classifier Agent", "Positive Feedback Handler"]
    assert "Thank you for your kind words!" in res.response_text
    assert "Not provided" not in res.response_text
    assert res.db_action.action_type == "NONE"
    assert len(res.prompt_traces) == 2


def test_positive_feedback_personalized_with_name(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    res = orch.handle_message("Thanks for resolving my credit card issue.", customer_name="Priya")
    assert res.classification.label == ClassificationLabel.POSITIVE_FEEDBACK
    assert "Thank you for your kind words, Priya! We’re delighted to assist you." in res.response_text


def test_example_2_negative_feedback_creates_unresolved_ticket(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    res = orch.handle_message("My debit card replacement still hasn’t arrived.", customer_name="Daniel Brooks")
    assert res.success is True
    assert res.classification.label == ClassificationLabel.NEGATIVE_FEEDBACK
    assert res.agent_path == ["Classifier Agent", "Negative Feedback Handler"]
    assert res.ticket_number is not None
    assert re.fullmatch(r"\d{6}", res.ticket_number)
    assert res.db_action.action_type == "INSERT"
    assert f"We apologize for the inconvenience. A new ticket #{res.ticket_number}" in res.response_text

    persisted = db.get_ticket(res.ticket_number)
    assert persisted is not None
    assert persisted.status == "Unresolved"
    assert persisted.customer_name == "Daniel Brooks"


def test_example_3_query_handler_resolved_ticket(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    res = orch.handle_message("Could you check the status of ticket 650932?")
    assert res.success is True
    assert res.classification.label == ClassificationLabel.QUERY
    assert res.agent_path == ["Classifier Agent", "Query Handler"]
    assert res.ticket_number == "650932"
    assert res.db_action.action_type == "SELECT"
    assert "Your ticket #650932 is currently marked as: Resolved." in res.response_text


def test_query_roundtrip_after_negative_feedback(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    neg = orch.handle_message("My ATM withdrawal failed and deducted money twice.", customer_name="Rohan")
    assert neg.ticket_number is not None

    q1 = orch.handle_message(f"What is the status of ticket #{neg.ticket_number}?")
    assert f"Your ticket #{neg.ticket_number} is currently marked as: Unresolved." in q1.response_text

    db.update_ticket_status(neg.ticket_number, "Resolved", "Refund posted.")
    q2 = orch.handle_message(f"Check ticket {neg.ticket_number}")
    assert f"Your ticket #{neg.ticket_number} is currently marked as: Resolved." in q2.response_text
    assert "Refund posted." in q2.response_text


def test_edge_cases(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")

    # Polite complaint with contrast conjunction
    polite_comp = orch.handle_message("I appreciate the agent being polite, however my credit card is still blocked.")
    assert polite_comp.classification.label == ClassificationLabel.NEGATIVE_FEEDBACK

    # Missing ticket ID
    missing_id = orch.handle_message("Can you check the status of my ticket?")
    assert missing_id.classification.label == ClassificationLabel.QUERY
    assert missing_id.db_action.action_type == "SKIPPED"
    assert "6-digit" in missing_id.response_text

    # Unknown ticket ID
    unknown = orch.handle_message("Could you check ticket 999888?")
    assert unknown.classification.label == ClassificationLabel.QUERY
    assert unknown.db_action.action_type == "SELECT_NOT_FOUND"
    assert "999888" in unknown.response_text

    # Empty message handled cleanly and logged as failed run
    empty = orch.handle_message("   ")
    assert empty.success is False
    assert empty.error_message is not None


def test_extract_ticket_number_variants() -> None:
    assert extract_ticket_number("Could you check the status of ticket 650932?") == "650932"
    assert extract_ticket_number("Track #298114") == "298114"
    assert extract_ticket_number("Reference ID: 874310 please") == "874310"
    assert extract_ticket_number("No ticket here at all.") is None
