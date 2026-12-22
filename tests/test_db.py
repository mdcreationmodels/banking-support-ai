"""Unit tests for the SQLite support database layer."""

from __future__ import annotations

import re
from pathlib import Path

from banking_ai.db import SupportDatabase
from banking_ai.models import TicketStatus, UserFeedbackEntry


def test_seed_includes_prompt_example_ticket(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=True)
    ticket = db.get_ticket("650932")
    assert ticket is not None
    assert ticket.status == TicketStatus.RESOLVED.value


def test_create_unique_six_digit_tickets(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=False)
    ids = set()
    for i in range(40):
        rec = db.create_ticket(issue_summary=f"Issue {i}", customer_name=f"User {i}")
        assert re.fullmatch(r"\d{6}", rec.ticket_number)
        assert rec.status == TicketStatus.UNRESOLVED.value
        assert rec.ticket_number not in ids
        ids.add(rec.ticket_number)


def test_update_ticket_status_and_note(tmp_path: Path) -> None:
    db = SupportDatabase(tmp_path / "test.db", seed=False)
    rec = db.create_ticket(issue_summary="Card replacement missing")
    updated = db.update_ticket_status(rec.ticket_number, TicketStatus.IN_PROGRESS.value, "Dispatched via courier.")
    assert updated is not None
    assert updated.status == TicketStatus.IN_PROGRESS.value
    assert updated.resolution_note == "Dispatched via courier."


def test_feedback_loop_recording(tmp_path: Path) -> None:
    from banking_ai.agents import SupportOrchestrator

    db = SupportDatabase(tmp_path / "test.db", seed=True)
    orch = SupportOrchestrator(db=db, provider_mode="local")
    res = orch.handle_message("Thanks for sorting out my net banking login issue.")
    assert res.log_id is not None

    fb_id = db.record_feedback(
        UserFeedbackEntry(
            log_id=res.log_id,
            rating="positive",
            corrected_label=None,
            comment="Warm and accurate!",
        )
    )
    assert fb_id > 0
    rows = db.list_feedback()
    assert len(rows) == 1
    assert rows[0]["rating"] == "positive"
    metrics = db.get_operational_metrics()
    assert metrics["feedback_total"] == 1
    assert metrics["feedback_satisfaction_rate"] == 100.0
