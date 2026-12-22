"""SQLite persistence layer for support_tickets, interaction_logs, and user_feedback_log."""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .models import (
    AgentResult,
    TicketRecord,
    TicketStatus,
    UserFeedbackEntry,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "banking_support.db"

SEED_TICKETS: list[dict[str, Any]] = [
    {
        "ticket_number": "650932",
        "customer_name": "Aarav Mehta",
        "issue_summary": "Duplicate ATM withdrawal fee posted on savings statement.",
        "category": "ATM / Fees",
        "status": TicketStatus.RESOLVED.value,
        "priority": "Normal",
        "created_at": "2026-12-10T09:15:00+00:00",
        "updated_at": "2026-12-12T14:40:00+00:00",
        "resolution_note": "Fee reversed and credited back to account.",
    },
    {
        "ticket_number": "412809",
        "customer_name": "Priya Nair",
        "issue_summary": "International wire transfer delayed beyond 3 business days.",
        "category": "Transfers & Wires",
        "status": TicketStatus.IN_PROGRESS.value,
        "priority": "High",
        "created_at": "2026-12-18T11:22:00+00:00",
        "updated_at": "2026-12-20T16:05:00+00:00",
        "resolution_note": "Correspondent bank trace initiated.",
    },
    {
        "ticket_number": "784521",
        "customer_name": "Daniel Brooks",
        "issue_summary": "Debit card replacement still hasn't arrived after 10 days.",
        "category": "Debit Card",
        "status": TicketStatus.UNRESOLVED.value,
        "priority": "Normal",
        "created_at": "2026-12-19T08:05:00+00:00",
        "updated_at": "2026-12-19T08:05:00+00:00",
        "resolution_note": None,
    },
    {
        "ticket_number": "539204",
        "customer_name": "Elena Garcia",
        "issue_summary": "Unauthorized charge alert on credit card ending 4419.",
        "category": "Fraud & Security",
        "status": TicketStatus.ESCALATED.value,
        "priority": "Urgent",
        "created_at": "2026-12-20T19:47:00+00:00",
        "updated_at": "2026-12-21T07:30:00+00:00",
        "resolution_note": "Card temporarily locked; fraud investigation team assigned.",
    },
    {
        "ticket_number": "298114",
        "customer_name": "Liam O'Connor",
        "issue_summary": "Net banking password reset OTP not arriving via SMS.",
        "category": "Net Banking / Login",
        "status": TicketStatus.RESOLVED.value,
        "priority": "Normal",
        "created_at": "2026-12-14T13:10:00+00:00",
        "updated_at": "2026-12-14T17:55:00+00:00",
        "resolution_note": "SMS gateway route refreshed; customer confirmed login.",
    },
    {
        "ticket_number": "874310",
        "customer_name": "Maya Chen",
        "issue_summary": "Mobile check deposit held longer than standard clearing window.",
        "category": "Deposits & Checks",
        "status": TicketStatus.IN_PROGRESS.value,
        "priority": "Normal",
        "created_at": "2026-12-21T10:12:00+00:00",
        "updated_at": "2026-12-21T15:20:00+00:00",
        "resolution_note": "Verification team reviewing check endorsement.",
    },
    {
        "ticket_number": "104578",
        "customer_name": "Noah Patel",
        "issue_summary": "Auto-loan EMI autopay date update not reflected on dashboard.",
        "category": "Loans & EMI",
        "status": TicketStatus.UNRESOLVED.value,
        "priority": "Low",
        "created_at": "2026-12-21T16:40:00+00:00",
        "updated_at": "2026-12-21T16:40:00+00:00",
        "resolution_note": None,
    },
    {
        "ticket_number": "923415",
        "customer_name": "Sofia Alvarez",
        "issue_summary": "Credit card cashback reward points missing from monthly statement.",
        "category": "Credit Card",
        "status": TicketStatus.RESOLVED.value,
        "priority": "Low",
        "created_at": "2026-12-08T12:00:00+00:00",
        "updated_at": "2026-12-11T09:45:00+00:00",
        "resolution_note": "Missing 1,450 points manually credited.",
    },
]


class SupportDatabase:
    """Thread-safe SQLite database wrapper for banking support operations."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH, seed: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()
        if seed:
            self.seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_number TEXT PRIMARY KEY,
                    customer_name TEXT,
                    issue_summary TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'General Banking',
                    status TEXT NOT NULL DEFAULT 'Unresolved',
                    priority TEXT NOT NULL DEFAULT 'Normal',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    resolution_note TEXT
                );

                CREATE TABLE IF NOT EXISTS interaction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    customer_name TEXT,
                    user_message TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    sentiment_score REAL NOT NULL,
                    topic TEXT NOT NULL DEFAULT 'General Banking',
                    agent_path TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    ticket_number TEXT,
                    db_action_type TEXT NOT NULL,
                    db_action_detail TEXT NOT NULL,
                    prompt_traces_json TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    success INTEGER NOT NULL DEFAULT 1,
                    error_message TEXT
                );

                CREATE TABLE IF NOT EXISTS user_feedback_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_id INTEGER NOT NULL,
                    rating TEXT NOT NULL CHECK (rating IN ('positive', 'negative')),
                    corrected_label TEXT,
                    comment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (log_id) REFERENCES interaction_logs(id)
                );
                """
            )

    def seed_defaults(self) -> None:
        """Idempotently seed sample banking tickets if the table is empty."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
            if count > 0:
                return
            conn.executemany(
                """
                INSERT OR IGNORE INTO support_tickets (
                    ticket_number, customer_name, issue_summary, category,
                    status, priority, created_at, updated_at, resolution_note
                ) VALUES (
                    :ticket_number, :customer_name, :issue_summary, :category,
                    :status, :priority, :created_at, :updated_at, :resolution_note
                )
                """,
                SEED_TICKETS,
            )

    def generate_unique_ticket_number(self, max_attempts: int = 50) -> str:
        """Generate a unique 6-digit ticket ID not already present in support_tickets."""
        with self._connect() as conn:
            for _ in range(max_attempts):
                candidate = str(100000 + secrets.randbelow(900000))
                row = conn.execute(
                    "SELECT 1 FROM support_tickets WHERE ticket_number = ?",
                    (candidate,),
                ).fetchone()
                if row is None:
                    return candidate
        raise RuntimeError("Unable to generate a unique 6-digit ticket number after max attempts.")

    def create_ticket(
        self,
        issue_summary: str,
        customer_name: Optional[str] = None,
        category: str = "General Banking",
        priority: str = "Normal",
        status: str = TicketStatus.UNRESOLVED.value,
        ticket_number: Optional[str] = None,
        resolution_note: Optional[str] = None,
    ) -> TicketRecord:
        """Insert a new ticket into support_tickets and return the persisted record."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            attempts = 1 if ticket_number else 50
            chosen_id = ticket_number
            for _ in range(attempts):
                if chosen_id is None:
                    chosen_id = str(100000 + secrets.randbelow(900000))
                try:
                    conn.execute(
                        """
                        INSERT INTO support_tickets (
                            ticket_number, customer_name, issue_summary, category,
                            status, priority, created_at, updated_at, resolution_note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chosen_id,
                            customer_name.strip() if customer_name and customer_name.strip() else None,
                            issue_summary.strip(),
                            category,
                            status,
                            priority,
                            now,
                            now,
                            resolution_note,
                        ),
                    )
                    return TicketRecord(
                        ticket_number=chosen_id,
                        customer_name=customer_name.strip() if customer_name and customer_name.strip() else None,
                        issue_summary=issue_summary.strip(),
                        category=category,
                        status=status,
                        priority=priority,
                        created_at=now,
                        updated_at=now,
                        resolution_note=resolution_note,
                    )
                except sqlite3.IntegrityError:
                    if ticket_number is not None:
                        raise
                    chosen_id = None
        raise RuntimeError("Failed to insert unique ticket number.")

    def get_ticket(self, ticket_number: str) -> Optional[TicketRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM support_tickets WHERE ticket_number = ?",
                (ticket_number.strip(),),
            ).fetchone()
            if row is None:
                return None
            return TicketRecord(**dict(row))

    def list_tickets(self, status_filter: Optional[str] = None, limit: int = 200) -> list[TicketRecord]:
        with self._connect() as conn:
            if status_filter and status_filter != "All":
                rows = conn.execute(
                    "SELECT * FROM support_tickets WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM support_tickets ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [TicketRecord(**dict(r)) for r in rows]

    def update_ticket_status(
        self,
        ticket_number: str,
        new_status: str,
        resolution_note: Optional[str] = None,
    ) -> Optional[TicketRecord]:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            if resolution_note is not None:
                conn.execute(
                    """
                    UPDATE support_tickets
                    SET status = ?, resolution_note = ?, updated_at = ?
                    WHERE ticket_number = ?
                    """,
                    (new_status, resolution_note.strip() or None, now, ticket_number.strip()),
                )
            else:
                conn.execute(
                    """
                    UPDATE support_tickets
                    SET status = ?, updated_at = ?
                    WHERE ticket_number = ?
                    """,
                    (new_status, now, ticket_number.strip()),
                )
        return self.get_ticket(ticket_number)

    def log_interaction(self, result: AgentResult) -> int:
        traces_payload = json.dumps([t.model_dump() for t in result.prompt_traces], ensure_ascii=False)
        db_action_payload = json.dumps(result.db_action.model_dump(), ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO interaction_logs (
                    timestamp, session_id, customer_name, user_message,
                    classification, confidence, sentiment_score, topic,
                    agent_path, response_text, ticket_number,
                    db_action_type, db_action_detail, prompt_traces_json,
                    provider, latency_ms, success, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.timestamp,
                    result.session_id,
                    result.customer_name,
                    result.user_message,
                    result.classification.label.value,
                    result.classification.confidence,
                    result.classification.sentiment_score,
                    result.classification.topic,
                    " → ".join(result.agent_path),
                    result.response_text,
                    result.ticket_number,
                    result.db_action.action_type,
                    db_action_payload,
                    traces_payload,
                    result.provider,
                    result.latency_ms,
                    1 if result.success else 0,
                    result.error_message,
                ),
            )
            return int(cursor.lastrowid)

    def list_interactions(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interaction_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["success"] = bool(d["success"])
                try:
                    d["db_action"] = json.loads(d["db_action_detail"])
                except json.JSONDecodeError:
                    d["db_action"] = {}
                try:
                    d["prompt_traces"] = json.loads(d["prompt_traces_json"])
                except json.JSONDecodeError:
                    d["prompt_traces"] = []
                items.append(d)
            return items

    def record_feedback(self, entry: UserFeedbackEntry) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO user_feedback_log (log_id, rating, corrected_label, comment, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (entry.log_id, entry.rating, entry.corrected_label, entry.comment, entry.created_at),
            )
            return int(cursor.lastrowid)

    def list_feedback(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, l.user_message, l.classification AS predicted_label, l.agent_path
                FROM user_feedback_log f
                JOIN interaction_logs l ON l.id = f.log_id
                ORDER BY f.id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_operational_metrics(self) -> dict[str, Any]:
        """Compute aggregate ticket and agent operational KPIs for the LLMOps dashboard."""
        with self._connect() as conn:
            total_tickets = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
            ticket_by_status = {
                row["status"]: row["cnt"]
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM support_tickets GROUP BY status"
                ).fetchall()
            }
            total_interactions = conn.execute("SELECT COUNT(*) FROM interaction_logs").fetchone()[0]
            successful_interactions = conn.execute(
                "SELECT COUNT(*) FROM interaction_logs WHERE success = 1"
            ).fetchone()[0]
            avg_latency = conn.execute(
                "SELECT COALESCE(AVG(latency_ms), 0.0) FROM interaction_logs"
            ).fetchone()[0]
            by_class = {
                row["classification"]: row["cnt"]
                for row in conn.execute(
                    "SELECT classification, COUNT(*) AS cnt FROM interaction_logs GROUP BY classification"
                ).fetchall()
            }
            feedback_total = conn.execute("SELECT COUNT(*) FROM user_feedback_log").fetchone()[0]
            feedback_pos = conn.execute(
                "SELECT COUNT(*) FROM user_feedback_log WHERE rating = 'positive'"
            ).fetchone()[0]

        success_rate = (successful_interactions / total_interactions * 100.0) if total_interactions else 100.0
        fb_sat = (feedback_pos / feedback_total * 100.0) if feedback_total else 0.0
        return {
            "total_tickets": total_tickets,
            "ticket_by_status": ticket_by_status,
            "total_interactions": total_interactions,
            "successful_interactions": successful_interactions,
            "failed_interactions": total_interactions - successful_interactions,
            "success_rate": round(success_rate, 2),
            "avg_latency_ms": round(float(avg_latency), 2),
            "by_classification": by_class,
            "feedback_total": feedback_total,
            "feedback_positive": feedback_pos,
            "feedback_satisfaction_rate": round(fb_sat, 2),
        }
