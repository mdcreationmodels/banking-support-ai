"""LLMOps evaluation suite covering classification, routing, DB integrity, and QA response rubrics."""

from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .agents import (
    ClassifierAgent,
    FeedbackHandlerAgent,
    QueryHandlerAgent,
    SupportOrchestrator,
)
from .db import SupportDatabase
from .llm import BaseLLMProvider, get_provider
from .models import (
    ClassificationLabel,
    EvalCase,
    EvalCaseResult,
    EvalSummary,
)
from .prompts import PROMPT_VERSION

POS_PATH = [ClassifierAgent.name, FeedbackHandlerAgent.positive_name]
NEG_PATH = [ClassifierAgent.name, FeedbackHandlerAgent.negative_name]
QRY_PATH = [ClassifierAgent.name, QueryHandlerAgent.name]

EVAL_CASES: list[EvalCase] = [
    # --- Prompt Examples ---
    EvalCase(
        case_id="EX-01",
        category="prompt_example",
        description="Prompt Example 1: gratitude for resolved login issue",
        user_message="Thanks for sorting out my net banking login issue.",
        customer_name=None,
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="EX-02",
        category="prompt_example",
        description="Prompt Example 2: delayed debit card replacement",
        user_message="My debit card replacement still hasn’t arrived.",
        customer_name="Daniel Brooks",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="EX-03",
        category="prompt_example",
        description="Prompt Example 3: status check on resolved ticket 650932",
        user_message="Could you check the status of ticket 650932?",
        customer_name="Aarav Mehta",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="650932",
        expected_status="Resolved",
    ),
    # --- Positive Feedback ---
    EvalCase(
        case_id="POS-01",
        category="positive",
        description="Credit card issue gratitude with customer name",
        user_message="Thanks for resolving my credit card issue so quickly!",
        customer_name="Priya",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-02",
        category="positive",
        description="Praise for helpful support agent",
        user_message="The support representative was super polite and helpful today.",
        customer_name="Elena",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-03",
        category="positive",
        description="Mobile banking app satisfaction",
        user_message="Love the new mobile banking app experience, transfers are seamless!",
        customer_name="Marcus",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-04",
        category="positive",
        description="Appreciation for quick refund",
        user_message="Really appreciate how fast the ATM fee was refunded back to my account.",
        customer_name="Sofia",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-05",
        category="positive",
        description="Short casual thanks",
        user_message="Awesome job team, thank you!",
        customer_name=None,
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-06",
        category="positive",
        description="Praise referencing a specific closed ticket",
        user_message="Thank you for resolving ticket 650932 so smoothly.",
        customer_name="Aarav",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-07",
        category="positive",
        description="Gratitude for loan autopay help",
        user_message="I'm very satisfied with how quickly my EMI autopay question was handled.",
        customer_name="Noah",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    EvalCase(
        case_id="POS-08",
        category="positive",
        description="Kudos for swift fraud team response",
        user_message="Wonderful service! Your team locked my card immediately when I called.",
        customer_name="Chloe",
        expected_label=ClassificationLabel.POSITIVE_FEEDBACK,
        expected_path=POS_PATH,
    ),
    # --- Negative Feedback ---
    EvalCase(
        case_id="NEG-01",
        category="negative",
        description="Duplicate charge complaint",
        user_message="I was charged twice at the ATM and nobody has refunded me yet.",
        customer_name="Rohan",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-02",
        category="negative",
        description="Delayed international wire transfer",
        user_message="My international wire transfer has been stuck for 5 days, this is unacceptable.",
        customer_name="Ananya",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-03",
        category="negative",
        description="Urgent unauthorized fraud charge",
        user_message="There is an unauthorized credit card charge on my statement! Please help immediately.",
        customer_name="David",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-04",
        category="negative",
        description="OTP / login failure",
        user_message="I can't log in to net banking because the OTP SMS never arrives.",
        customer_name="Hannah",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-05",
        category="negative",
        description="Negated satisfaction",
        user_message="I am not happy with the response time on my loan application.",
        customer_name="Lucas",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-06",
        category="negative",
        description="Mobile check deposit hold frustration",
        user_message="My mobile check deposit is still on hold and I need the funds today.",
        customer_name="Maya",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-07",
        category="negative",
        description="Polite complaint using contrast word",
        user_message="I appreciate the agent being polite, however my credit card is still blocked.",
        customer_name="Grace",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-08",
        category="negative",
        description="App crashing bug",
        user_message="The mobile banking app keeps crashing every time I try to pay a bill.",
        customer_name="Omar",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-09",
        category="negative",
        description="Missing cashback reward points",
        user_message="My monthly statement is missing the cashback reward points I earned.",
        customer_name="Zoe",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    EvalCase(
        case_id="NEG-10",
        category="negative",
        description="Card declined unexpectedly",
        user_message="My debit card was declined at the grocery store even though I have enough balance.",
        customer_name="Ethan",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
    # --- Query Cases ---
    EvalCase(
        case_id="QRY-01",
        category="query",
        description="In-progress ticket lookup with hash prefix",
        user_message="What is the latest update on ticket #412809?",
        customer_name="Priya Nair",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="412809",
        expected_status="In Progress",
    ),
    EvalCase(
        case_id="QRY-02",
        category="query",
        description="Unresolved ticket lookup",
        user_message="Please check ticket 784521 for me.",
        customer_name="Daniel Brooks",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="784521",
        expected_status="Unresolved",
    ),
    EvalCase(
        case_id="QRY-03",
        category="query",
        description="Escalated fraud ticket lookup",
        user_message="Any progress on case 539204?",
        customer_name="Elena Garcia",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="539204",
        expected_status="Escalated",
    ),
    EvalCase(
        case_id="QRY-04",
        category="query",
        description="Resolved login ticket with terse phrasing",
        user_message="Track #298114",
        customer_name="Liam",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="298114",
        expected_status="Resolved",
    ),
    EvalCase(
        case_id="QRY-05",
        category="query",
        description="Bare reference ID query",
        user_message="Status for reference ID: 874310",
        customer_name="Maya Chen",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="874310",
        expected_status="In Progress",
    ),
    EvalCase(
        case_id="QRY-06",
        category="query",
        description="Direct ticket number lookup for low-priority unresolved",
        user_message="Where is my ticket 104578?",
        customer_name="Noah Patel",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="104578",
        expected_status="Unresolved",
    ),
    EvalCase(
        case_id="QRY-07",
        category="query",
        description="Resolved cashback ticket lookup",
        user_message="Hi, I'd like to check the status of ticket 923415 please.",
        customer_name="Sofia Alvarez",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="923415",
        expected_status="Resolved",
    ),
    # --- Edge Cases ---
    EvalCase(
        case_id="EDGE-01",
        category="edge_case",
        description="Query for nonexistent ticket number",
        user_message="Can you check the status of ticket 999888?",
        customer_name="Alex",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="999888",
        expected_status=None,  # Expected NOT_FOUND graceful message
    ),
    EvalCase(
        case_id="EDGE-02",
        category="edge_case",
        description="Query missing any ticket number",
        user_message="Can you check the status of my ticket?",
        customer_name="Jordan",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number=None,
        expected_status=None,
    ),
    EvalCase(
        case_id="EDGE-03",
        category="edge_case",
        description="Frustrated tone asking about an existing ticket",
        user_message="Still waiting on ticket 412809, what is its status?",
        customer_name="Priya Nair",
        expected_label=ClassificationLabel.QUERY,
        expected_path=QRY_PATH,
        expected_ticket_number="412809",
        expected_status="In Progress",
    ),
    EvalCase(
        case_id="EDGE-04",
        category="edge_case",
        description="Mixed gratitude + unresolved complaint",
        user_message="Thanks for chatting earlier, but my transfer still failed.",
        customer_name="Sam",
        expected_label=ClassificationLabel.NEGATIVE_FEEDBACK,
        expected_path=NEG_PATH,
        expect_db_insert=True,
    ),
]


def _score_format(case: EvalCase, response: str, ticket_number: Optional[str]) -> float:
    r = response.strip()
    if case.expected_label == ClassificationLabel.POSITIVE_FEEDBACK:
        if case.customer_name:
            if f"Thank you for your kind words, {case.customer_name}!" in r and "delighted to assist you" in r:
                return 1.0
        else:
            if "Thank you for your kind words!" in r and "delighted to assist you" in r:
                return 1.0
        return 0.5 if ("thank you" in r.lower()) else 0.0

    if case.expected_label == ClassificationLabel.NEGATIVE_FEEDBACK:
        if ticket_number and re.fullmatch(r"\d{6}", ticket_number):
            expected_phrase = f"We apologize for the inconvenience. A new ticket #{ticket_number}"
            if expected_phrase in r and "follow up shortly" in r:
                return 1.0
            if f"#{ticket_number}" in r and "apologize" in r.lower():
                return 0.75
        return 0.0

    # Query
    if case.expected_ticket_number and case.expected_status:
        expected_phrase = f"Your ticket #{case.expected_ticket_number} is currently marked as: {case.expected_status}."
        return 1.0 if expected_phrase in r else 0.0
    if case.expected_ticket_number and case.expected_status is None:
        return 1.0 if (case.expected_ticket_number in r and "could not find" in r.lower()) else 0.0
    return 1.0 if ("ticket number" in r.lower() and "6-digit" in r.lower()) else 0.0


def _score_empathy(case: EvalCase, response: str) -> float:
    rl = response.lower()
    if case.expected_label == ClassificationLabel.POSITIVE_FEEDBACK:
        cues = ["thank you", "kind words", "delighted", "glad", "happy", "pleased"]
        hits = sum(1 for c in cues if c in rl)
        return round(min(1.0, hits / 3.0), 2)
    if case.expected_label == ClassificationLabel.NEGATIVE_FEEDBACK:
        cues = ["apologize", "inconvenience", "follow up", "specialist", "priority", "team"]
        hits = sum(1 for c in cues if c in rl)
        return round(min(1.0, hits / 3.0), 2)
    cues = ["ticket #", "currently marked", "could not find", "happy to check", "verify", "double-check", "latest update"]
    hits = sum(1 for c in cues if c in rl)
    return round(min(1.0, max(0.5, hits / 2.0)), 2)


def _score_clarity(case: EvalCase, response: str, ticket_number: Optional[str]) -> float:
    rl = response.lower()
    score = 0.0
    if 20 <= len(response) <= 320:
        score += 0.4
    if case.expected_label == ClassificationLabel.QUERY:
        if case.expected_ticket_number and case.expected_status:
            score += 0.3 if case.expected_ticket_number in response else 0.0
            score += 0.3 if case.expected_status.lower() in rl else 0.0
        elif case.expected_ticket_number:
            score += 0.3 if case.expected_ticket_number in response else 0.0
            score += 0.3 if any(w in rl for w in ["not find", "verify", "double-check"]) else 0.0
        else:
            score += 0.6 if "share your 6-digit ticket number" in rl else 0.0
    elif case.expected_label == ClassificationLabel.NEGATIVE_FEEDBACK:
        score += 0.3 if (ticket_number and f"#{ticket_number}" in response) else 0.0
        score += 0.3 if "follow up" in rl else 0.0
    else:
        score += 0.6 if "assist you" in rl else 0.3
    return round(min(1.0, score), 2)


def _score_personalization(case: EvalCase, response: str) -> float:
    if case.expected_label == ClassificationLabel.POSITIVE_FEEDBACK:
        if case.customer_name:
            return 1.0 if case.customer_name in response else 0.0
        return 1.0
    # Negative Feedback & Query templates intentionally prioritize exact format over echoing name
    return 1.0


def run_evaluation(
    cases: Optional[list[EvalCase]] = None,
    provider_mode: str = "local",
    provider: Optional[BaseLLMProvider] = None,
) -> EvalSummary:
    """Execute the full QA evaluation suite against an isolated temporary database."""
    eval_cases = cases or EVAL_CASES
    active_provider = provider or get_provider(provider_mode)

    all_labels = [l.value for l in ClassificationLabel]
    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in all_labels} for exp in all_labels
    }
    case_results: list[EvalCaseResult] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        eval_db = SupportDatabase(db_path=Path(tmpdir) / "eval.db", seed=True)
        orchestrator = SupportOrchestrator(db=eval_db, provider=active_provider)

        for case in eval_cases:
            before_tickets = {t.ticket_number for t in eval_db.list_tickets(limit=1000)}
            res = orchestrator.handle_message(
                user_message=case.user_message,
                customer_name=case.customer_name,
                session_id=f"eval-{case.case_id}",
                persist_log=True,
            )
            after_tickets = {t.ticket_number for t in eval_db.list_tickets(limit=1000)}
            new_tickets = after_tickets - before_tickets

            actual_label = res.classification.label.value
            expected_label = case.expected_label.value
            confusion[expected_label][actual_label] += 1

            cls_ok = actual_label == expected_label
            route_ok = res.agent_path == case.expected_path

            # Verify DB state integrity strictly
            notes: list[str] = []
            if case.expect_db_insert:
                db_ok = (
                    len(new_tickets) == 1
                    and res.ticket_number in new_tickets
                    and bool(re.fullmatch(r"\d{6}", res.ticket_number or ""))
                    and eval_db.get_ticket(res.ticket_number or "") is not None
                    and eval_db.get_ticket(res.ticket_number or "").status == "Unresolved"
                )
                if not db_ok:
                    notes.append("Expected 1 new 6-digit Unresolved ticket in DB.")
            else:
                db_ok = len(new_tickets) == 0
                if not db_ok:
                    notes.append(f"Unexpected DB insert(s): {sorted(new_tickets)}")
                if case.expected_status and res.ticket_record:
                    if res.ticket_record.status != case.expected_status:
                        db_ok = False
                        notes.append(f"Status mismatch: got {res.ticket_record.status}, expected {case.expected_status}")

            fmt_s = _score_format(case, res.response_text, res.ticket_number)
            emp_s = _score_empathy(case, res.response_text)
            clr_s = _score_clarity(case, res.response_text, res.ticket_number)
            per_s = _score_personalization(case, res.response_text)

            overall = round(
                (
                    (1.0 if cls_ok else 0.0) * 0.25
                    + (1.0 if route_ok else 0.0) * 0.15
                    + fmt_s * 0.20
                    + emp_s * 0.15
                    + clr_s * 0.10
                    + per_s * 0.05
                    + (1.0 if db_ok else 0.0) * 0.10
                )
                * 100.0,
                2,
            )

            case_results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    description=case.description,
                    user_message=case.user_message,
                    customer_name=case.customer_name,
                    expected_label=expected_label,
                    actual_label=actual_label,
                    classification_correct=cls_ok,
                    expected_path=" → ".join(case.expected_path),
                    actual_path=" → ".join(res.agent_path),
                    routing_correct=route_ok,
                    format_score=round(fmt_s * 100.0, 1),
                    empathy_score=round(emp_s * 100.0, 1),
                    clarity_score=round(clr_s * 100.0, 1),
                    personalization_score=round(per_s * 100.0, 1),
                    db_integrity_ok=db_ok,
                    overall_qa_score=overall,
                    confidence=res.classification.confidence,
                    response_text=res.response_text,
                    ticket_number=res.ticket_number,
                    notes="; ".join(notes),
                )
            )

    n = len(case_results) or 1
    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for label in all_labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in all_labels if other != label)
        fn = sum(confusion[label][other] for other in all_labels if other != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1_scores.append(f1)
        per_class[label] = {
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "support": float(sum(confusion[label].values())),
        }

    return EvalSummary(
        run_timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provider=active_provider.name,
        prompt_version=PROMPT_VERSION,
        total_cases=len(case_results),
        classification_accuracy=round(sum(c.classification_correct for c in case_results) / n * 100.0, 2),
        macro_f1=round(sum(f1_scores) / len(f1_scores) * 100.0, 2),
        routing_success_rate=round(sum(c.routing_correct for c in case_results) / n * 100.0, 2),
        avg_format_score=round(sum(c.format_score for c in case_results) / n, 2),
        avg_empathy_score=round(sum(c.empathy_score for c in case_results) / n, 2),
        avg_clarity_score=round(sum(c.clarity_score for c in case_results) / n, 2),
        avg_personalization_score=round(sum(c.personalization_score for c in case_results) / n, 2),
        db_integrity_rate=round(sum(c.db_integrity_ok for c in case_results) / n * 100.0, 2),
        overall_qa_score=round(sum(c.overall_qa_score for c in case_results) / n, 2),
        per_class_metrics=per_class,
        confusion_matrix=confusion,
        case_results=case_results,
    )


def main() -> None:
    summary = run_evaluation(provider_mode="auto")
    print(json.dumps(summary.model_dump(exclude={"case_results"}), indent=2))
    failures = [c for c in summary.case_results if not c.classification_correct or not c.routing_correct or not c.db_integrity_ok]
    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for f in failures:
            print(f"  - {f.case_id}: expected={f.expected_label} got={f.actual_label} | db_ok={f.db_integrity_ok} | {f.notes}")
    else:
        print(f"\nALL {summary.total_cases} EVALUATION CASES PASSED 100%.")


if __name__ == "__main__":
    main()
