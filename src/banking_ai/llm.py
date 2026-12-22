"""Pluggable LLM provider abstraction supporting local deterministic mode and optional OpenAI/Gemini APIs."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Optional

TICKET_KEYWORD_RE = re.compile(
    r"\b(ticket|case|ref|reference|complaint\s*(?:id|number|no\.?)?|request\s*(?:id|number|no\.?|#)|issue\s*(?:id|number|no\.?))\b",
    re.IGNORECASE,
)
STATUS_QUERY_RE = re.compile(
    r"\b(status|update|progress|track|tracking|where\s+is\s+(?:my|the)\s+(?:ticket|case|request|complaint)|check\s+(?:on|the|my)?\s*(?:ticket|case|status|request|update)|follow\s*up\s+on\s+(?:ticket|case)|any\s+word\s+on\s+(?:ticket|case))\b",
    re.IGNORECASE,
)
TICKET_ID_RE = re.compile(r"(?:#|ticket\s*(?:no\.?|number|id|#)?\s*[:#]?\s*|case\s*(?:no\.?|number|id|#)?\s*[:#]?\s*|\b)(\d{4,8})\b", re.IGNORECASE)

TOPIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Fraud & Security", re.compile(r"\b(fraud|unauthorized|stolen|hacked|scam|phishing|compromised|suspicious\s+charge|dispute)\b", re.I)),
    ("Net Banking / Login", re.compile(r"\b(net\s*banking|online\s*banking|mobile\s*app|login|log\s*in|password|otp|locked\s*out|2fa|sign\s*in)\b", re.I)),
    ("Credit Card", re.compile(r"\b(credit\s*card|reward|cashback|credit\s*limit|annual\s*fee|apr|billing\s*cycle|statement)\b", re.I)),
    ("Debit Card", re.compile(r"\b(debit\s*card|card\s+replacement|pin|contactless|expired\s*card|new\s*card)\b", re.I)),
    ("ATM / Fees", re.compile(r"\b(atm|overdraft|fee|charge|double\s*charged|duplicate|refund|penalty)\b", re.I)),
    ("Transfers & Wires", re.compile(r"\b(wire|transfer|ach|neft|imps|upi|swift|remittance|beneficiary|payment\s+stuck|zelle)\b", re.I)),
    ("Loans & EMI", re.compile(r"\b(loan|emi|mortgage|autopay|auto-pay|interest\s+rate|repayment)\b", re.I)),
    ("Deposits & Checks", re.compile(r"\b(deposit|cheque|mobile\s+check|paper\s+check|check\s+deposit|check\s+clearing|check\s+hold|direct\s+deposit|clearing\s+window)\b", re.I)),
    ("Account Services", re.compile(r"\b(account|branch|kyc|address\s+change|savings|checking|close\s+account|nominee)\b", re.I)),
]

POSITIVE_PATTERNS: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\b(thank\s*you|thanks|thx|ty|many\s+thanks|appreciate|grateful)\b", re.I), 2.4),
    (re.compile(r"\b(great|awesome|excellent|amazing|wonderful|fantastic|brilliant|outstanding|superb|smooth|seamless|prompt|helpful|polite|friendly|quick|fast|efficient)\b", re.I), 1.5),
    (re.compile(r"\b(love|loved|impressed|delighted|pleased|satisfied|happy|glad|relief|kudos|shout\s*out|well\s+done|good\s+job)\b", re.I), 1.9),
    (re.compile(r"\b(resolved|sorted\s+out|fixed|handled|solved|credited\s+back|received\s+my)\b", re.I), 1.2),
]

NEGATIVE_PATTERNS: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\b(apologize|unacceptable|terrible|horrible|awful|worst|frustrated|frustrating|angry|furious|disappointed|disappointing|ridiculous|pathetic|useless|rude|poor\s+service|bad\s+experience)\b", re.I), 2.8),
    (re.compile(r"\b(hasn't|has\s+not|haven't|have\s+not|didn't|did\s+not|wasn't|was\s+not|isn't|is\s+not|won't|will\s+not|can't|cannot|couldn't|could\s+not|unable\s+to|still\s+no|still\s+waiting|never\s+received|not\s+arrived|not\s+working|not\s+received|not\s+resolved|not\s+happy|not\s+satisfied|no\s+response|no\s+help)\b", re.I), 2.3),
    (re.compile(r"\b(delay|delayed|late|overdue|missing|lost|stolen|fraud|unauthorized|hacked|scam|error|crash|crashed|bug|broken|glitch|fail|failed|failing|failure|stuck|blocked|declined|frozen|charged\s+twice|double\s+charged|duplicate|wrong|incorrect|overcharged|issue|problem|complaint|escalate)\b", re.I), 1.9),
    (re.compile(r"\b(please\s+fix|need\s+help|fix\s+this|cancel\s+my|refund\s+my|waiting\s+for\s+\d+)\b", re.I), 1.5),
]

CONTRAST_RE = re.compile(r"\b(but|however|yet|although|though|except|unfortunately)\b", re.I)


def detect_topic(text: str) -> str:
    for topic, pattern in TOPIC_PATTERNS:
        if pattern.search(text):
            return topic
    return "General Banking"


def detect_priority(text: str, label: str) -> str:
    if label != "Negative Feedback":
        return "Low" if label == "Positive Feedback" else "Normal"
    if re.search(r"\b(fraud|unauthorized|stolen|hacked|scam|compromised|locked\s+out|emergency|urgent|immediately|asap)\b", text, re.I):
        return "Urgent"
    if re.search(r"\b(double\s+charged|charged\s+twice|duplicate|wire|transfer|blocked|declined|frozen|overdue|missing\s+funds|wrong\s+amount)\b", text, re.I):
        return "High"
    return "Normal"


def extract_ticket_number(text: str) -> Optional[str]:
    """Extract a ticket ID (preferring 6-digit IDs or numbers following ticket keywords)."""
    explicit = re.search(
        r"(?:ticket|case|ref|reference|complaint|request|id|no\.?|number|#)\s*[:#\-]?\s*(\d{4,8})\b",
        text,
        re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1)
    # Fallback: standalone 6-digit number anywhere in message
    six_digit = re.search(r"\b(\d{6})\b", text)
    if six_digit:
        return six_digit.group(1)
    return None


class BaseLLMProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        """Execute a prompt and return raw text (or JSON string when json_mode=True)."""


class LocalDeterministicLLM(BaseLLMProvider):
    """Offline, zero-key deterministic engine simulating structured LLM responses."""

    name = "local-deterministic"

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        fields = self._parse_fields(user_prompt)

        if "Classifier Agent" in system_prompt:
            return json.dumps(self._classify(fields.get("Message", "")))
        if "Positive Feedback Handler Agent" in system_prompt:
            return self._positive_response(fields)
        if "Negative Feedback Handler Agent" in system_prompt:
            return self._negative_response(fields)
        if "Query Handler Agent" in system_prompt:
            return self._query_response(fields)
        return "Thank you for contacting digital banking support."

    @staticmethod
    def _parse_fields(user_prompt: str) -> dict[str, str]:
        result: dict[str, str] = {}
        current_key: Optional[str] = None
        for line in user_prompt.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                clean_key = key.strip()
                if clean_key in {
                    "Customer name",
                    "Message",
                    "Detected topic",
                    "Sentiment score",
                    "Original message",
                    "Ticket number",
                    "Priority",
                    "Extracted ticket number",
                    "Database status",
                    "Issue summary",
                    "Resolution note",
                }:
                    current_key = clean_key
                    result[current_key] = val.strip()
                    continue
            if current_key is not None:
                result[current_key] = (result[current_key] + " " + line.strip()).strip()
        return result

    def _classify(self, message: str) -> dict[str, Any]:
        text = message.strip()
        topic = detect_topic(text)
        ticket_id = extract_ticket_number(text)
        has_ticket_kw = bool(TICKET_KEYWORD_RE.search(text))
        has_status_kw = bool(STATUS_QUERY_RE.search(text))
        is_question = "?" in text

        # Split around contrast words so post-"but/however" clauses weigh more heavily.
        pos_score = 0.0
        neg_score = 0.0
        for pat, weight in POSITIVE_PATTERNS:
            if pat.search(text):
                pos_score += weight
        for pat, weight in NEGATIVE_PATTERNS:
            if pat.search(text):
                neg_score += weight

        contrast_match = CONTRAST_RE.search(text)
        if contrast_match:
            after = text[contrast_match.end():]
            after_neg = sum(w for p, w in NEGATIVE_PATTERNS if p.search(after))
            after_pos = sum(w for p, w in POSITIVE_PATTERNS if p.search(after))
            if after_neg > 0 and after_neg >= after_pos:
                pos_score *= 0.4
                neg_score += after_neg * 1.6
            elif after_pos > 0:
                neg_score *= 0.5
                pos_score += after_pos * 0.8

        # Guard: gratitude words paired with "thanks for resolving my <issue>" shouldn't be flagged
        # negative solely because the sentence mentions "issue" or "problem".
        if re.search(r"\b(thanks?|thank\s*you)\s+for\s+(resolving|sorting|fixing|handling|helping|your\s+help|the\s+quick)\b", text, re.I) and not contrast_match:
            neg_score = max(0.0, neg_score - 2.5)
            pos_score += 2.2

        # Guard: "resolved my issue" / "issue is resolved" without negation is positive.
        if re.search(r"\b(resolved|sorted\s+out|fixed|credited\s+back)\b", text, re.I) and not re.search(r"\b(not|never|hasn't|isn't|wasn't|still)\s+(been\s+)?(resolved|sorted|fixed)\b", text, re.I) and not contrast_match:
            neg_score = max(0.0, neg_score - 1.9)

        # Guard: polite gratitude praising a specific ticket should stay Positive Feedback.
        explicit_gratitude_for_ticket = bool(
            re.search(r"\b(thanks?|thank\s*you|appreciate|grateful|great\s+job)\b", text, re.I)
            and re.search(r"\b(closing|resolving|fixing|handling|updating|help(?:ing)?\s+with)\b", text, re.I)
            and not is_question
            and not has_status_kw
        )

        # Determine intent.
        if not explicit_gratitude_for_ticket and (
            (ticket_id and (has_ticket_kw or has_status_kw or is_question))
            or (has_ticket_kw and has_status_kw)
            or (has_ticket_kw and is_question)
            or re.search(r"\b(status\s+of\s+(?:my\s+)?(?:ticket|case|request|complaint)|check\s+(?:my\s+)?(?:ticket|case|status)|track\s+(?:my\s+)?(?:ticket|case|complaint))\b", text, re.I)
            or (ticket_id and neg_score < 2.0 and pos_score < 2.0)
        ):
            label = "Query"
            confidence = 0.96 if (ticket_id and (has_ticket_kw or has_status_kw)) else 0.87
            sentiment = round(max(-0.4, min(0.4, (pos_score - neg_score) * 0.08)), 2)
            rationale = (
                f"Customer is requesting a status update for ticket #{ticket_id}."
                if ticket_id
                else "Customer is asking to check the status of an existing support ticket."
            )
        elif neg_score > pos_score and neg_score > 0:
            label = "Negative Feedback"
            margin = neg_score - pos_score
            confidence = round(min(0.98, 0.72 + margin * 0.06), 2)
            sentiment = round(max(-0.98, -min(0.95, 0.35 + neg_score * 0.12)), 2)
            rationale = f"Detected negative sentiment/issue indicators regarding {topic.lower()}."
        elif pos_score >= neg_score and pos_score > 0:
            label = "Positive Feedback"
            margin = pos_score - neg_score
            confidence = round(min(0.98, 0.74 + margin * 0.06), 2)
            sentiment = round(min(0.98, 0.40 + pos_score * 0.12), 2)
            rationale = f"Detected gratitude or satisfaction regarding {topic.lower()}."
        elif ticket_id:
            label = "Query"
            confidence = 0.81
            sentiment = 0.0
            rationale = f"Message references ticket #{ticket_id}; routing to Query Handler."
        else:
            # Ambiguous message with no ticket ID or sentiment clues -> route conservatively
            # so a customer seeking help is never dropped without a ticket.
            label = "Negative Feedback"
            confidence = 0.56
            sentiment = -0.15
            rationale = "No strong positive or ticket-status cue found; routing conservatively for follow-up."

        priority = detect_priority(text, label)
        return {
            "label": label,
            "confidence": confidence,
            "sentiment_score": sentiment,
            "topic": topic,
            "priority": priority,
            "rationale": rationale,
        }

    @staticmethod
    def _positive_response(fields: dict[str, str]) -> str:
        name = fields.get("Customer name", "").strip()
        topic = fields.get("Detected topic", "General Banking").strip()
        if name and name.lower() not in {"none", "n/a", "unknown", "not provided", ""}:
            lead = f"Thank you for your kind words, {name}! We’re delighted to assist you."
        else:
            lead = "Thank you for your kind words! We’re delighted to assist you."
        if topic and topic != "General Banking":
            return f"{lead} We're glad everything went smoothly with your {topic.lower()} experience."
        return lead

    @staticmethod
    def _negative_response(fields: dict[str, str]) -> str:
        ticket_number = fields.get("Ticket number", "").strip()
        priority = fields.get("Priority", "Normal").strip()
        topic = fields.get("Detected topic", "General Banking").strip()
        base = (
            f"We apologize for the inconvenience. A new ticket #{ticket_number} "
            "has been generated, and our team will follow up shortly."
        )
        if priority == "Urgent" and topic == "Fraud & Security":
            return f"{base} Because this involves account security, our fraud team has flagged it as Urgent priority."
        if topic and topic != "General Banking":
            return f"{base} We have tagged this under {topic} so the right specialist can assist you."
        return base

    @staticmethod
    def _query_response(fields: dict[str, str]) -> str:
        ticket_number = fields.get("Extracted ticket number", "").strip()
        status = fields.get("Database status", "").strip()
        resolution_note = fields.get("Resolution note", "").strip()

        if not ticket_number or ticket_number.lower() in {"none", "n/a"}:
            return (
                "I'd be happy to check your ticket status! Please share your 6-digit "
                "ticket number (for example, #650932) so I can look it up right away."
            )
        if status == "NOT_FOUND":
            return (
                f"We could not find ticket #{ticket_number} in our system. "
                "Please double-check the 6-digit ticket number or describe your issue so we can open a new ticket."
            )
        msg = f"Your ticket #{ticket_number} is currently marked as: {status}."
        if resolution_note and resolution_note.lower() not in {"none", "n/a"}:
            msg += f" Latest update: {resolution_note}"
        return msg


class OpenAILLM(BaseLLMProvider):
    """Optional OpenAI Chat Completions provider using stdlib urllib (no extra dependency)."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"openai:{model}"

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0 if json_mode else 0.2,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()


class GeminiLLM(BaseLLMProvider):
    """Optional Gemini REST API provider using stdlib urllib (no extra dependency)."""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        gen_config: dict[str, Any] = {"temperature": 0.0 if json_mode else 0.2}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()


def get_provider(mode: str = "auto") -> BaseLLMProvider:
    """Resolve the active LLM provider from environment variables with safe local fallback."""
    normalized = (mode or "auto").strip().lower()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()

    if normalized == "openai" and openai_key:
        return OpenAILLM(openai_key, model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    if normalized == "gemini" and gemini_key:
        return GeminiLLM(gemini_key, model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"))
    if normalized == "auto":
        if openai_key:
            return OpenAILLM(openai_key, model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
        if gemini_key:
            return GeminiLLM(gemini_key, model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"))
    return LocalDeterministicLLM()


def safe_generate(
    provider: BaseLLMProvider,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = False,
) -> tuple[str, str]:
    """Call the configured provider, falling back to LocalDeterministicLLM if a remote API fails."""
    try:
        return provider.generate(system_prompt, user_prompt, json_mode=json_mode), provider.name
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError, ValueError):
        fallback = LocalDeterministicLLM()
        return fallback.generate(system_prompt, user_prompt, json_mode=json_mode), f"{fallback.name} (fallback)"
