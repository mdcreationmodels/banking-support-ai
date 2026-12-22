"""Interactive Streamlit dashboard for the Multi-Agent GenAI Banking Support System."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable regardless of working directory.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from banking_ai.agents import SupportOrchestrator
from banking_ai.db import SupportDatabase
from banking_ai.evaluation import EVAL_CASES, run_evaluation
from banking_ai.llm import get_provider
from banking_ai.models import (
    ClassificationLabel,
    TicketStatus,
    UserFeedbackEntry,
)
from banking_ai.prompts import PROMPT_VERSION

st.set_page_config(
    page_title="Banking AI Support Console",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive styling for banking support console.
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(120deg, #0F2942 0%, #1B4965 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.7rem; font-weight: 700; color: #FFFFFF; }
    .hero-banner p { margin: 0.3rem 0 0 0; font-size: 0.95rem; color: #CBD5E1; }
    .flow-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F2942;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.95rem;
    }
    .response-card {
        background: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-left: 5px solid #0284C7;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0 1rem 0;
        font-size: 1.02rem;
        color: #0F172A;
    }
    .response-positive {
        background: #F0FDF4;
        border-color: #BBF7D0;
        border-left-color: #16A34A;
    }
    .response-negative {
        background: #FEF2F2;
        border-color: #FECACA;
        border-left-color: #DC2626;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
        background: #E2E8F0;
        color: #0F172A;
    }
    .badge-pos { background: #DCFCE7; color: #166534; }
    .badge-neg { background: #FEE2E2; color: #991B1B; }
    .badge-qry { background: #DBEAFE; color: #1E40AF; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_db() -> SupportDatabase:
    return SupportDatabase()


db = get_db()

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "eval_summary" not in st.session_state:
    st.session_state.eval_summary = None
if "draft_message" not in st.session_state:
    st.session_state.draft_message = ""
if "draft_name" not in st.session_state:
    st.session_state.draft_name = ""


def _label_badge(label: str) -> str:
    if label == ClassificationLabel.POSITIVE_FEEDBACK.value:
        return f'<span class="badge badge-pos">{label}</span>'
    if label == ClassificationLabel.NEGATIVE_FEEDBACK.value:
        return f'<span class="badge badge-neg">{label}</span>'
    return f'<span class="badge badge-qry">{label}</span>'


def _response_class(label: str) -> str:
    if label == ClassificationLabel.POSITIVE_FEEDBACK.value:
        return "response-card response-positive"
    if label == ClassificationLabel.NEGATIVE_FEEDBACK.value:
        return "response-card response-negative"
    return "response-card"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Configuration")
    provider_mode = st.selectbox(
        "LLM Backend Mode",
        options=["auto", "local", "openai", "gemini"],
        index=0,
        help="Uses OpenAI/Gemini when API keys are set in env vars; otherwise runs offline local deterministic engine.",
    )
    active_provider = get_provider(provider_mode)
    st.caption(f"Active engine: `{active_provider.name}`")
    st.caption(f"Prompt version: `{PROMPT_VERSION}`")

    openai_ok = bool(os.environ.get("OPENAI_API_KEY"))
    gemini_ok = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    st.markdown(
        f"- `OPENAI_API_KEY`: {'Configured' if openai_ok else 'Not set (fallback active)'}\n"
        f"- `GEMINI_API_KEY`: {'Configured' if gemini_ok else 'Not set (fallback active)'}"
    )

    st.divider()
    st.markdown("### Live System Health")
    metrics = db.get_operational_metrics()
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Tickets", metrics["total_tickets"])
    col_s2.metric("Interactions", metrics["total_interactions"])
    col_s3, col_s4 = st.columns(2)
    col_s3.metric("Success Rate", f"{metrics['success_rate']:.1f}%")
    col_s4.metric("Avg Latency", f"{metrics['avg_latency_ms']:.1f} ms")

    st.divider()
    st.markdown("### Sample Ticket IDs")
    st.caption(
        "`650932` — Resolved (ATM Fee)\n\n"
        "`412809` — In Progress (Wire Transfer)\n\n"
        "`784521` — Unresolved (Debit Card)\n\n"
        "`539204` — Escalated (Fraud Alert)"
    )

orchestrator = SupportOrchestrator(db=db, provider=active_provider)

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏦 Multi-Agent Banking Customer Support Console</h1>
        <p>Classifier → Feedback & Query Handlers → SQLite Ticket Database → LLMOps Evaluation & Audit Traces</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_console, tab_scenarios, tab_eval, tab_logs = st.tabs(
    [
        "💬 Live Agent Console",
        "🧪 Scenarios & Support DB",
        "📊 LLMOps Evaluation",
        "🔍 Logs & Debugging",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Live Agent Console
# ---------------------------------------------------------------------------
with tab_console:
    st.subheader("Quick Test Presets")
    presets = [
        ("Ex 1: Positive", "Thanks for sorting out my net banking login issue.", ""),
        ("Ex 2: Negative", "My debit card replacement still hasn’t arrived.", "Daniel Brooks"),
        ("Ex 3: Query #650932", "Could you check the status of ticket 650932?", "Aarav Mehta"),
        ("Urgent Fraud", "There is an unauthorized credit card charge on my statement! Please help immediately.", "Elena Garcia"),
        ("Polite Complaint", "I appreciate the agent being polite, however my credit card is still blocked.", "Grace"),
        ("Missing Ticket ID", "Can you check the status of my ticket?", "Jordan"),
        ("Unknown #999888", "Can you check the status of ticket 999888?", "Alex"),
    ]
    row1 = st.columns(4)
    for col, (label, msg, cname) in zip(row1, presets[:4]):
        if col.button(label, key=f"preset_{label}", width="stretch"):
            st.session_state.draft_message = msg
            st.session_state.draft_name = cname
    row2 = st.columns(3)
    for col, (label, msg, cname) in zip(row2, presets[4:]):
        if col.button(label, key=f"preset_{label}", width="stretch"):
            st.session_state.draft_message = msg
            st.session_state.draft_name = cname

    st.divider()
    with st.form("support_input_form", clear_on_submit=False):
        c1, c2 = st.columns([3, 1])
        with c1:
            user_message = st.text_area(
                "Customer Message",
                value=st.session_state.draft_message,
                height=100,
                placeholder="Enter feedback, a banking issue, or a ticket status inquiry (e.g., Could you check the status of ticket 650932?)...",
            )
        with c2:
            customer_name = st.text_input(
                "Customer Name (optional)",
                value=st.session_state.draft_name,
                placeholder="e.g., Priya Nair",
            )
            session_id = st.text_input(
                "Session ID (optional)",
                value="",
                placeholder="Auto-generated",
            )
        submitted = st.form_submit_button("Route Through Multi-Agent System", type="primary", width="stretch")

    if submitted:
        st.session_state.draft_message = user_message
        st.session_state.draft_name = customer_name
        if not user_message.strip():
            st.warning("Please enter a customer message to route.")
        else:
            res = orchestrator.handle_message(
                user_message=user_message,
                customer_name=customer_name or None,
                session_id=session_id.strip() or None,
                persist_log=True,
            )
            st.session_state.last_result = res

    res = st.session_state.last_result
    if res is not None:
        st.markdown("### Execution Result")
        path_html = " → ".join(f"<strong>{step}</strong>" for step in res.agent_path)
        st.markdown(
            f'<div class="flow-card">🧭 <strong>Agent Path:</strong> User Input → {path_html} '
            f'&nbsp;|&nbsp; {_label_badge(res.classification.label.value)} '
            f'<span class="badge">DB: {res.db_action.action_type}</span> '
            f'<span class="badge">{res.latency_ms:.2f} ms</span></div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Classification", res.classification.label.value)
        m2.metric("Confidence", f"{res.classification.confidence * 100:.0f}%")
        m3.metric("Sentiment", f"{res.classification.sentiment_score:+.2f}")
        m4.metric("Topic", res.classification.topic)
        m5.metric("Priority", res.classification.priority)

        st.markdown("#### Personalized Response")
        st.markdown(
            f'<div class="{_response_class(res.classification.label.value)}">{res.response_text}</div>',
            unsafe_allow_html=True,
        )

        col_db, col_trace = st.columns(2)
        with col_db:
            st.markdown("#### Database Interaction")
            st.info(f"**Action:** `{res.db_action.action_type}` on table `{res.db_action.table}`")
            st.code(res.db_action.sql_summary, language="sql")
            if res.ticket_record:
                st.json(res.ticket_record.model_dump())

        with col_trace:
            st.markdown("#### Prompt Traces & Classification Rationale")
            st.caption(f"**Classifier Rationale:** {res.classification.rationale}")
            for idx, trace in enumerate(res.prompt_traces, start=1):
                with st.expander(f"Step {idx}: {trace.agent_name} ({trace.latency_ms:.2f} ms • {trace.provider})"):
                    st.markdown("**System Prompt**")
                    st.code(trace.system_prompt, language="text")
                    st.markdown("**User Prompt**")
                    st.code(trace.user_prompt, language="text")
                    st.markdown("**Raw Output**")
                    st.code(trace.raw_output, language="json" if idx == 1 else "text")

        # Human-in-the-loop feedback loop
        if res.log_id is not None:
            st.markdown("#### Agent Improvement Feedback Loop")
            with st.form(f"fb_form_{res.log_id}"):
                fb_c1, fb_c2, fb_c3 = st.columns([1, 1, 2])
                with fb_c1:
                    rating = st.radio(
                        "Response Quality",
                        options=["positive", "negative"],
                        format_func=lambda x: "👍 Accurate & Helpful" if x == "positive" else "👎 Needs Improvement",
                        horizontal=True,
                    )
                with fb_c2:
                    corrected = st.selectbox(
                        "Correct Classification (if misrouted)",
                        options=["(No correction)"] + [l.value for l in ClassificationLabel],
                    )
                with fb_c3:
                    comment = st.text_input("Optional reviewer note", placeholder="e.g., Empathy could be warmer...")
                fb_submit = st.form_submit_button("Submit Feedback")
                if fb_submit:
                    db.record_feedback(
                        UserFeedbackEntry(
                            log_id=res.log_id,
                            rating=rating,
                            corrected_label=None if corrected == "(No correction)" else corrected,
                            comment=comment.strip() or None,
                        )
                    )
                    st.success("Feedback recorded in `user_feedback_log` for the improvement loop.")

# ---------------------------------------------------------------------------
# TAB 2: Scenarios & Support DB
# ---------------------------------------------------------------------------
with tab_scenarios:
    st.subheader("Role-Based Agent Scenario Runner")
    st.caption("Run targeted scenarios for each agent role directly against the live support database or preview them safely.")
    role_filter = st.selectbox(
        "Filter by Agent Role",
        options=["All Roles", "Classifier Agent", "Positive Feedback Handler", "Negative Feedback Handler", "Query Handler"],
    )

    filtered_cases = EVAL_CASES
    if role_filter == "Positive Feedback Handler":
        filtered_cases = [c for c in EVAL_CASES if c.expected_label == ClassificationLabel.POSITIVE_FEEDBACK]
    elif role_filter == "Negative Feedback Handler":
        filtered_cases = [c for c in EVAL_CASES if c.expected_label == ClassificationLabel.NEGATIVE_FEEDBACK]
    elif role_filter == "Query Handler":
        filtered_cases = [c for c in EVAL_CASES if c.expected_label == ClassificationLabel.QUERY]

    if st.button(f"Run {len(filtered_cases)} Scenarios (isolated sandbox)", type="primary"):
        summary = run_evaluation(cases=filtered_cases, provider=active_provider)
        rows = [
            {
                "ID": c.case_id,
                "Expected": c.expected_label,
                "Predicted": c.actual_label,
                "Routed Path": c.actual_path,
                "Pass": "✅" if (c.classification_correct and c.routing_correct and c.db_integrity_ok) else "❌",
                "QA Score": c.overall_qa_score,
                "Response": c.response_text,
            }
            for c in summary.case_results
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.success(
            f"Completed {summary.total_cases} scenarios — Accuracy: **{summary.classification_accuracy:.1f}%**, "
            f"Routing: **{summary.routing_success_rate:.1f}%**, Avg QA Score: **{summary.overall_qa_score:.1f}%**"
        )

    st.divider()
    st.subheader("`support_tickets` Database Explorer")
    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        status_filter = st.selectbox("Filter by Status", ["All"] + [s.value for s in TicketStatus])
    with f_col2:
        search_q = st.text_input("Search Ticket ID, Customer, or Issue", placeholder="e.g., 650932 or debit card")

    tickets = db.list_tickets(status_filter=status_filter, limit=500)
    if search_q.strip():
        sq = search_q.strip().lower()
        tickets = [
            t for t in tickets
            if sq in t.ticket_number.lower()
            or sq in (t.customer_name or "").lower()
            or sq in t.issue_summary.lower()
            or sq in t.category.lower()
        ]

    if tickets:
        t_df = pd.DataFrame([t.model_dump() for t in tickets])
        st.dataframe(t_df, width="stretch", hide_index=True)
    else:
        st.info("No tickets match the current filter.")

    u_col, c_col = st.columns(2)
    with u_col:
        with st.expander("✏️ Update Existing Ticket Status"):
            all_ids = [t.ticket_number for t in db.list_tickets(limit=500)]
            if all_ids:
                with st.form("update_ticket_form"):
                    sel_id = st.selectbox("Ticket Number", all_ids)
                    new_status = st.selectbox("New Status", [s.value for s in TicketStatus])
                    res_note = st.text_input("Resolution / Status Note", placeholder="Optional update visible to Query Handler")
                    if st.form_submit_button("Update Ticket"):
                        updated = db.update_ticket_status(sel_id, new_status, res_note or None)
                        if updated:
                            st.success(f"Updated ticket #{sel_id} to `{updated.status}`.")
                            st.rerun()
    with c_col:
        with st.expander("➕ Manually Insert Ticket"):
            with st.form("create_ticket_form"):
                cname = st.text_input("Customer Name", placeholder="Optional")
                summary = st.text_input("Issue Summary", placeholder="Describe the issue...")
                cat = st.text_input("Category", value="General Banking")
                prio = st.selectbox("Priority", ["Low", "Normal", "High", "Urgent"], index=1)
                if st.form_submit_button("Create Ticket"):
                    if not summary.strip():
                        st.warning("Issue summary is required.")
                    else:
                        created = db.create_ticket(
                            issue_summary=summary,
                            customer_name=cname or None,
                            category=cat,
                            priority=prio,
                        )
                        st.success(f"Created ticket #{created.ticket_number} (`Unresolved`).")
                        st.rerun()

# ---------------------------------------------------------------------------
# TAB 3: LLMOps Evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Automated QA Evaluation Suite")
    st.caption(
        f"Evaluates **{len(EVAL_CASES)}** labeled banking support cases in an isolated temporary SQLite database "
        "covering classification accuracy, routing success, DB integrity, exact format compliance, empathy, clarity, and personalization."
    )
    if st.button("🚀 Run Full LLMOps Evaluation", type="primary"):
        with st.spinner("Running evaluation suite..."):
            st.session_state.eval_summary = run_evaluation(provider=active_provider)

    ev = st.session_state.eval_summary
    if ev is None:
        st.info("Click **Run Full LLMOps Evaluation** to compute metrics, confusion matrix, and rubric scores.")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Classification Accuracy", f"{ev.classification_accuracy:.1f}%")
        k2.metric("Macro F1", f"{ev.macro_f1:.1f}%")
        k3.metric("Routing Success Rate", f"{ev.routing_success_rate:.1f}%")
        k4.metric("DB Integrity Rate", f"{ev.db_integrity_rate:.1f}%")
        k5.metric("Overall QA Score", f"{ev.overall_qa_score:.1f}%")

        st.caption(f"Run at `{ev.run_timestamp}` • Provider: `{ev.provider}` • Prompt version: `{ev.prompt_version}`")

        ch1, ch2 = st.columns(2)
        with ch1:
            labels = [l.value for l in ClassificationLabel]
            z_vals = [[ev.confusion_matrix[exp][pred] for pred in labels] for exp in labels]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z_vals,
                    x=labels,
                    y=labels,
                    text=z_vals,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=True,
                )
            )
            fig_cm.update_layout(
                title="Confusion Matrix (Expected vs Predicted)",
                xaxis_title="Predicted Label",
                yaxis_title="Expected Label",
                yaxis_autorange="reversed",
                height=380,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_cm, width="stretch")

        with ch2:
            rubric_df = pd.DataFrame(
                {
                    "Metric": [
                        "Format Compliance",
                        "Empathy / Warmth",
                        "Clarity",
                        "Personalization",
                        "DB Integrity",
                    ],
                    "Score (%)": [
                        ev.avg_format_score,
                        ev.avg_empathy_score,
                        ev.avg_clarity_score,
                        ev.avg_personalization_score,
                        ev.db_integrity_rate,
                    ],
                }
            )
            fig_rub = px.bar(
                rubric_df,
                x="Metric",
                y="Score (%)",
                text="Score (%)",
                color="Score (%)",
                color_continuous_scale="Tealgrn",
                range_y=[0, 108],
                title="QA Response Quality Rubrics",
            )
            fig_rub.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_rub.update_layout(height=380, showlegend=False, coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_rub, width="stretch")

        st.markdown("#### Per-Class Classification Metrics")
        pc_rows = [
            {"Class": cls_name, **vals} for cls_name, vals in ev.per_class_metrics.items()
        ]
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

        st.markdown("#### Detailed Case-by-Case Breakdown")
        only_failed = st.checkbox("Show only failed / imperfect cases", value=False)
        case_df = pd.DataFrame([c.model_dump() for c in ev.case_results])
        if only_failed:
            case_df = case_df[
                (~case_df["classification_correct"])
                | (~case_df["routing_correct"])
                | (~case_df["db_integrity_ok"])
                | (case_df["overall_qa_score"] < 100.0)
            ]
        st.dataframe(case_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Evaluation Report (CSV)",
            data=case_df.to_csv(index=False).encode("utf-8"),
            file_name="banking_ai_eval_report.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# TAB 4: Logs & Debugging
# ---------------------------------------------------------------------------
with tab_logs:
    st.subheader("LLMOps Logs, Traces & Operational Metrics")
    ops = db.get_operational_metrics()
    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("Total Interactions", ops["total_interactions"])
    o2.metric("Agent Success Rate", f"{ops['success_rate']:.1f}%")
    o3.metric("Failed Runs", ops["failed_interactions"])
    o4.metric("Avg Latency", f"{ops['avg_latency_ms']:.2f} ms")
    o5.metric("Feedback Satisfaction", f"{ops['feedback_satisfaction_rate']:.1f}%" if ops["feedback_total"] else "N/A")

    logs = db.list_interactions(limit=300)
    if not logs:
        st.info("No interactions logged yet. Run a message in the **Live Agent Console** to populate traces.")
    else:
        g1, g2, g3 = st.columns(3)
        with g1:
            cls_df = pd.DataFrame(
                [{"Classification": k, "Count": v} for k, v in ops["by_classification"].items()]
            )
            fig_cls = px.pie(cls_df, names="Classification", values="Count", title="Interactions by Class", hole=0.45)
            fig_cls.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_cls, width="stretch")

        with g2:
            st_df = pd.DataFrame(
                [{"Status": k, "Count": v} for k, v in ops["ticket_by_status"].items()]
            )
            fig_st = px.bar(st_df, x="Status", y="Count", color="Status", title="Tickets by Status")
            fig_st.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_st, width="stretch")

        with g3:
            lat_df = pd.DataFrame(
                [{"ID": l["id"], "Latency (ms)": l["latency_ms"], "Class": l["classification"]} for l in reversed(logs)]
            )
            fig_lat = px.line(lat_df, x="ID", y="Latency (ms)", markers=True, title="End-to-End Latency Trend")
            fig_lat.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_lat, width="stretch")

        st.markdown("#### Historical Interaction Log")
        log_display = pd.DataFrame(
            [
                {
                    "Log ID": l["id"],
                    "Timestamp": l["timestamp"],
                    "Session": l["session_id"],
                    "Customer": l["customer_name"] or "",
                    "Message": l["user_message"],
                    "Classification": l["classification"],
                    "Confidence": l["confidence"],
                    "Agent Path": l["agent_path"],
                    "Ticket #": l["ticket_number"] or "",
                    "DB Action": l["db_action_type"],
                    "Latency (ms)": l["latency_ms"],
                    "Provider": l["provider"],
                    "Success": "✅" if l["success"] else "❌",
                }
                for l in logs
            ]
        )
        st.dataframe(log_display, width="stretch", hide_index=True)

        st.markdown("#### Deep Prompt Trace Inspector")
        log_map = {f"#{l['id']} — {l['classification']} — {l['user_message'][:60]}": l for l in logs}
        selected_key = st.selectbox("Select an interaction to inspect full trace", list(log_map.keys()))
        selected_log = log_map[selected_key]

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Response Returned**")
            st.write(selected_log["response_text"])
            st.markdown("**DB Action Payload**")
            st.json(selected_log["db_action"])
        with d2:
            if selected_log["error_message"]:
                st.error(f"Error: {selected_log['error_message']}")
            for idx, tr in enumerate(selected_log["prompt_traces"], start=1):
                with st.expander(f"Trace {idx}: {tr['agent_name']} ({tr['latency_ms']:.2f} ms)"):
                    st.code(tr["system_prompt"], language="text")
                    st.code(tr["user_prompt"], language="text")
                    st.code(tr["raw_output"], language="json" if idx == 1 else "text")

    st.divider()
    st.markdown("#### Human-in-the-Loop Feedback Log")
    feedback_rows = db.list_feedback(limit=200)
    if feedback_rows:
        fb_df = pd.DataFrame(feedback_rows)
        st.dataframe(fb_df, width="stretch", hide_index=True)
        corrections = fb_df[fb_df["corrected_label"].notna()]
        st.caption(f"Total feedback entries: **{len(fb_df)}** | Label corrections flagged for tuning: **{len(corrections)}**")
        st.download_button(
            "Export Feedback Loop Data (CSV)",
            data=fb_df.to_csv(index=False).encode("utf-8"),
            file_name="banking_ai_user_feedback.csv",
            mime="text/csv",
        )
    else:
        st.caption("No user feedback submitted yet. Use the feedback form under any result in the Live Agent Console.")
