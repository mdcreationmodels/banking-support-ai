# Multi-Agent GenAI Banking Customer Support System

An end-to-end capstone implementation of a multi-agent AI customer support assistant for digital banking, complete with SQLite ticket tracking, prompt tracing, LLMOps QA evaluation, human-in-the-loop feedback logging, and an interactive Streamlit dashboard.

## Architecture

```mermaid
flowchart LR
    U["Customer Message"] --> C["Classifier Agent"]
    C -->|"Positive Feedback"| PF["Positive Feedback Handler"]
    C -->|"Negative Feedback"| NF["Negative Feedback Handler"]
    C -->|"Query"| QH["Query Handler"]
    NF -->|"INSERT unique 6-digit Unresolved ticket"| DB[("SQLite: support_tickets")]
    QH -->|"SELECT status by ticket_number"| DB
    PF --> LOG[("interaction_logs & user_feedback_log")]
    NF --> LOG
    QH --> LOG
    QH --> OUT["Personalized Response"]
    PF --> OUT
    NF --> OUT
```

## Project Structure

```text
banking_support_ai/
├── app.py                        # Interactive Streamlit LLMOps & Support Dashboard
├── .streamlit/config.toml        # Clean banking-grade UI theme
├── data/banking_support.db       # Auto-created & seeded SQLite database
├── src/banking_ai/
│   ├── models.py                 # Pydantic schemas (tickets, traces, evals, feedback)
│   ├── prompts.py                # Versioned system/user prompts (v1.0.0)
│   ├── llm.py                    # Offline deterministic engine + optional OpenAI/Gemini REST
│   ├── db.py                     # support_tickets, interaction_logs, user_feedback_log
│   ├── agents.py                 # Classifier, Feedback Handler, Query Handler, Orchestrator
│   └── evaluation.py             # 32-case QA suite (F1, confusion matrix, rubrics, DB checks)
└── tests/
    ├── test_db.py
    ├── test_agents.py
    └── test_evaluation.py
```

## Sample Workflows

| Example | Input | Routed Agent Path | Output Pattern |
|---|---|---|---|
| **1 — Positive** | *"Thanks for sorting out my net banking login issue."* | `Classifier Agent → Positive Feedback Handler` | *"Thank you for your kind words! We’re delighted to assist you..."* |
| **2 — Negative** | *"My debit card replacement still hasn’t arrived."* | `Classifier Agent → Negative Feedback Handler` | *"We apologize for the inconvenience. A new ticket #XXXXXX has been generated, and our team will follow up shortly."* |
| **3 — Query** | *"Could you check the status of ticket 650932?"* | `Classifier Agent → Query Handler` | *"Your ticket #650932 is currently marked as: Resolved."* |

Seeded ticket IDs available out of the box: `650932` (`Resolved`), `412809` (`In Progress`), `784521` (`Unresolved`), `539204` (`Escalated`), `298114` (`Resolved`), `874310` (`In Progress`), `104578` (`Unresolved`), `923415` (`Resolved`).

## Quick Start

```bash
cd /home/antigravity/banking_support_ai

# 1. Run unit & evaluation tests
PYTHONPATH=src python3 -m pytest -v

# 2. Run the CLI LLMOps evaluation report
PYTHONPATH=src python3 -m banking_ai.evaluation

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py --server.port 8501
```

## Optional Live LLM Backends

By default the app runs completely offline with `LocalDeterministicLLM` (zero API keys required). To switch to a live LLM provider, export one of these environment variables before starting Streamlit (with automatic fallback if a remote request fails):

- `OPENAI_API_KEY` (optional `OPENAI_MODEL`, defaults to `gpt-4o-mini`)
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` (optional `GEMINI_MODEL`, defaults to `gemini-2.0-flash`)

## External Links & Deployment

- **Interactive Browser Preview (GitHub Pages)**: `https://mdcreationmodels.github.io/banking-support-ai/` (served from [`docs/index.html`](docs/index.html))
- **Full Python + SQLite App (Streamlit Community Cloud)**:
  1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
  2. Click **New app**, select `mdcreationmodels/banking-support-ai`, branch `main`, main file path `app.py`.
  3. Click **Deploy** — dependencies install automatically from [`requirements.txt`](requirements.txt).

