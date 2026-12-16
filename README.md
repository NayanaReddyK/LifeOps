# LifeOps Agent: An Autonomous Personal Operations Assistant

> CDS405 Agentic AI & Autonomous Intelligence final project

People juggle bills, appointments, deadlines and renewals across many apps. Most tools only **remind**. LifeOps Agent **acts**: it understands what you are responsible for, books, schedules, pays and follows up on its own, negotiates conflicts in time, priority and cost, and keeps learning your preferences.

**Live demo:** `<add Streamlit Cloud link>`  ·  **Video:** `<add video link>`

## Team

| Name | Roll number | Contribution |
|---|---|---|
| Isha | 230200015 | Agent architecture (LangGraph multi-agent flow), Gemini function calling, tool design, negotiation engine, testing |
| Nayana | 230200019 | RAG with ChromaDB, live API integrations (weather, holidays), GitHub repository, Streamlit Cloud deployment, README |
| Pranavi | 230200011 | Streamlit dashboard UI, preference learning & memory, human-in-the-loop approvals, project documentation, demo video |

## What it does

| Capability | How it works |
|---|---|
| Understands intent | **Intent Agent** (Gemini structured output) turns "bill ₹1,350 due Friday, insurance renews 20 Dec, need a dentist" into typed tasks with dates, priority, cost and the action needed |
| Acts on its own | **Executor Agent** (ReAct + Gemini function calling) uses 16 tools: book appointments, pay bills, schedule events, set reminders, draft follow-ups |
| Negotiates conflicts | `find_best_slot` scores every provider and slot on time preference, cost vs budget, calendar clashes, rating, distance, **live weather** and **public holidays**. `schedule_event` detects clashes and the agent moves only *lower-priority* events |
| Learns preferences | **Reflection Agent** saves preferences you state. `learning.py` learns from behaviour too: booking times, approved and rejected payments and bookings |
| Grounded decisions (RAG) | Personal documents (insurance policy, bill terms, lease, health and subscriptions) are chunked and embedded into **ChromaDB**, so the agent checks late fees and grace periods before acting |
| Safety | **Human-in-the-loop**: payments above the auto-pay limit and over-budget bookings wait for approval. Every decision appears in the **reasoning log** |

## Architecture

```
            user message
                 │
        ┌────────▼────────┐
        │  Intent Agent   │  structured output: tasks, dates, priorities, costs, preferences
        └────────┬────────┘
        ┌────────▼────────┐  tool calls   ┌──────────────────────────────────────────────┐
        │ Executor Agent  │──────────────▶│ Tools                                        │
        │ (ReAct, Gemini  │◀──────────────│ • calendar / reminders / tasks   (simulated) │
        │ function calls) │  observations │ • booking / payments / follow-up (simulated) │
        └────────┬────────┘               │ • weather: Open-Meteo            (LIVE API)  │
                 │                         │ • holidays: Nager.Date           (LIVE API)  │
        ┌────────▼────────┐               │ • search_life_docs: RAG on ChromaDB          │
        │Reflection Agent │               │ • find_best_slot: negotiation engine         │
        │ learns prefs    │               │ • save_preference: long-term memory          │
        └────────┬────────┘               └──────────────────────────────────────────────┘
                 ▼
          reply + approvals + log
```

* **Framework:** LangGraph (`StateGraph`, `ToolNode`, conditional edges, `MemorySaver` checkpointer)
* **LLM:** Google Gemini (`gemini-3.5-flash-lite` by default, configurable) via `langchain-google-genai`
* **Embeddings and vector DB:** `gemini-embedding-001` + ChromaDB (offline hashing fallback when no key)
* **Memory:** short-term = LangGraph conversation state; long-term = JSON store (preferences, calendar, history)
* **UI and deployment:** Streamlit, Streamlit Community Cloud

## Project structure

```
app.py                  Streamlit dashboard: live agent steps, stats, calendar cards, approvals (with re-submit), reasoning log, preferences, architecture
agent/graph.py          LangGraph multi-agent workflow + prompts
agent/tools.py          16 tools the agent can call
agent/external.py       Live APIs: Open-Meteo weather + geocoding, Nager.Date holidays
agent/rag.py            ChromaDB vector store over knowledge/*.md
agent/learning.py       Preference learning from behaviour
agent/providers.py      Simulated provider directory and availability
agent/store.py          Long-term memory (JSON)
knowledge/              Sample personal documents used for RAG
tests/test_agent.py     Offline tests (tools, negotiation, RAG, learning, full graph with a fake LLM)
docs/                   Project documentation and demo script
```

## Run locally

Requires Python 3.11 to 3.13.

```bash
git clone <repo-url> && cd lifeops-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# edit .env and set GOOGLE_API_KEY (free at https://aistudio.google.com/apikey)
streamlit run app.py
```

Open http://localhost:8501. You can also paste the key into the sidebar instead of using `.env`.

Run the tests (no API key needed): `pip install pytest && pytest -q`

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini API key. Put it in `.env` locally or in Streamlit Cloud **Secrets**. Never commit it |
| `GEMINI_MODEL` | no | Model id, default `gemini-3.5-flash-lite` |
| `GEMINI_EMBED_MODEL` | no | Embedding model, default `gemini-embedding-001` |
| `LIFEOPS_TZ` | no | Time zone used for "today" and "now", default `Asia/Kolkata` (cloud servers run in UTC) |
| `LIFEOPS_DATA_DIR` | no | Where the JSON memory is stored, default `./data` |

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io, choose **Create app**, then pick the repo, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste the contents of `.streamlit/secrets.toml.example` with your real key into **Secrets**.
4. Deploy, then put the URL at the top of this README.

## Try these prompts

1. `My electricity bill of ₹1,350 is due this Friday, my car insurance renews on 20 December (₹12,400), and I need a dentist check-up sometime in the next 5 days.`
2. `I prefer morning appointments and keep bookings under ₹1,000.`
3. `Book a dentist on the day of my exam, it's important, and pay my rent of ₹18,000.`
4. `My landlord hasn't fixed the leaking tap for 10 days. Follow up with him.`
5. `Run your daily check: what's due soon, what's at risk, and act on it.`

## Limitations

Bookings, payments and messages are **simulated**, so the demo is safe and repeatable. Swapping in real APIs (Google Calendar, UPI, Twilio, email) means replacing the tool bodies in `agent/tools.py`. Memory is one shared JSON file: fine for a demo, but a real product needs per-user storage and authentication.
