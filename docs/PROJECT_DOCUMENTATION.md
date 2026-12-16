# LifeOps Agent: Project Documentation

**Course:** CDS405 Agentic AI & Autonomous Intelligence
**Project title:** LifeOps Agent: An Autonomous Personal Operations Assistant
**Team:** Isha (230200015), Nayana (230200019), Pranavi (230200011)

---

## 1. Problem statement

People manage scattered life tasks: electricity and rent bills, doctor and dentist appointments, insurance and document renewals, and follow-ups with landlords or service providers. These live in different apps, emails and paper documents. Calendar and reminder apps only **remind**. The user still has to work out what to do, compare options, avoid clashes, pay and follow up. This creates cognitive load and missed deadlines, which lead to late fees, lapsed insurance and lost No Claim Bonus.

**Goal:** build an agentic system that

1. understands the user's intent and responsibilities,
2. takes autonomous actions (book, schedule, remind, pay, follow up),
3. negotiates conflicts in time, priority and cost,
4. keeps learning the user's preferences.

The project is a step toward a "digital executive assistant" that runs personal operations with the human approving only the risky decisions.

## 2. Objectives

* Turn free-form text into structured, prioritised tasks.
* Act through tools, not just talk: calendar, booking, payments, reminders, follow-up messages.
* Use **real external APIs** for context: live weather and public holidays.
* Ground decisions in the user's own documents with **RAG**.
* Resolve conflicts with an explainable scoring method.
* Learn preferences from what the user **says** and what the user **does**.
* Keep a human in the loop for money and over-budget decisions, and log every decision.

## 3. Agent architecture

LifeOps is a **multi-agent workflow built as a LangGraph `StateGraph`**. Its shared state holds the messages, the parsed intent and the reflection result.

| Component | Role | Syllabus concept |
|---|---|---|
| **Intent Agent** | Gemini with structured output (Pydantic `Intent` schema) extracts tasks, due dates, priorities, costs, actions and stated preferences | Prompt engineering, output parsers, task decomposition |
| **Executor Agent** | ReAct loop: Gemini decides which tool to call, observes the result and repeats until done | ReAct, function calling, tool integration, planning |
| **ToolNode** | Runs the 16 tools and returns observations | Tool integration, API integration (REST/JSON) |
| **Negotiation engine** | `find_best_slot`, `schedule_event` (conflict detection) and `reschedule_event` | Reasoning, planning, decision-making |
| **Reflection Agent** | Checks whether the goal was met and stores newly revealed preferences | Reflection, long-term memory |
| **Learning module** | Learns from behaviour: booking times, approvals and rejections | Continuous learning, memory systems |
| **RAG** | Personal documents are chunked by section, embedded with Gemini embeddings and stored in ChromaDB | Embeddings, vector DB, semantic search, RAG |
| **Memory** | Short-term: LangGraph checkpointer (`MemorySaver`) with a sliding window of recent turns. Long-term: JSON store with preferences, calendar, bookings, payments and feedback | Short-term and long-term memory, context management |
| **Human-in-the-loop** | Payments above the auto-pay limit and over-budget bookings become approval requests | AI safety, governance |
| **Reasoning log** | Every intent, tool call, RAG hit, conflict, negotiation, approval and learning event is logged and shown in the UI | Explainability |

### Graph

```
START → intent_agent → executor_agent ──(tool calls)──▶ tools ──▶ executor_agent
                              │
                              └──(no tool calls)──▶ reflection_agent → END
```

## 4. Workflow (one user turn)

1. The user types: *"Electricity bill ₹1,350 due Friday, car insurance renews 20 Dec (₹12,400), need a dentist in the next 5 days."*
2. **Intent Agent** produces 3 tasks: a bill (high priority, pay), a renewal (critical, renew) and an appointment (medium, book), with resolved dates.
3. **Executor Agent**
   * calls `get_overview` to see existing commitments (an exam, a meeting, a gym session, a movie),
   * calls `add_task` for each responsibility,
   * calls `search_life_docs("electricity late fee")` and learns there is a 1.5% late fee and a disconnection notice after 15 days. It also learns that insurance has **no grace period** and the No Claim Bonus is lost after 90 days,
   * calls `pay_bill` for ₹1,350. This is under the auto-pay limit, so it is paid automatically,
   * calls `pay_bill` for ₹12,400. This is above the limit, so it becomes an **approval request**,
   * calls `find_best_slot("dentist", …)`, which uses live weather, holidays, the user's budget and time preference, and the calendar, then calls `book_appointment` with the best option,
   * calls `set_reminder` for anything still pending.
4. **Reflection Agent** checks the outcome and saves any new preferences.
5. The UI shows the reply, the approval card, the updated calendar, the reasoning log and the preferences.

## 5. Conflict negotiation

`find_best_slot` gives every (provider, date, time) option a score:

| Factor | Rule |
|---|---|
| Time preference | +25 if the slot matches the preferred time of day, 0 if not, +15 if there is no preference |
| Cost | Up to +30 for cheaper options; **−40 if over budget** |
| Calendar conflict | Options that clash with an equal or higher-priority event are **discarded**. A clash with a lower-priority event costs −15 (that event would be moved). No clash: +10 |
| Rating | (rating − 3) × 10 |
| Distance | −1 per km |
| Weather (live) | −10 if the chance of rain is 60% or more |
| Holidays (live) | Public holidays are skipped |
| Urgency | Earlier dates score higher, and more so for high-priority tasks |

The top 3 options come back **with the score breakdown**, so the agent can explain its trade-off. For direct scheduling, `schedule_event` returns a conflict with a negotiation hint. The agent moves only **lower-priority** events (`reschedule_event` finds the next free slot automatically) and records the reason. The tool enforces this: it moves an event only if `schedule_event` or `book_appointment` reported a clash with it in the last 15 minutes, for a strictly higher-priority item that still overlaps it on the calendar. Otherwise it refuses. When the user asks to move one of their own events, the agent uses `move_event` instead: no clash is needed, but the new time must be free, so nothing else is bumped.

## 6. Preference learning

* **Explicit:** "I prefer mornings" or "keep it under ₹1,000" are saved by the Executor (`save_preference`) or caught by the Reflection Agent.
* **Implicit (behaviour):**
  * two bookings in a row at the same time of day set `preferred_time_of_day`,
  * approving 2 over-budget bookings raises `max_budget_per_booking`; rejecting one marks the budget as firm,
  * approving 2 payments above the limit raises `auto_pay_limit`.
* Preferences are injected into the Executor's system prompt on every turn and used by the negotiation engine.

## 7. Frameworks, models and tools

| Category | Choice |
|---|---|
| Agent framework | LangGraph 1.3 (StateGraph, ToolNode, MemorySaver), LangChain Core |
| LLM | Google Gemini `gemini-3.5-flash-lite` (configurable, e.g. `gemini-3.8-flash`) via `langchain-google-genai` |
| Embeddings | Gemini `gemini-embedding-001` (local hashing fallback for offline tests) |
| Vector database | ChromaDB (in-memory, cosine similarity) |
| External APIs | Open-Meteo forecast and geocoding, Nager.Date public holidays (REST, JSON, no key) |
| UI | Streamlit |
| Deployment | Streamlit Community Cloud |
| Testing | pytest with a scripted fake LLM to test the full graph offline |

### Tool list

| Tool | Type |
|---|---|
| get_overview, add_task, complete_task | Memory / state |
| schedule_event, reschedule_event, move_event, set_reminder | Calendar actions (simulated) |
| search_providers, find_best_slot, book_appointment | Booking and negotiation (simulated providers) |
| pay_bill | Payment (simulated, needs approval above the limit) |
| draft_follow_up | Messaging (simulated outbox) |
| get_weather_forecast | **Live external API** |
| get_public_holidays | **Live external API** |
| search_life_docs | **RAG** |
| save_preference | Long-term memory |

## 8. Safety, ethics and explainability

* **No real money or bookings:** payments and bookings are simulated in this prototype.
* **Human approval** is required for payments above the auto-pay limit and for over-budget bookings. A rejected payment is never re-queued by the agent on its own: the user re-submits it with the **Re-submit** button or by asking.
* **No hallucinated confirmations:** the prompt forbids claiming an action that a tool did not confirm, and confirmation numbers come only from tools.
* **Explainability:** a full reasoning log, plus a score breakdown for every negotiated option.
* **Privacy:** API keys come from environment variables or Streamlit secrets and are never committed. The sample documents are fictional.
* **Priority guard:** the agent never displaces an event of equal or higher priority.

## 9. Testing

`tests/test_agent.py` (16 tests, no API key needed) covers: conflict detection and rescheduling, never bumping higher-priority events, refusing to move an event without a real, current clash, moving an event on the user's request without bumping others, reporting rejected payments as rejected and re-submitting them (in the tool and with the UI button), negotiation that respects budget and time preference, payment approval with learning, booking with an automatic reminder and time learning, parallel tool calls that must not lose each other's writes, no double payments or repeated approval requests, no slots offered in the past, RAG retrieval, and the **full LangGraph loop** using a scripted fake LLM.

## 10. Limitations and future work

* Replace the simulated tools with real ones: Google Calendar, UPI or payment gateways, email or WhatsApp, and clinic booking APIs. An MCP server could expose these.
* Per-user authentication and a database instead of one JSON file.
* A scheduler (cron) so the daily check runs proactively without a prompt.
* Let users upload their own documents to the RAG store.
