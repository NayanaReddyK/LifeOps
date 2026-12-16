"""LifeOps multi-agent workflow, built with LangGraph.

    user message
        |
  [1] Intent Agent      -> structured understanding: tasks, deadlines, priorities, costs, stated preferences
        |
  [2] Executor Agent    <-> [Tools]   ReAct loop with Gemini function calling
        |                            (calendar, booking, payments, reminders, live weather/holidays, RAG, memory)
  [3] Reflection Agent  -> checks the result, learns preferences into long-term memory
        |
      reply
"""
from __future__ import annotations

import json
import os
from datetime import timedelta
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from . import store
from .tools import ALL_TOOLS, day_label, save_preference

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ---------- structured outputs ----------
class LifeTask(BaseModel):
    title: str = Field(description="short task name, e.g. 'Pay electricity bill'")
    category: Literal["bill", "appointment", "deadline", "renewal", "errand", "other"]
    due_date: str = Field(description="YYYY-MM-DD, resolved from relative dates like 'Friday' using today's date; empty if unknown")
    priority: Literal["low", "medium", "high", "critical"]
    estimated_cost_inr: float = 0
    action_needed: Literal["pay", "book", "schedule", "remind", "follow_up", "renew", "none"]


class StatedPreference(BaseModel):
    name: str = Field(description="preferred_time_of_day | max_budget_per_booking | auto_pay_limit | reminder_lead_days | city | priority_rule | other_snake_case_name")
    value: str
    reason: str


class Intent(BaseModel):
    goal: str = Field(description="one sentence: what the user wants")
    request_type: Literal["new_responsibilities", "booking", "payment", "question", "preference", "follow_up", "daily_check", "chit_chat"]
    tasks: list[LifeTask] = Field(default_factory=list)
    stated_preferences: list[StatedPreference] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list, description="time, budget or priority constraints mentioned")


class Reflection(BaseModel):
    goal_met: bool
    new_preferences: list[StatedPreference] = Field(default_factory=list, description="preferences revealed in this exchange that are not already stored")
    note: str = Field(description="one-line self-critique or follow-up the agent should remember")


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: dict
    reflection: dict


# ---------- prompts ----------
INTENT_PROMPT = """You are the Intent Agent of LifeOps, a personal operations assistant.
Now is {today} ({weekday}). Read the user's latest message (and recent context) and extract their
responsibilities as structured tasks. Resolve relative dates to YYYY-MM-DD using ONLY this table (never work out a
weekday yourself):
{dates}
Judge priority from consequences
(lapsed insurance, disconnection, health = high/critical; errands = low). Capture any stated preferences."""

EXECUTOR_PROMPT = """You are the Executor Agent of LifeOps, an autonomous digital executive assistant.
Now is {today} ({weekday}, user local time). You do not just remind: you ACT using tools.

Dates (computed for you; the only source for weekdays and today/tomorrow):
{dates}

Understood intent (from the Intent Agent):
{intent}

User's learned preferences (long-term memory):
{prefs}

How to work (ReAct: think, act with a tool, observe, repeat):
1. Call get_overview first when the request touches the calendar, tasks, bookings or payments.
2. Record each new responsibility with add_task.
3. Check the user's documents with search_life_docs for late fees, grace periods and penalties before deciding urgency.
4. Act: book_appointment (use find_best_slot first), pay_bill, schedule_event, set_reminder, draft_follow_up.
   Always set a reminder for anything with a deadline you cannot complete now.
5. NEGOTIATE conflicts:
   - Time: if schedule_event or a booking reports a conflict, compare priorities. Move a LOWER-priority event with
     reschedule_event (give a reason), never a higher or equal one; otherwise choose another slot. Two events clash
     only if their times overlap; never move an event that does not clash (reschedule_event refuses such moves).
   - When the USER asks to move one of their own events, use move_event (not reschedule_event). Never emulate a
     move by creating a copy with schedule_event; if move_event reports the new time is taken, ask the user.
   - Cost: respect max_budget_per_booking; if the best option is over budget, say so and offer the cheaper alternative.
   - Priority: when several tasks compete, do the most consequential first and explain why.
6. Use get_weather_forecast (live) for travel-heavy errands and respect public holidays.
7. When the user states a preference ("I prefer mornings", "keep it under 1000"), call save_preference.
8. Money: for every bill, renewal or subscription with a known amount (insurance premium, rent, electricity...), CALL
   pay_bill, one call per bill, even for large amounts. The tool itself decides whether it pays automatically or creates
   an approval request; do not decide that yourself. Bookings over budget also become approval requests. Only say
   something is "waiting for approval" if a tool returned status awaiting_user_approval for it, and tell the user to
   approve it in the Approvals panel.
9. Never claim an action happened unless a tool confirmed it in this turn. Never book or schedule in the past: today's
   date and current time are given above.
10. A payment the user REJECTED (pay_bill returns "rejected_by_user", or it is in decided_approvals as rejected) is
    not in the Approvals panel: never ask the user to approve it there. Say it was rejected and not paid, and that it
    can be re-submitted if they want. Re-submit (pay_bill with resubmit=true) only when the user explicitly asks.
    A request in pending_approvals with a "note" saying it was re-submitted is WAITING for approval, not rejected.
11. Weekdays and today/tomorrow: NEVER work them out yourself. Every date in a tool result comes with a "<field>_day"
    entry (e.g. "date_day": "Thursday 17 Dec 2026 (tomorrow)"); copy the weekday and the relative day from it, or from
    the date table above. Only call something "today" if its _day entry says (today).

Finish with a short, friendly summary: what you did (with confirmation numbers), what conflicts you resolved and why,
what is waiting for approval, and upcoming reminders. Use INR (₹). Bookings and payments are simulated in this demo."""

REFLECT_PROMPT = """You are the Reflection Agent of LifeOps. Review the exchange below. Decide if the user's goal was met,
and list any user preferences revealed (time of day, budget, providers, reminder habits, priorities) that are NOT already
in the stored preferences: {prefs}. Only include preferences the user clearly expressed or demonstrated."""


# ---------- helpers ----------
def text_of(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def _prefs() -> dict:
    return {k: v["value"] for k, v in store.load()["preferences"].items()}


def _today() -> dict:
    n = store.now()
    t = n.date()
    dates = "\n".join(f"  {t + timedelta(days=i)} = {day_label((t + timedelta(days=i)).isoformat())}" for i in range(-1, 15))
    return {"today": n.strftime("%Y-%m-%d %H:%M"), "weekday": n.strftime("%A"), "dates": dates}


def _recent(messages: list[BaseMessage], turns: int = 4) -> list[BaseMessage]:
    """Short-term memory window: last N user turns with their tool calls intact."""
    idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    return messages[idx[-turns]:] if len(idx) > turns else messages


def make_llm(model: str | None = None):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model or DEFAULT_MODEL, temperature=0.2, max_retries=2)


# ---------- graph ----------
def build_graph(llm=None, checkpointer=None):
    llm = llm or make_llm()
    executor_llm = llm.bind_tools(ALL_TOOLS)
    intent_llm = llm.with_structured_output(Intent)
    reflect_llm = llm.with_structured_output(Reflection)

    def intent_agent(state: State):
        convo = _recent(state["messages"], 2)
        try:
            intent = intent_llm.invoke([SystemMessage(INTENT_PROMPT.format(**_today()))] + convo)
            intent = intent.model_dump() if hasattr(intent, "model_dump") else dict(intent)
        except Exception as e:  # keep going even if structured parsing fails
            intent = {"goal": text_of(state["messages"][-1]), "request_type": "question", "tasks": [], "error": str(e)}
        store.log("intent", f"Intent: {intent.get('goal')} [{intent.get('request_type')}], {len(intent.get('tasks', []))} task(s)", intent)
        return {"intent": intent}

    def executor_agent(state: State):
        sys = SystemMessage(EXECUTOR_PROMPT.format(
            intent=json.dumps(state.get("intent", {}), indent=1), prefs=json.dumps(_prefs()), **_today()))
        resp = executor_llm.invoke([sys] + _recent(state["messages"]))
        calls = getattr(resp, "tool_calls", None) or []
        if calls:
            store.log("reasoning", "Decided to call: " + ", ".join(f"{c['name']}({json.dumps(c['args'])[:120]})" for c in calls))
        return {"messages": [resp]}

    def route(state: State):
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "reflection_agent"

    def reflection_agent(state: State):
        convo = _recent(state["messages"], 1)
        transcript = "\n".join(f"{m.type}: {text_of(m)[:600]}" for m in convo if text_of(m))
        try:
            r = reflect_llm.invoke([SystemMessage(REFLECT_PROMPT.format(prefs=json.dumps(_prefs()))), HumanMessage(transcript)])
            r = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        except Exception as e:
            r = {"goal_met": True, "new_preferences": [], "note": f"reflection skipped: {e}"}
        current = _prefs()
        for p in r.get("new_preferences", []):
            if str(current.get(p["name"])) != str(p["value"]):
                save_preference.invoke({"name": p["name"], "value": p["value"], "reason": p["reason"]})
        store.log("reflection", f"Reflection: goal met = {r.get('goal_met')}. {r.get('note', '')}", r)
        return {"reflection": r}

    g = StateGraph(State)
    g.add_node("intent_agent", intent_agent)
    g.add_node("executor_agent", executor_agent)
    g.add_node("tools", ToolNode(ALL_TOOLS))
    g.add_node("reflection_agent", reflection_agent)
    g.add_edge(START, "intent_agent")
    g.add_edge("intent_agent", "executor_agent")
    g.add_conditional_edges("executor_agent", route, {"tools": "tools", "reflection_agent": "reflection_agent"})
    g.add_edge("tools", "executor_agent")
    g.add_edge("reflection_agent", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def run_turn(graph, thread_id: str, user_text: str) -> str:
    out = graph.invoke({"messages": [HumanMessage(user_text)]},
                       config={"configurable": {"thread_id": thread_id}, "recursion_limit": 40})
    for m in reversed(out["messages"]):
        if isinstance(m, AIMessage) and text_of(m).strip():
            return text_of(m)
    return "Done."


def stream_turn(graph, thread_id: str, user_text: str):
    """Yield (step_kind, label, detail) for each node as it runs, for a live view in the UI.
    The last item is ("final", reply_text, None)."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    for chunk in graph.stream({"messages": [HumanMessage(user_text)]}, config=config, stream_mode="updates"):
        for node, update in chunk.items():
            if not update:
                continue
            if node == "intent_agent":
                it = update.get("intent", {})
                yield "intent", f"Understood: {it.get('goal', '')}", it
            elif node == "executor_agent":
                msg = update["messages"][-1]
                for c in getattr(msg, "tool_calls", None) or []:
                    yield "call", f"Calling `{c['name']}`", c["args"]
            elif node == "tools":
                for m in update["messages"]:
                    body = text_of(m)
                    try:
                        parsed = json.loads(body)
                    except (ValueError, TypeError):
                        parsed = {"result": body[:500]}
                    status = parsed.get("status") if isinstance(parsed, dict) else None
                    yield "result", f"`{m.name}` → {status or 'done'}", parsed
            elif node == "reflection_agent":
                r = update.get("reflection", {})
                yield "reflect", f"Reflection: {r.get('note', '')}", r
    msgs = graph.get_state(config).values["messages"]
    for m in reversed(msgs):
        if isinstance(m, AIMessage) and text_of(m).strip():
            yield "final", text_of(m), None
            return
    yield "final", "Done.", None
