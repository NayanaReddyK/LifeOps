"""LifeOps Agent: Streamlit UI."""
from __future__ import annotations

import html
import os
import uuid
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:  # Streamlit Cloud secrets -> env
    for k in ("GOOGLE_API_KEY", "GEMINI_MODEL", "LIFEOPS_TZ"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
except Exception:
    pass

from agent import rag, store  # noqa: E402
from agent.graph import DEFAULT_MODEL, build_graph, make_llm, stream_turn  # noqa: E402
from agent.tools import resolve_approval, resubmit_approval  # noqa: E402

st.set_page_config(page_title="LifeOps Agent", page_icon="🗂️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 3rem; max-width: 1350px;}
.hero {background: linear-gradient(120deg, #2b2370 0%, #1a3a5c 55%, #0f3d3a 100%);
       border-radius: 18px; padding: 22px 28px; margin-bottom: 18px; border: 1px solid #2c3145;}
.hero h1 {font-size: 1.9rem; margin: 0; color: #fff;}
.hero p {margin: 4px 0 0 0; color: #c8cce0; font-size: 0.98rem;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.75rem; margin: 2px 6px 2px 0;
       background: rgba(255,255,255,0.12); color: #e9e9ff;}
.stat {background: #181B25; border: 1px solid #262b3b; border-radius: 14px; padding: 14px 18px;}
.stat .v {font-size: 1.7rem; font-weight: 700; color: #fff;}
.stat .l {font-size: 0.78rem; color: #9aa0b8; text-transform: uppercase; letter-spacing: .05em;}
.card {background: #181B25; border: 1px solid #262b3b; border-left: 4px solid var(--c, #7C6CF2);
       border-radius: 12px; padding: 10px 14px; margin-bottom: 8px;}
.card .t {font-weight: 600; color: #fff;}
.card .s {font-size: 0.82rem; color: #9aa0b8;}
.badge {float: right; font-size: 0.7rem; padding: 2px 8px; border-radius: 999px; background: var(--c, #7C6CF2); color: #0F1117; font-weight: 700;}
.day {font-size: 0.78rem; color: #9aa0b8; text-transform: uppercase; letter-spacing: .06em; margin: 10px 0 6px 0;}
.step {font-size: 0.9rem; padding: 3px 0;}
div[data-testid="stChatMessage"] {background: #151822; border-radius: 14px; border: 1px solid #23283a;}
</style>
""", unsafe_allow_html=True)

PRIORITY_COLOR = {"critical": "#FF5C7A", "high": "#FF9F43", "medium": "#7C6CF2", "low": "#2ED3A0"}
MODELS = [DEFAULT_MODEL] + [m for m in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash") if m != DEFAULT_MODEL]
SAMPLES = [
    ("💡 New responsibilities", "My electricity bill of ₹1,350 is due this Friday, my car insurance renews on 20 December (₹12,400), and I need a dentist check-up sometime in the next 5 days."),
    ("🧠 Teach a preference", "I prefer morning appointments and keep bookings under ₹1,000."),
    ("⚔️ Force a conflict", "Book a dentist on the day of my exam, it's important, and pay my rent of ₹18,000."),
    ("📨 Follow up", "My landlord hasn't fixed the leaking tap for 10 days. Follow up with him."),
    ("🔎 Daily check", "Run your daily check: what's due soon, what's at risk, and act on it."),
]
STEP_ICON = {"intent": "🎯", "call": "🛠️", "result": "✅", "reflect": "🪞"}

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### 🗂️ LifeOps Agent")
    if not os.getenv("GOOGLE_API_KEY"):
        key = st.text_input("Gemini API key", type="password", help="Free key from aistudio.google.com. Not stored.")
        if key:
            os.environ["GOOGLE_API_KEY"] = key
            st.rerun()
        st.warning("Add GOOGLE_API_KEY to .env / Streamlit secrets, or paste it above.")
    else:
        st.success("Gemini connected", icon="🔑")
    model = st.selectbox("Model", MODELS, index=0)
    st.markdown("**Try a scenario**")
    for i, (label, text) in enumerate(SAMPLES):
        if st.button(label, key=f"s{i}", help=text, width="stretch"):
            st.session_state.queued = text
    st.divider()
    if st.button("🔄 Reset demo data", width="stretch"):
        store.reset()
        st.session_state.clear()
        st.rerun()
    st.caption("Bookings, payments and messages are simulated. Weather and holidays come from live APIs.")


@st.cache_resource(show_spinner=False)
def get_graph(model_name: str, key_marker: str):
    return build_graph(make_llm(model_name))


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []  # list of dicts: role, text, steps
# sessions started under the previous UI stored (role, text) tuples
st.session_state.chat = [m if isinstance(m, dict) else {"role": m[0], "text": m[1], "steps": []}
                         for m in st.session_state.chat]

data = store.load()
today = store.today()
pending = [a for a in data["approvals"] if a["status"] == "pending"]
week = (today + timedelta(days=7)).isoformat()

# ---------- hero + stats ----------
st.markdown("""
<div class="hero">
  <h1>🗂️ LifeOps Agent</h1>
  <p>Your digital executive assistant. It understands your responsibilities, acts on them, negotiates conflicts and learns how you like things done.</p>
  <div style="margin-top:10px">
    <span class="pill">LangGraph multi-agent</span><span class="pill">Gemini function calling</span>
    <span class="pill">RAG · ChromaDB</span><span class="pill">Live weather & holidays</span><span class="pill">Human-in-the-loop</span>
  </div>
</div>""", unsafe_allow_html=True)

stats = [
    ("Open tasks", len([t for t in data["tasks"] if t["status"] != "done"])),
    ("Events this week", len([e for e in data["events"] if today.isoformat() <= e["date"] <= week])),
    ("Awaiting approval", len(pending)),
    ("Paid by agent", f"₹{sum(p['amount_inr'] for p in data['payments']):,.0f}"),
    ("Preferences learned", len([p for p in data["preferences"].values() if p.get("learned_at")])),
]
for col, (label, value) in zip(st.columns(len(stats)), stats):
    col.markdown(f'<div class="stat"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)
st.write("")


def card(title: str, sub: str, priority: str = "medium", badge: str | None = None) -> str:
    c = PRIORITY_COLOR.get(priority, "#7C6CF2")
    b = f'<span class="badge">{html.escape(str(badge or priority))}</span>'
    return f'<div class="card" style="--c:{c}">{b}<div class="t">{html.escape(str(title))}</div><div class="s">{html.escape(str(sub))}</div></div>'


def approvals_panel(items, prefix):
    for a in items:
        with st.container(border=True):
            st.markdown(f"🙋 **{a['kind'].title()} needs your approval**  \n{a['summary']}")
            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("Approve", key=f"{prefix}y{a['id']}", type="primary", width="stretch"):
                res = resolve_approval(a["id"], True)
                st.session_state.chat.append({"role": "assistant", "text": f"✅ Approved: {a['summary']}. Result: **{res.get('status')}**", "steps": []})
                st.rerun()
            if c2.button("Reject", key=f"{prefix}n{a['id']}", width="stretch"):
                resolve_approval(a["id"], False)
                st.session_state.chat.append({"role": "assistant", "text": f"❌ Rejected: {a['summary']}. I'll remember that.", "steps": []})
                st.rerun()


def step_line(kind: str, label: str) -> None:
    st.markdown(f'<div class="step">{STEP_ICON.get(kind, "•")} {html.escape(label).replace("`", "")}</div>', unsafe_allow_html=True)


def render_steps(steps):
    with st.expander(f"🧠 How I decided ({len(steps)} steps)", expanded=False):
        for kind, label, _ in steps:
            step_line(kind, label)


tab_chat, tab_cal, tab_appr, tab_log, tab_pref, tab_arch = st.tabs(
    ["💬 Assistant", "📅 Calendar & Tasks", f"🙋 Approvals ({len(pending)})", "🧠 Reasoning log", "⚙️ Preferences", "🏗️ Architecture"])

# ---------- assistant ----------
with tab_chat:
    left, right = st.columns([2.2, 1], gap="large")
    with right:
        st.markdown("##### Coming up")
        upcoming = sorted([e for e in data["events"] if e["date"] >= today.isoformat()], key=lambda e: (e["date"], e["start"]))[:6]
        for e in upcoming:
            d = date.fromisoformat(e["date"])
            st.markdown(card(e["title"], f"{d:%a %d %b} · {e['start']}–{e['end']}", e["priority"]), unsafe_allow_html=True)
        if not upcoming:
            st.caption("Nothing scheduled.")
    with left:
        if pending:
            approvals_panel(pending, "chat")
        if not st.session_state.chat:
            st.info("👋 Tell me what's on your plate: bills, appointments, renewals, deadlines. Or pick a scenario in the sidebar.")
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                if m.get("steps"):
                    render_steps(m["steps"])
                st.markdown(m["text"])

    prompt = st.chat_input("e.g. Rent of ₹18,000 is due on the 5th and I need a haircut this weekend…")
    prompt = prompt or st.session_state.pop("queued", None)
    if prompt:
        with left:
            st.session_state.chat.append({"role": "user", "text": prompt, "steps": []})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                steps, reply = [], ""
                if not os.getenv("GOOGLE_API_KEY"):
                    reply = "Please add a Gemini API key in the sidebar first."
                else:
                    with st.status("Understanding → planning → acting → reflecting…", expanded=True) as status:
                        try:
                            for kind, label, detail in stream_turn(get_graph(model, os.getenv("GOOGLE_API_KEY")[-4:]),
                                                                    st.session_state.thread_id, prompt):
                                if kind == "final":
                                    reply = label
                                    continue
                                steps.append((kind, label, detail))
                                step_line(kind, label)
                            calls = len([s for s in steps if s[0] == "call"])
                            status.update(label=f"Done: {calls} tool calls", state="complete", expanded=False)
                        except Exception as e:
                            status.update(label="Agent error", state="error")
                            reply = f"⚠️ The agent hit an error: `{e}`. If it's a quota error, wait a minute or switch model."
                st.markdown(reply)
            st.session_state.chat.append({"role": "assistant", "text": reply, "steps": steps})
        st.rerun()

# ---------- calendar & tasks ----------
with tab_cal:
    data = store.load()
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.markdown("##### 📅 Next 14 days")
        horizon = (today + timedelta(days=14)).isoformat()
        evs = sorted([e for e in data["events"] if today.isoformat() <= e["date"] <= horizon], key=lambda e: (e["date"], e["start"]))
        last = None
        for e in evs:
            if e["date"] != last:
                d = date.fromisoformat(e["date"])
                st.markdown(f'<div class="day">{"Today" if d == today else f"{d:%A %d %b}"}</div>', unsafe_allow_html=True)
                last = e["date"]
            src = "added by agent" if e.get("source") == "agent" else e.get("category", "")
            st.markdown(card(e["title"], f"{e['start']}–{e['end']} · {src}", e["priority"]), unsafe_allow_html=True)
        if not evs:
            st.caption("No events.")
    with c2:
        st.markdown("##### ✅ Tasks")
        for t in sorted(data["tasks"], key=lambda t: (t["status"] == "done", t.get("due_date") or "9999")):
            cost = f" · ₹{t['estimated_cost_inr']:,.0f}" if t.get("estimated_cost_inr") else ""
            st.markdown(card(("✔ " if t["status"] == "done" else "") + t["title"],
                             f"{t['category']} · due {t.get('due_date') or '—'}{cost}", t["priority"], t["status"]), unsafe_allow_html=True)
        if not data["tasks"]:
            st.caption("No tasks yet.")
        st.markdown("##### ⏰ Reminders")
        for r in data["reminders"][-6:][::-1]:
            st.markdown(card(r["title"], f"{r['remind_at']} via {r['channel']}", "low", "reminder"), unsafe_allow_html=True)
        if not data["reminders"]:
            st.caption("No reminders yet.")
    st.divider()
    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.markdown("##### 🎫 Bookings")
        for b in data["bookings"][::-1]:
            st.markdown(card(f"{b['provider']} ({b['service']})", f"{b['date']} {b['time']} · ₹{b['price_inr']:,} · {b['confirmation']}", "medium", "booked"), unsafe_allow_html=True)
        st.markdown("##### 💸 Payments")
        for p in data["payments"][::-1]:
            st.markdown(card(p["biller"], f"₹{p['amount_inr']:,.0f} · ref {p['reference']} · {p['paid_on']}", "low", "paid"), unsafe_allow_html=True)
        if not data["bookings"] and not data["payments"]:
            st.caption("Nothing booked or paid yet.")
    with b2:
        st.markdown("##### 📨 Outbox (follow-ups)")
        for d in reversed(data["drafts"]):
            with st.expander(f"To {d['to']}: {d['subject']}"):
                st.write(d["body"])
        if not data["drafts"]:
            st.caption("No follow-ups yet.")

# ---------- approvals ----------
with tab_appr:
    st.caption("Human-in-the-loop: payments above your auto-pay limit and bookings over budget wait here. Your decisions teach the agent.")
    if pending:
        approvals_panel(pending, "tab")
    else:
        st.success("Nothing waiting for approval.")
    done = [a for a in store.load()["approvals"] if a["status"] != "pending"]
    rejected = [a for a in done if a["status"] == "rejected"]
    if rejected:
        st.markdown("##### ↩️ Rejected")
        st.caption("Changed your mind? Re-submit a rejected request to approve it after all.")
        for a in rejected:
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(card(a["summary"], f"{a['kind']} · you rejected this", "critical", "rejected"), unsafe_allow_html=True)
            if c2.button("Re-submit", key=f"re{a['id']}", width="stretch"):
                resubmit_approval(a["id"])
                st.session_state.chat.append({"role": "assistant", "text": f"↩️ Re-submitted for approval: {a['summary']}", "steps": []})
                st.rerun()
    if done:
        st.markdown("##### History")
        st.dataframe(pd.DataFrame(done)[["kind", "summary", "status"]], hide_index=True, width="stretch")

# ---------- reasoning log ----------
with tab_log:
    st.caption("Every decision the agents make: intent, tool calls, RAG lookups, conflicts, negotiation, approvals and learning.")
    icons = {"intent": "🎯", "reasoning": "🤔", "action": "⚡", "tool": "🌐", "rag": "📚", "conflict": "⚠️",
             "negotiation": "🤝", "approval": "🙋", "learning": "🧠", "reflection": "🪞"}
    kinds = st.pills("Filter", list(icons), default=list(icons), selection_mode="multi",
                     format_func=lambda k: f"{icons[k]} {k}")
    for entry in reversed(store.load()["log"]):
        if entry["kind"] in (kinds or []):
            with st.expander(f"{icons.get(entry['kind'], '•')} {entry['time']}  {entry['message'][:150]}"):
                if entry["kind"] == "negotiation" and entry["detail"].get("top_options"):
                    st.dataframe(pd.DataFrame([{"provider": o["provider"], "date": o["date"], "time": o["time"], "₹": o["price_inr"],
                                                "score": o["score"], **o["breakdown"]} for o in entry["detail"]["top_options"]]),
                                 hide_index=True, width="stretch")
                st.json(entry["detail"], expanded=False)

# ---------- preferences ----------
with tab_pref:
    st.caption("Long-term memory. Learned from what you say (Reflection Agent) and what you do (approvals, bookings).")
    prefs = store.load()["preferences"]
    cols = st.columns(3)
    for i, (k, v) in enumerate(prefs.items()):
        learned = bool(v.get("learned_at"))
        cols[i % 3].markdown(card(f"{k.replace('_', ' ').title()}: {v['value']}", v["reason"],
                                  "high" if learned else "low", "learned" if learned else "default"), unsafe_allow_html=True)
    fb = store.load()["feedback"]
    if fb:
        st.markdown("##### Feedback history")
        st.dataframe(pd.DataFrame(fb)[["kind", "approved", "at"]], hide_index=True, width="stretch")

# ---------- architecture ----------
with tab_arch:
    a1, a2 = st.columns([1, 1.2], gap="large")
    with a1:
        st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor="white", color="#2c3145", fillcolor="#232842"];
  edge [color="#9aa0b8", fontcolor="#9aa0b8", fontname="Helvetica", fontsize=10];
  start [label="User message", shape=oval, fillcolor="#2b2370"];
  intent [label="Intent Agent\\nstructured output", fillcolor="#3b2f8f"];
  exec [label="Executor Agent\\nReAct + function calling", fillcolor="#1a3a5c"];
  tools [label="16 Tools\\ncalendar, booking, payments\\nweather & holidays (live)\\nRAG, memory", fillcolor="#0f3d3a"];
  refl [label="Reflection Agent\\nlearns preferences", fillcolor="#5a2a4a"];
  end [label="Reply + approvals", shape=oval, fillcolor="#2b2370"];
  start -> intent -> exec;
  exec -> tools [label="tool calls"]; tools -> exec [label="observations"];
  exec -> refl [label="done"]; refl -> end;
}""")
    with a2:
        st.markdown("""
**Multi-agent LangGraph workflow**

1. **Intent Agent** turns a messy message into typed tasks (category, due date, priority, cost, action) using Gemini structured output.
2. **Executor Agent** runs a ReAct loop with Gemini function calling over 16 tools.
3. **Tools**: calendar, reminders, booking, payments and follow-ups (simulated); **live** weather (Open-Meteo) and public holidays (Nager.Date); **RAG** over personal documents (ChromaDB); memory.
4. **Negotiation engine** (`find_best_slot`, conflict-aware `schedule_event` / `reschedule_event`) scores options on time preference, cost vs budget, priority conflicts, rating, distance, weather and holidays. Events are only moved for a real clash with something more important, or with `move_event` when you ask.
5. **Reflection Agent** checks the outcome and saves newly revealed preferences.
6. **Human-in-the-loop**: big payments and over-budget bookings need approval, and approvals teach the agent. A rejected request can be re-submitted from the Approvals tab.
""")
        st.caption(f"Vector store embedder: {rag.embedder_name()} · Time zone: {store.TZ.key}")
