"""Offline tests: tools, negotiation, learning, RAG and the full LangGraph loop with a scripted fake LLM."""
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

os.environ["LIFEOPS_DATA_DIR"] = tempfile.mkdtemp()
os.environ.pop("GOOGLE_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from agent import rag, store, tools  # noqa: E402
from agent.graph import Intent, Reflection, build_graph, run_turn  # noqa: E402

D = lambda n: (store.today() + timedelta(days=n)).isoformat()  # noqa: E731


def setup_function():
    store.reset()


def test_conflict_and_reschedule():
    r = tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30", "priority": "high"})
    assert r["status"] == "conflict" and "LOWER" in r["negotiation_hint"]
    mv = tools.reschedule_event.invoke({"event_id": "evt_movie1", "reason": "doctor is higher priority"})
    assert mv["status"] == "rescheduled"
    r = tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30", "priority": "high"})
    assert r["status"] == "scheduled"


def test_never_bumps_higher_priority():
    r = tools.schedule_event.invoke({"title": "Haircut", "date_str": D(2), "start_time": "11:00", "priority": "low"})
    assert "equal or higher" in r["negotiation_hint"]


def test_negotiation_respects_budget_and_time_pref():
    tools.save_preference.invoke({"name": "preferred_time_of_day", "value": "morning", "reason": "test"})
    tools.save_preference.invoke({"name": "max_budget_per_booking", "value": "1000", "reason": "test"})
    res = tools.find_best_slot.invoke({"service": "dentist", "earliest_date": D(1), "latest_date": D(5)})
    best = res["top_options"][0]
    assert not best["over_budget"] and best["price_inr"] <= 1000
    assert int(best["time"][:2]) < 12


def test_payment_approval_and_learning():
    small = tools.pay_bill.invoke({"biller": "City Power", "amount_inr": 1350, "due_date": D(3)})
    assert small["status"] == "paid"
    for amt in (18000, 19000):
        big = tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": amt, "due_date": D(5)})
        assert big["status"] == "awaiting_user_approval"
        assert tools.resolve_approval(big["approval"]["id"], True)["status"] == "paid"
    assert store.pref("auto_pay_limit") == 19000


def test_booking_flow_sets_reminder_and_learns_time():
    for n in (1, 4):
        day = store.today() + timedelta(days=n)
        from agent import providers
        while not [s for s in providers.free_slots("plumb_fix", day) if s < "12:00"]:
            day += timedelta(days=1)
        slot = [s for s in providers.free_slots("plumb_fix", day) if s < "12:00"][0]
        r = tools.book_appointment.invoke({"provider_id": "plumb_fix", "date_str": day.isoformat(), "time": slot})
        assert r["status"] in ("booked", "conflict")
    if len(store.load()["bookings"]) == 2:
        assert store.pref("preferred_time_of_day") == "morning"
    assert store.load()["reminders"]


def test_parallel_tool_calls_do_not_lose_writes():
    """ToolNode runs parallel tool calls in threads; every write must survive."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(tools.add_task, {"title": f"Task {i}", "category": "other", "due_date": D(3)}) for i in range(12)]
    jobs += [(tools.pay_bill, {"biller": f"Biller {i}", "amount_inr": 100 + i, "due_date": D(2)}) for i in range(6)]
    jobs += [(tools.pay_bill, {"biller": "Insurer", "amount_inr": 12400, "due_date": D(4)})]
    jobs += [(tools.set_reminder, {"title": f"R{i}", "remind_at": f"{D(1)} 09:00"}) for i in range(6)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda j: j[0].invoke(j[1]), jobs))
    data = store.load()
    assert len(data["tasks"]) == 12
    assert len(data["payments"]) == 6
    assert len([a for a in data["approvals"] if a["status"] == "pending"]) == 1
    assert len(data["reminders"]) == 6
    assert len([e for e in data["log"] if e["kind"] == "action"]) == 12 + 6 + 6


def test_no_double_payment_or_repeat_approval():
    tools.add_task.invoke({"title": "Electricity", "category": "bill", "due_date": D(2), "estimated_cost_inr": 1350})
    assert tools.pay_bill.invoke({"biller": "Electricity Board", "amount_inr": 1350, "due_date": D(2)})["status"] == "paid"
    assert store.load()["tasks"][0]["status"] == "done"  # linked by cost + due date without a task_id
    again = tools.pay_bill.invoke({"biller": "City Power", "amount_inr": 1350, "due_date": D(2)})
    assert again["status"] == "already_paid" and len(store.load()["payments"]) == 1
    big = tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": 18000, "due_date": D(5)})
    assert tools.pay_bill.invoke({"biller": "Rent", "amount_inr": 18000, "due_date": D(5)})["status"] == "awaiting_user_approval"
    assert len(store.load()["approvals"]) == 1
    tools.resolve_approval(big["approval"]["id"], False)
    assert tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": 18000, "due_date": D(5)})["status"] == "rejected_by_user"
    assert len(store.load()["approvals"]) == 1


def _event(event_id):
    return next(e for e in store.load()["events"] if e["id"] == event_id)


def test_reschedule_refused_without_a_real_clash():
    gym = _event("evt_gym001")
    # nothing has clashed with the gym session: the move is refused and the event stays put
    r = tools.reschedule_event.invoke({"event_id": "evt_gym001", "reason": "make room"})
    assert r["status"] == "refused" and _event("evt_gym001") == gym
    # a clash with the movie does not justify moving the gym session (same day, different time)
    assert tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30",
                                        "priority": "high"})["status"] == "conflict"
    assert tools.reschedule_event.invoke({"event_id": "evt_gym001"})["status"] == "refused"
    # a clash with an equal or higher-priority event never justifies moving it
    tools.schedule_event.invoke({"title": "Haircut", "date_str": D(2), "start_time": "11:00", "priority": "low"})
    tools.schedule_event.invoke({"title": "Viva", "date_str": D(2), "start_time": "11:00", "priority": "high"})
    assert tools.reschedule_event.invoke({"event_id": "evt_exam01"})["status"] == "refused"
    assert _event("evt_exam01")["date"] == D(2)


def test_reschedule_refused_when_clash_is_stale():
    tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30", "priority": "high"})
    with store.transaction() as data:  # the clash was recorded long ago (a previous turn)
        data["conflicts"][-1]["at"] = "2000-01-01T00:00:00"
    assert tools.reschedule_event.invoke({"event_id": "evt_movie1"})["status"] == "refused"


def test_reschedule_allowed_after_booking_clash(monkeypatch):
    from agent import providers
    monkeypatch.setattr(providers, "free_slots", lambda pid, day: ["18:00"])
    r = tools.book_appointment.invoke({"provider_id": "plumb_fix", "date_str": D(3), "time": "18:00", "priority": "high"})
    assert r["status"] == "conflict" and r["conflicts_with"][0]["id"] == "evt_movie1"
    # an explicit new time that still overlaps the booking is rejected
    assert tools.reschedule_event.invoke({"event_id": "evt_movie1", "new_date": D(3),
                                          "new_start_time": "17:30"})["status"] == "conflict"
    mv = tools.reschedule_event.invoke({"event_id": "evt_movie1", "reason": "plumber is urgent"})
    assert mv["status"] == "rescheduled" and "Plumber" in mv["reason"]
    assert tools.book_appointment.invoke({"provider_id": "plumb_fix", "date_str": D(3), "time": "18:00",
                                          "priority": "high"})["status"] == "booked"


def test_move_event_on_user_request():
    # the user asks to move the gym session: no clash is needed, it just has to fit
    r = tools.move_event.invoke({"event_id": "evt_gym001", "new_date": D(4), "new_start_time": "07:30",
                                 "user_request": "move my gym to the next day"})
    assert r["status"] == "moved" and (_event("evt_gym001")["date"], _event("evt_gym001")["start"],
                                       _event("evt_gym001")["end"]) == (D(4), "07:30", "08:30")
    assert len([e for e in store.load()["events"] if e["title"] == "Gym session"]) == 1  # moved, not copied
    # a taken time is refused and the other event is never bumped
    assert tools.move_event.invoke({"event_id": "evt_gym001", "new_date": D(2),
                                    "new_start_time": "11:00"})["status"] == "conflict"
    assert _event("evt_exam01")["start"] == "10:00" and _event("evt_gym001")["date"] == D(4)
    # no time given: first free slot that day, around existing events
    r = tools.move_event.invoke({"event_id": "evt_proj01", "new_date": D(2)})
    assert r["status"] == "moved" and not tools._conflicts(store.load(), D(2), r["event"]["start"], r["event"]["end"], "evt_proj01")
    assert tools.move_event.invoke({"event_id": "evt_gym001", "new_date": D(-1),
                                    "new_start_time": "09:00"})["status"] == "error"  # past
    # negotiation stays strict: an event blocking something the agent just tried to place can't be moved this way
    tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30", "priority": "low"})
    assert tools.move_event.invoke({"event_id": "evt_movie1", "new_date": D(5)})["status"] == "refused"
    assert tools.reschedule_event.invoke({"event_id": "evt_movie1"})["status"] == "refused"  # equal priority
    assert _event("evt_movie1")["date"] == D(3)
    assert "move_event" in [t.name for t in tools.ALL_TOOLS] and len(tools.ALL_TOOLS) == 16


def test_rejected_payment_is_reported_not_requeued_and_can_be_resubmitted():
    first = tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": 18000, "due_date": D(5)})
    tools.resolve_approval(first["approval"]["id"], False)
    again = tools.pay_bill.invoke({"biller": "Rent", "amount_inr": 18000, "due_date": D(5)})
    assert again["status"] == "rejected_by_user" and "NOT waiting" in again["message"]
    assert not [a for a in store.load()["approvals"] if a["status"] == "pending"]
    # the user changes their mind and asks the agent to re-submit
    re = tools.pay_bill.invoke({"biller": "Rent", "amount_inr": 18000, "due_date": D(5), "resubmit": True})
    assert re["status"] == "awaiting_user_approval"
    assert tools.resubmit_approval(first["approval"]["id"])["status"] == "not_found"  # no second copy
    pending = [a for a in store.load()["approvals"] if a["status"] == "pending"]
    assert len(pending) == 1 and pending[0]["resubmitted_from"] == first["approval"]["id"]
    assert tools.resolve_approval(pending[0]["id"], True)["status"] == "paid"
    assert tools.pay_bill.invoke({"biller": "Rent", "amount_inr": 18000, "due_date": D(5)})["status"] == "already_paid"


def test_ui_resubmit_button():
    from streamlit.testing.v1 import AppTest
    appr = tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": 18000, "due_date": D(5)})["approval"]
    tools.resolve_approval(appr["id"], False)
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    btn = next(b for b in at.button if b.key == f"re{appr['id']}")
    btn.click().run()
    assert not at.exception
    assert [a["status"] for a in store.load()["approvals"]] == ["rejected (re-submitted)", "pending"]
    assert "Approvals (1)" in [t.label for t in at.tabs][2]


def test_no_slots_in_the_past():
    from agent import providers
    assert providers.free_slots("dent_smile", store.today() - timedelta(days=1)) == []
    now = store.now().strftime("%H:%M")
    assert all(s > now for s in providers.free_slots("dent_smile", store.today()))
    res = tools.find_best_slot.invoke({"service": "dentist", "earliest_date": D(-2), "latest_date": D(0)})
    assert all(o["date"] == D(0) and o["time"] > now for o in res["top_options"])


def test_rag_finds_late_fee():
    hits = rag.search("late fee electricity bill disconnection")
    assert hits[0]["source"] == "electricity_bill_terms.md"


class ScriptedLLM(BaseChatModel):
    """Fake Gemini: first asks for two tools, then answers."""
    step: int = 0

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def with_structured_output(self, schema, **kw):
        if schema is Intent:
            return RunnableLambda(lambda _: Intent(goal="pay bill", request_type="payment", tasks=[]))
        return RunnableLambda(lambda _: Reflection(goal_met=True, new_preferences=[
            {"name": "preferred_time_of_day", "value": "evening", "reason": "said so"}], note="ok"))

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.step += 1
        if self.step == 1:
            msg = AIMessage(content="", tool_calls=[
                {"name": "get_overview", "args": {}, "id": "c1"},
                {"name": "pay_bill", "args": {"biller": "City Power", "amount_inr": 900, "due_date": D(2)}, "id": "c2"}])
        else:
            msg = AIMessage(content="Paid your City Power bill of ₹900.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_full_graph_loop():
    g = build_graph(ScriptedLLM())
    reply = run_turn(g, "t1", "pay my electricity bill of 900")
    assert "Paid" in reply
    assert store.load()["payments"][0]["amount_inr"] == 900
    assert store.pref("preferred_time_of_day") == "evening"
    kinds = {e["kind"] for e in store.load()["log"]}
    assert {"intent", "reasoning", "action", "reflection", "learning"} <= kinds


def test_past_slots_are_rejected():
    r = tools.schedule_event.invoke({"title": "x", "date_str": D(-1), "start_time": "10:00"})
    assert r["status"] == "error"
    res = tools.find_best_slot.invoke({"service": "plumber", "earliest_date": D(0), "latest_date": D(0)})
    now = store.now().strftime("%H:%M")
    assert all(o["time"] > now for o in res["top_options"])


def _weekday(ds):
    return date.fromisoformat(ds).strftime("%A")


def test_every_date_the_agent_sees_has_the_right_weekday_and_relative_day():
    ov = tools.get_overview.invoke({})
    for e in ov["events"]:
        assert e["date_day"].startswith(_weekday(e["date"]))
    meeting = next(e for e in ov["events"] if e["id"] == "evt_proj01")  # seeded for tomorrow
    assert meeting["date_day"].endswith("(tomorrow)") and "(today)" not in meeting["date_day"]
    assert ov["today_day"].endswith("(today)") and ov["today_day"].startswith(ov["weekday"])
    # calendar and booking tools annotate their results too, without changing what is stored
    r = tools.schedule_event.invoke({"title": "Doctor", "date_str": D(3), "start_time": "18:30", "priority": "high"})
    assert r["requested"]["date_day"] == tools.day_label(D(3)) and r["conflicts_with"][0]["date_day"].startswith(_weekday(D(3)))
    assert "date_day" not in _event("evt_movie1")
    res = tools.find_best_slot.invoke({"service": "dentist", "earliest_date": D(1), "latest_date": D(4)})
    assert all(o["date_day"].startswith(_weekday(o["date"])) for o in res["top_options"])
    rem = tools.set_reminder.invoke({"title": "x", "remind_at": f"{D(2)} 09:00"})
    assert rem["reminder"]["remind_at_day"] == tools.day_label(D(2)) and "(in 2 days)" in rem["reminder"]["remind_at_day"]
    pay = tools.pay_bill.invoke({"biller": "Power", "amount_inr": 500, "due_date": D(1)})
    assert pay["payment"]["due_date_day"].endswith("(tomorrow)") and pay["payment"]["paid_on_day"].endswith("(today)")
    # dates used as keys (weather, holidays) get a "day" entry
    wrapped = tools.with_days({"days": {D(1): {"summary": "Clear"}}, "holidays": {D(2): "Some festival"}})
    assert wrapped["days"][D(1)]["day"].startswith(_weekday(D(1))) and wrapped["holidays"][D(2)]["value"] == "Some festival"
    # every tool goes through the annotation, and both agents get the date table
    assert all(t.func.__wrapped__ for t in tools.ALL_TOOLS)
    from agent.graph import _today
    table = _today()["dates"]
    assert f"{D(1)} = {_weekday(D(1))}" in table and "(tomorrow)" in table


def test_resubmitted_payment_is_not_reported_as_rejected():
    a = tools.pay_bill.invoke({"biller": "Landlord", "amount_inr": 18000, "due_date": D(2)})["approval"]
    tools.resolve_approval(a["id"], False)
    ov = tools.get_overview.invoke({})
    assert [d["decision"] for d in ov["decided_approvals"]] == ["the USER rejected this request"]
    tools.resubmit_approval(a["id"])  # the Re-submit button
    ov = tools.get_overview.invoke({})
    assert ov["decided_approvals"] == []  # the superseded rejection is gone
    assert len(ov["pending_approvals"]) == 1 and "WAITING" in ov["pending_approvals"][0]["note"]
    assert tools.pay_bill.invoke({"biller": "Rent", "amount_inr": 18000, "due_date": D(2)})["status"] == "awaiting_user_approval"
