"""Continuous preference learning from behaviour (not only from what the user says).

* Bookings: if the last 2 confirmed bookings fall in the same part of the day,
  that becomes the preferred time of day.
* Approvals: if the user approves over-budget bookings twice, the budget is
  raised to the highest approved price; if they reject one, the budget is kept
  and marked as firm.
* Payments: two approved payments above the auto-pay limit raise the limit.
"""
from __future__ import annotations

from datetime import datetime

from . import store


def _bucket(hhmm: str) -> str:
    h = int(hhmm.split(":")[0])
    return "morning" if h < 12 else "afternoon" if h < 17 else "evening"


def _set(data: dict, name: str, value, reason: str) -> bool:
    cur = data["preferences"].get(name, {})
    if cur.get("value") == value:
        return False
    data["preferences"][name] = {"value": value, "reason": reason, "learned_at": store.now().isoformat(timespec="seconds")}
    return True


@store.atomic
def learn_from_behavior() -> list[str]:
    data = store.load()
    learned = []

    recent = data["bookings"][-2:]
    if len(recent) == 2:
        b1, b2 = _bucket(recent[0]["time"]), _bucket(recent[1]["time"])
        if b1 == b2 and _set(data, "preferred_time_of_day", b1, f"your last 2 bookings were both in the {b1}"):
            learned.append(f"preferred_time_of_day = {b1}")

    fb = data["feedback"]
    approved_bookings = [f for f in fb if f["kind"] == "booking" and f["approved"]]
    rejected_bookings = [f for f in fb if f["kind"] == "booking" and not f["approved"]]
    firm = "you rejected an over-budget booking, so the budget is firm"
    if rejected_bookings and fb[-1] in rejected_bookings:
        bp = data["preferences"]["max_budget_per_booking"]
        if bp.get("reason") != firm:
            bp.update({"reason": firm, "learned_at": store.now().isoformat(timespec="seconds")})
            learned.append(f"max_budget_per_booking {bp['value']} is firm")
    elif len(approved_bookings) >= 2:
        top = max(f["payload"]["price"] for f in approved_bookings[-2:])
        if top > float(data["preferences"]["max_budget_per_booking"]["value"]) and _set(
                data, "max_budget_per_booking", top, "you approved 2 bookings above your old budget"):
            learned.append(f"max_budget_per_booking = {top}")

    approved_pay = [f for f in fb if f["kind"] == "payment" and f["approved"]]
    if len(approved_pay) >= 2:
        top = max(f["payload"]["amount_inr"] for f in approved_pay[-2:])
        if top > float(data["preferences"]["auto_pay_limit"]["value"]) and _set(
                data, "auto_pay_limit", top, "you approved 2 payments above the old auto-pay limit"):
            learned.append(f"auto_pay_limit = {top}")

    if learned:
        store.save(data)
        for item in learned:
            store.log("learning", f"Learned from your behaviour: {item}")
    return learned
