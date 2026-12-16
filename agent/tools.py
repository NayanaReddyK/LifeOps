"""Tools the LifeOps agent can call (function calling).

Live external APIs: get_weather_forecast, get_public_holidays.
Retrieval (RAG):    search_life_docs.
Simulated actions:  calendar, reminders, bookings, bill payments, follow-up drafts.
Negotiation:        find_best_slot scores options on time, priority and cost.
Memory:             save_preference, get_overview.
"""
from __future__ import annotations

import functools
import random
import re
from copy import deepcopy
from datetime import date, datetime, timedelta

from langchain_core.tools import tool

from . import external, providers, rag, store
from .learning import learn_from_behavior

PRIORITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


# ---------- helpers ----------
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?: \d{2}:\d{2})?$")  # "2026-12-17" or "2026-12-17 09:00"


def day_label(ds: str) -> str | None:
    """'Thursday 17 Dec 2026 (tomorrow)', computed in the user's time zone. The model must never work weekdays out."""
    try:
        d = date.fromisoformat(ds)
    except ValueError:
        return None
    n = (d - store.today()).days
    rel = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(n, f"in {n} days" if n > 0 else f"{-n} days ago")
    return f"{d:%A} {d.day} {d:%b %Y} ({rel})"


def with_days(obj):
    """Copy of a tool result where every date gets its weekday and relative day next to it:
    a value "date": "2026-12-17" gains "date_day": "Thursday 17 Dec 2026 (tomorrow)"; a date used as a key
    (weather, holidays) gets a "day" entry inside its value."""
    if isinstance(obj, list):
        return [with_days(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        key_date = isinstance(k, str) and _DATE.match(k) and day_label(k)
        if key_date and isinstance(v, dict):
            out[k] = {"day": key_date, **with_days(v)}
        elif key_date:
            out[k] = {"day": key_date, "value": with_days(v)}
        else:
            out[k] = with_days(v)
        m = isinstance(v, str) and not str(k).endswith("_day") and _DATE.match(v)
        if m and (label := day_label(m.group(1))):
            out[f"{k}_day"] = label
    return out


def _dated(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return with_days(fn(*args, **kwargs))
    return wrapper


def _to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _from_min(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def _bucket(hhmm: str) -> str:
    h = int(hhmm.split(":")[0])
    return "morning" if h < 12 else "afternoon" if h < 17 else "evening"


def _conflicts(data: dict, day: str, start: str, end: str, ignore_id: str | None = None) -> list[dict]:
    s, e = _to_min(start), _to_min(end)
    return [
        ev for ev in data["events"]
        if ev["date"] == day and ev["id"] != ignore_id and _to_min(ev["start"]) < e and s < _to_min(ev["end"])
    ]


def _free_slot_same_or_next_days(data: dict, day: str, duration: int, ignore_id: str) -> tuple[str, str]:
    d0 = max(date.fromisoformat(day), store.today())
    now = store.now()
    for offset in range(0, 7):
        d = (d0 + timedelta(days=offset)).isoformat()
        earliest = now.hour * 60 + now.minute + 1 if d == now.date().isoformat() else 0
        for start in range(8 * 60, 21 * 60 - duration + 1, 30):
            if start < earliest:
                continue
            st, en = _from_min(start), _from_min(start + duration)
            if not _conflicts(data, d, st, en, ignore_id):
                return d, st
    return day, "08:00"


CONFLICT_TTL = timedelta(minutes=15)  # a recorded clash justifies a move only within the agent turn that hit it


def _overlaps(day: str, start: str, end: str, other: dict) -> bool:
    return day == other["date"] and _to_min(start) < _to_min(other["end"]) and _to_min(other["start"]) < _to_min(end)


def _record_conflict(data: dict, requested: dict, clashes: list[dict]) -> None:
    """Remember that `requested` could not be placed because of `clashes`, so reschedule_event can verify it."""
    log = data.setdefault("conflicts", [])
    log.append({"requested": requested, "event_ids": [c["id"] for c in clashes],
                "at": store.now().isoformat(timespec="seconds")})
    del log[:-50]


def _justifying_conflict(data: dict, ev: dict) -> dict | None:
    """The most recent recorded clash that justifies moving `ev`: still current (ev overlaps the requested slot
    right now), recent, and for a request of strictly higher priority. None if there is no such clash."""
    cutoff = store.now() - CONFLICT_TTL
    rank = PRIORITY_RANK.get(ev["priority"], 2)
    for c in reversed(data.get("conflicts", [])):
        req = c["requested"]
        if (ev["id"] in c["event_ids"] and datetime.fromisoformat(c["at"]) >= cutoff
                and PRIORITY_RANK.get(req["priority"], 2) > rank
                and _overlaps(ev["date"], ev["start"], ev["end"], req)):
            return c
    return None


def _is_past(day: str, hhmm: str, buffer_min: int = 60) -> bool:
    """True if the slot has already started (or starts within the buffer) in the user's time zone."""
    n = store.now()
    if day != n.date().isoformat():
        return day < n.date().isoformat()
    return _to_min(hhmm) < n.hour * 60 + n.minute + buffer_min


def _add_reminder(data: dict, title: str, when: str, channel: str = "push") -> dict:
    r = {"id": store.new_id("rem"), "title": title, "remind_at": when, "channel": channel, "status": "scheduled"}
    data["reminders"].append(r)
    return r


# ---------- tools ----------
@tool
def get_overview(days_ahead: int = 14) -> dict:
    """Get the user's current calendar events, open tasks, reminders, recent payments and bookings, approvals
    (pending and already decided) and learned preferences. Call this first to understand the user's existing
    commitments and what has already been done before acting."""
    data = store.load()
    today = store.today()
    horizon = (today + timedelta(days=days_ahead)).isoformat()
    return {
        "today": today.isoformat(),
        "weekday": today.strftime("%A"),
        "events": sorted([e for e in data["events"] if today.isoformat() <= e["date"] <= horizon], key=lambda e: (e["date"], e["start"])),
        "open_tasks": [t for t in data["tasks"] if t["status"] != "done"],
        "reminders": data["reminders"][-10:],
        "pending_approvals": [
            {**a, "note": "The user re-submitted this after rejecting it earlier. It is now WAITING for approval "
                          "in the Approvals panel; do not call it rejected."} if a.get("resubmitted_from") else a
            for a in data["approvals"] if a["status"] == "pending"],
        # a rejection the user re-submitted is superseded by the pending request above, so it is left out here
        "decided_approvals": [{"kind": a["kind"], "summary": a["summary"], "status": a["status"],
                               "decision": f"the USER {a['status']} this request"}
                              for a in data["approvals"] if a["status"] in ("approved", "rejected")][-10:],
        "recent_payments": data["payments"][-10:],
        "upcoming_bookings": [b for b in data["bookings"] if b["date"] >= today.isoformat()],
        "preferences": {k: v["value"] for k, v in data["preferences"].items()},
    }


@tool
@store.atomic
def add_task(title: str, category: str, due_date: str, priority: str = "medium", estimated_cost_inr: float = 0) -> dict:
    """Record a life task the user is responsible for.
    category: bill | appointment | deadline | renewal | errand | other. due_date: YYYY-MM-DD.
    priority: low | medium | high | critical."""
    data = store.load()
    task = {
        "id": store.new_id("task"), "title": title, "category": category, "due_date": due_date,
        "priority": priority, "estimated_cost_inr": estimated_cost_inr, "status": "open",
        "created": store.now().isoformat(timespec="seconds"),
    }
    data["tasks"].append(task)
    store.save(data)
    store.log("action", f"Added task: {title} (due {due_date}, {priority})", task)
    return {"status": "added", "task": task}


@tool
@store.atomic
def complete_task(task_id: str) -> dict:
    """Mark a task as done."""
    data = store.load()
    for t in data["tasks"]:
        if t["id"] == task_id:
            t["status"] = "done"
            store.save(data)
            store.log("action", f"Completed task {t['title']}")
            return {"status": "done", "task": t}
    return {"status": "not_found"}


@tool
@store.atomic
def schedule_event(title: str, date_str: str, start_time: str, duration_minutes: int = 60,
                   priority: str = "medium", category: str = "personal", task_id: str = "") -> dict:
    """Put an event on the calendar. date_str YYYY-MM-DD, start_time HH:MM (24h).
    Detects time conflicts. If there is a conflict nothing is scheduled and the conflicting events are returned
    with a negotiation hint, so you can either reschedule a lower-priority event or pick another time."""
    if _is_past(date_str, start_time, 0):
        return {"status": "error", "message": f"{date_str} {start_time} is in the past (now {store.now():%Y-%m-%d %H:%M}). Pick a later time."}
    data = store.load()
    end = _from_min(_to_min(start_time) + duration_minutes)
    clashes = _conflicts(data, date_str, start_time, end)
    if clashes:
        new_rank = PRIORITY_RANK.get(priority, 2)
        movable = [c for c in clashes if PRIORITY_RANK.get(c["priority"], 2) < new_rank]
        hint = ("All conflicting events have LOWER priority: you may move them with reschedule_event, then schedule this."
                if len(movable) == len(clashes) else
                "A conflicting event has equal or higher priority: choose a different time for the new event.")
        requested = {"title": title, "date": date_str, "start": start_time, "end": end, "priority": priority}
        _record_conflict(data, requested, clashes)
        store.log("conflict", f"Time conflict for '{title}' on {date_str} {start_time}-{end}", {"clashes": clashes, "hint": hint})
        return {"status": "conflict", "requested": requested, "conflicts_with": clashes, "negotiation_hint": hint}
    ev = {"id": store.new_id("evt"), "title": title, "date": date_str, "start": start_time, "end": end,
          "priority": priority, "category": category, "source": "agent", "task_id": task_id}
    data["events"].append(ev)
    store.save(data)
    store.log("action", f"Scheduled '{title}' on {date_str} {start_time}-{end}", ev)
    return {"status": "scheduled", "event": ev}


@tool
@store.atomic
def reschedule_event(event_id: str, new_date: str = "", new_start_time: str = "", reason: str = "") -> dict:
    """Move an existing calendar event to make room for something more important. Only works right after
    schedule_event or book_appointment reported a time conflict with THIS event for a HIGHER-priority item;
    otherwise the move is refused. If new_date/new_start_time are empty, the nearest free slot is found
    automatically. Give a reason."""
    data = store.load()
    ev = next((e for e in data["events"] if e["id"] == event_id), None)
    if not ev:
        return {"status": "not_found"}
    # Only move for a real, current clash with a higher-priority request (rechecked against the calendar now).
    clash = _justifying_conflict(data, ev)
    if not clash:
        store.log("negotiation", f"Refused to move '{ev['title']}' ({ev['date']} {ev['start']}-{ev['end']}): "
                  "no current clash with a higher-priority request", {"event": ev, "reason_given": reason})
        return {"status": "refused", "event": ev,
                "message": "Not moved: this event does not clash with any higher-priority item you just tried to "
                           "schedule or book. Only move an event after schedule_event or book_appointment reports a "
                           "conflict with it. If the user themself asked to move this event, use move_event instead."}
    duration = _to_min(ev["end"]) - _to_min(ev["start"])
    old = f"{ev['date']} {ev['start']}"
    if not new_date or not new_start_time:
        # without a date, search from the next day so the freed slot stays free for the new event
        start_day = new_date or (date.fromisoformat(ev["date"]) + timedelta(days=1)).isoformat()
        new_date, new_start_time = _free_slot_same_or_next_days(data, start_day, duration, ev["id"])
    new_end = _from_min(_to_min(new_start_time) + duration)
    clashes = _conflicts(data, new_date, new_start_time, new_end, ev["id"])
    if clashes:
        return {"status": "conflict", "conflicts_with": clashes}
    req = clash["requested"]
    if _overlaps(new_date, new_start_time, new_end, req):
        return {"status": "conflict", "message": f"The new time still overlaps '{req['title']}'. Pick another time."}
    ev.update({"date": new_date, "start": new_start_time, "end": new_end})
    store.save(data)
    why = f"{reason} (clashed with higher-priority '{req['title']}' {req['date']} {req['start']}-{req['end']}, {req['priority']})"
    store.log("negotiation", f"Moved '{ev['title']}' from {old} to {new_date} {new_start_time}. Reason: {why}", ev)
    return {"status": "rescheduled", "event": ev, "from": old, "reason": why}


@tool
@store.atomic
def move_event(event_id: str, new_date: str, new_start_time: str = "", user_request: str = "") -> dict:
    """Move one of the user's calendar events because THE USER ASKED to move it ("move my gym to Sunday").
    new_date YYYY-MM-DD; new_start_time HH:MM, or empty to take the first free time that day.
    Put the user's words in user_request. The event keeps its length. The new time must be free: this never
    bumps other events. Do NOT use it to make room for a new booking or event (use reschedule_event for that),
    and never emulate a move by scheduling a copy with schedule_event."""
    data = store.load()
    ev = next((e for e in data["events"] if e["id"] == event_id), None)
    if not ev:
        return {"status": "not_found"}
    # Making room for something the agent wants to place is negotiation, which stays strict.
    if any(ev["id"] in c["event_ids"] and datetime.fromisoformat(c["at"]) >= store.now() - CONFLICT_TTL
           for c in data.get("conflicts", [])):
        return {"status": "refused", "message": "This event is blocking something you just tried to schedule or book. "
                                                "That is negotiation: use reschedule_event, which checks priorities."}
    duration = _to_min(ev["end"]) - _to_min(ev["start"])
    now = store.now()
    if not new_start_time:
        earliest = now.hour * 60 + now.minute + 1 if new_date == now.date().isoformat() else 0
        new_start_time = next((_from_min(m) for m in range(max(6 * 60, earliest), 22 * 60 - duration + 1, 30)
                               if not _conflicts(data, new_date, _from_min(m), _from_min(m + duration), ev["id"])), "")
        if not new_start_time:
            return {"status": "conflict", "message": f"No free {duration}-minute slot on {new_date}."}
    if datetime.fromisoformat(f"{new_date}T{new_start_time}") < now:
        return {"status": "error", "message": "That time is in the past."}
    new_end = _from_min(_to_min(new_start_time) + duration)
    clashes = _conflicts(data, new_date, new_start_time, new_end, ev["id"])
    if clashes:
        return {"status": "conflict", "conflicts_with": clashes,
                "message": "The new time is taken. Ask the user to pick another time; do not move the other event."}
    old = f"{ev['date']} {ev['start']}"
    ev.update({"date": new_date, "start": new_start_time, "end": new_end})
    store.log("action", f"Moved '{ev['title']}' from {old} to {new_date} {new_start_time} at the user's request: "
              f"{user_request or 'user asked'}", ev)
    return {"status": "moved", "event": ev, "from": old}


@tool
@store.atomic
def set_reminder(title: str, remind_at: str, channel: str = "push") -> dict:
    """Schedule a reminder. remind_at is 'YYYY-MM-DD HH:MM'. channel: push | sms | email (simulated delivery)."""
    data = store.load()
    r = _add_reminder(data, title, remind_at, channel)
    store.save(data)
    store.log("action", f"Reminder set: '{title}' at {remind_at} via {channel}", r)
    return {"status": "scheduled", "reminder": r}


@tool
def search_providers(service: str) -> dict:
    """List simulated service providers (dentist, doctor, car service, puc test, plumber, haircut, passport)
    with price in INR, rating and distance."""
    found = providers.find(service)
    store.log("tool", f"Searched providers for '{service}': {len(found)} found")
    return {"service": service, "providers": found, "known_services": providers.services()}


@tool
def find_best_slot(service: str, earliest_date: str, latest_date: str, priority: str = "medium", duration_minutes: int = 60) -> dict:
    """NEGOTIATION ENGINE. Compare every provider and free slot for a service between two dates (YYYY-MM-DD) and rank
    them on time preference, cost vs budget, calendar conflicts, rating, distance, weather and public holidays.
    Returns the top options with a score breakdown so you can explain the trade-off to the user."""
    data = store.load()
    prefs = {k: v["value"] for k, v in data["preferences"].items()}
    budget = float(prefs.get("max_budget_per_booking") or 1500)
    pref_time = prefs.get("preferred_time_of_day", "any")
    city = prefs.get("city", "Bengaluru")
    try:
        weather = external.weather_forecast(city, 16)["days"]
    except Exception:
        weather = {}
    start, end = date.fromisoformat(earliest_date), date.fromisoformat(latest_date)
    holidays = external.public_holidays("IN", start.year)["holidays"]
    if end.year != start.year:
        holidays |= external.public_holidays("IN", end.year)["holidays"]
    new_rank = PRIORITY_RANK.get(priority, 2)

    options = []
    for p in providers.find(service):
        d = start
        while d <= end:
            ds = d.isoformat()
            if ds in holidays:
                d += timedelta(days=1)
                continue
            for slot in providers.free_slots(p["id"], d):
                if _is_past(ds, slot):
                    continue
                slot_end = _from_min(_to_min(slot) + duration_minutes)
                breakdown = {}
                breakdown["time_preference"] = 15 if pref_time == "any" else (25 if _bucket(slot) == pref_time else 0)
                over = p["price"] > budget
                breakdown["cost"] = -40 if over else round(30 * (1 - p["price"] / max(budget, 1)), 1)
                clashes = _conflicts(data, ds, slot, slot_end)
                if any(PRIORITY_RANK.get(c["priority"], 2) >= new_rank for c in clashes):
                    continue  # never displace something at least as important
                breakdown["conflict"] = -15 if clashes else 10
                breakdown["rating"] = round((p["rating"] - 3) * 10, 1)
                breakdown["distance"] = round(-p["distance_km"], 1)
                w = weather.get(ds)
                breakdown["weather"] = -10 if (w and (w["rain_chance_pct"] or 0) >= 60) else 0
                breakdown["urgency"] = round(-(d - start).days * (2 if new_rank >= 3 else 0.5), 1)
                options.append({
                    "provider_id": p["id"], "provider": p["name"], "price_inr": p["price"], "rating": p["rating"],
                    "date": ds, "time": slot, "score": round(sum(breakdown.values()), 1), "breakdown": breakdown,
                    "over_budget": over, "would_move": [c["title"] for c in clashes],
                    "weather": w["summary"] + f", {w['rain_chance_pct']}% rain" if w else "n/a (beyond forecast)",
                })
            d += timedelta(days=1)
    options.sort(key=lambda o: o["score"], reverse=True)
    top = options[:3]
    store.log("negotiation", f"Ranked {len(options)} options for {service}; best: "
              + (f"{top[0]['provider']} {top[0]['date']} {top[0]['time']} (score {top[0]['score']})" if top else "none"),
              {"top_options": top, "preferences_used": {"time": pref_time, "budget": budget}})
    return {"service": service, "options_considered": len(options), "top_options": top,
            "preferences_used": {"preferred_time_of_day": pref_time, "max_budget_per_booking": budget, "city": city}}


@tool
@store.atomic
def book_appointment(provider_id: str, date_str: str, time: str, priority: str = "medium", duration_minutes: int = 60, task_id: str = "") -> dict:
    """Book a slot with a provider (simulated booking API). Adds it to the calendar and sets a reminder automatically.
    If the price is above the user's budget, the booking waits for the user's approval instead."""
    p = providers.get(provider_id)
    if not p:
        return {"status": "error", "message": "unknown provider_id"}
    if _is_past(date_str, time):
        return {"status": "error", "message": f"{date_str} {time} is in the past or too soon. Use find_best_slot for a future slot."}
    if time not in providers.free_slots(provider_id, date.fromisoformat(date_str)):
        return {"status": "unavailable", "message": f"{p['name']} has no free slot at {date_str} {time}"}
    data = store.load()
    budget = float(data["preferences"]["max_budget_per_booking"]["value"])
    if p["price"] > budget:
        appr = {"id": store.new_id("apr"), "kind": "booking", "status": "pending",
                "summary": f"Book {p['name']} on {date_str} {time} for INR {p['price']} (budget INR {budget:.0f})",
                "payload": {"provider_id": provider_id, "date": date_str, "time": time, "priority": priority,
                            "duration_minutes": duration_minutes, "task_id": task_id, "price": p["price"]}}
        data["approvals"].append(appr)
        store.save(data)
        store.log("approval", f"Over budget, asked user to approve: {appr['summary']}", appr)
        return {"status": "awaiting_user_approval", "approval": appr}
    return _confirm_booking(p, date_str, time, priority, duration_minutes, task_id)


@store.atomic
def _confirm_booking(p: dict, date_str: str, time: str, priority: str, duration_minutes: int, task_id: str) -> dict:
    if _is_past(date_str, time, 0):  # e.g. an over-budget booking approved after its slot started
        return {"status": "error", "message": f"{date_str} {time} has already passed. Find a new slot."}
    data = store.load()
    end = _from_min(_to_min(time) + duration_minutes)
    clashes = _conflicts(data, date_str, time, end)
    if clashes:
        requested = {"title": f"{p['service'].title()} - {p['name']}", "date": date_str, "start": time, "end": end,
                     "priority": priority}
        _record_conflict(data, requested, clashes)
        store.log("conflict", f"Booking {requested['title']} on {date_str} {time}-{end} clashes with "
                  + ", ".join(c["title"] for c in clashes), {"clashes": clashes})
        return {"status": "conflict", "requested": requested, "conflicts_with": clashes,
                "negotiation_hint": "Move the lower-priority event with reschedule_event first, or pick another slot."}
    booking = {"id": store.new_id("bk"), "confirmation": f"LO-{random.randint(100000, 999999)}", "provider": p["name"],
               "provider_id": p["id"], "service": p["service"], "date": date_str, "time": time, "price_inr": p["price"],
               "status": "confirmed (simulated)"}
    ev = {"id": store.new_id("evt"), "title": f"{p['service'].title()} - {p['name']}", "date": date_str, "start": time,
          "end": end, "priority": priority, "category": "appointment", "source": "agent", "task_id": task_id}
    data["bookings"].append(booking)
    data["events"].append(ev)
    lead = int(data["preferences"]["reminder_lead_days"]["value"])
    remind_day = max(date.fromisoformat(date_str) - timedelta(days=lead), store.today())
    rem = _add_reminder(data, f"{p['service'].title()} at {p['name']} on {date_str} {time}", f"{remind_day.isoformat()} 09:00")
    for t in data["tasks"]:
        if t["id"] == task_id:
            t["status"] = "scheduled"
    store.save(data)
    store.log("action", f"Booked {p['name']} {date_str} {time} (INR {p['price']}), conf {booking['confirmation']}", booking)
    learn_from_behavior()
    return {"status": "booked", "booking": booking, "calendar_event": ev, "reminder": rem}


@tool
@store.atomic
def pay_bill(biller: str, amount_inr: float, due_date: str, task_id: str = "", resubmit: bool = False) -> dict:
    """Pay a bill (simulated payment gateway). Payments above the user's auto-pay limit are NOT executed:
    they are sent to the user for approval (human-in-the-loop safety). If the user previously REJECTED this
    payment it is not re-sent; set resubmit=true only when the user explicitly asks to pay it after all."""
    data = store.load()
    # Guard against paying (or re-asking about) the same bill twice. Billers get named inconsistently
    # ("Electricity Board" vs "City Power"), so a bill is identified by amount and due date.
    same = lambda rec: float(rec["amount_inr"]) == float(amount_inr) and rec["due_date"] == due_date  # noqa: E731
    paid = next((p for p in data["payments"] if same(p)), None)
    if paid:
        _link_task(data, task_id, amount_inr, due_date)
        return {"status": "already_paid", "payment": paid, "message": "This bill was already paid. Do not pay it again."}
    for a in reversed(data["approvals"]):
        if a["kind"] == "payment" and same(a["payload"]) and a["status"] in ("pending", "rejected"):
            if a["status"] == "pending":
                return {"status": "awaiting_user_approval", "approval": a,
                        "message": "Already waiting in the Approvals panel; no new request created."}
            if resubmit:
                return resubmit_approval(a["id"])
            return {"status": "rejected_by_user", "approval": {k: a[k] for k in ("id", "summary", "status")},
                    "message": "The user REJECTED this payment. It is NOT waiting in the Approvals panel and cannot be "
                               "approved there. Tell the user it was rejected and not paid. If they want it paid after "
                               "all, they can click Re-submit in the Approvals tab or ask you to re-submit it "
                               "(then call pay_bill with resubmit=true)."}
    limit = float(data["preferences"]["auto_pay_limit"]["value"])
    if amount_inr > limit:
        appr = {"id": store.new_id("apr"), "kind": "payment", "status": "pending",
                "summary": f"Pay {biller} INR {amount_inr:.0f} (due {due_date}); above auto-pay limit INR {limit:.0f}",
                "payload": {"biller": biller, "amount_inr": amount_inr, "due_date": due_date, "task_id": task_id}}
        data["approvals"].append(appr)
        store.save(data)
        store.log("approval", f"Payment needs approval: {appr['summary']}", appr)
        return {"status": "awaiting_user_approval", "approval": appr}
    return _execute_payment(biller, amount_inr, due_date, task_id)


def _link_task(data: dict, task_id: str, amount_inr: float, due_date: str) -> None:
    """Mark the task a payment settles as done: by task_id, else by an open bill/renewal with the same cost and due date
    (the agent often calls pay_bill in parallel with add_task, before it knows the task id)."""
    task = next((t for t in data["tasks"] if task_id and t["id"] == task_id), None) or next(
        (t for t in data["tasks"] if t["status"] != "done" and t["category"] in ("bill", "renewal")
         and float(t.get("estimated_cost_inr") or 0) == float(amount_inr) and t["due_date"] == due_date), None)
    if task:
        task["status"] = "done"


@store.atomic
def _execute_payment(biller: str, amount_inr: float, due_date: str, task_id: str) -> dict:
    data = store.load()
    pay = {"id": store.new_id("pay"), "biller": biller, "amount_inr": amount_inr, "due_date": due_date,
           "paid_on": store.today().isoformat(), "reference": f"UPI{random.randint(10**9, 10**10 - 1)}", "status": "paid (simulated)"}
    data["payments"].append(pay)
    _link_task(data, task_id, amount_inr, due_date)
    store.save(data)
    store.log("action", f"Paid {biller} INR {amount_inr:.0f}, ref {pay['reference']}", pay)
    return {"status": "paid", "payment": pay}


@tool
@store.atomic
def draft_follow_up(recipient: str, subject: str, body: str, channel: str = "email") -> dict:
    """Write a follow-up message (to a landlord, insurer, clinic, ...) and place it in the outbox (simulated, not sent)."""
    data = store.load()
    d = {"id": store.new_id("msg"), "to": recipient, "subject": subject, "body": body, "channel": channel,
         "status": "queued in outbox (simulated)", "created": store.now().isoformat(timespec="seconds")}
    data["drafts"].append(d)
    store.save(data)
    store.log("action", f"Follow-up drafted to {recipient}: {subject}", d)
    return {"status": "queued", "message": d}


@tool
def get_weather_forecast(city: str = "") -> dict:
    """LIVE external API (Open-Meteo): daily weather forecast for the next 7 days. Use it before scheduling
    travel-heavy or outdoor errands."""
    city = city or store.pref("city") or "Bengaluru"
    try:
        res = external.weather_forecast(city, 7)
        store.log("tool", f"Live weather fetched for {res['city']}", res)
        return res
    except Exception as e:
        return {"error": f"weather service unavailable: {e}"}


@tool
def get_public_holidays(country_code: str = "IN", year: int = 0) -> dict:
    """LIVE external API (Nager.Date): public holidays for a country and year. Offices and clinics may be closed."""
    res = external.public_holidays(country_code, year or store.today().year)
    store.log("tool", f"Holidays fetched for {res['country']} ({res['source']})")
    return res


@tool
def search_life_docs(query: str) -> dict:
    """RAG: semantic search over the user's personal documents (insurance policies, bill terms, rental lease,
    health records, subscriptions). Use it to find due dates, late fees, grace periods and penalties before deciding."""
    hits = rag.search(query, k=3)
    store.log("rag", f"Searched life documents: '{query}' -> {[h['source'] for h in hits]}", {"hits": hits})
    return {"query": query, "results": hits}


@tool
@store.atomic
def save_preference(name: str, value: str, reason: str) -> dict:
    """Store something learned about the user in long-term memory. Known names: preferred_time_of_day
    (morning|afternoon|evening|any), max_budget_per_booking (INR number), auto_pay_limit (INR number),
    reminder_lead_days (number), city, priority_rule. New names are allowed for other habits."""
    data = store.load()
    if name in ("max_budget_per_booking", "auto_pay_limit", "reminder_lead_days"):
        try:
            value = float(str(value).replace(",", "").replace("INR", "").replace("₹", "").strip())
        except ValueError:
            return {"status": "error", "message": "value must be a number"}
    data["preferences"][name] = {"value": value, "reason": reason, "learned_at": store.now().isoformat(timespec="seconds")}
    store.save(data)
    store.log("learning", f"Learned preference {name} = {value} ({reason})")
    return {"status": "saved", "name": name, "value": value}


ALL_TOOLS = [
    get_overview, add_task, complete_task, schedule_event, reschedule_event, move_event, set_reminder,
    search_providers, find_best_slot, book_appointment, pay_bill, draft_follow_up,
    get_weather_forecast, get_public_holidays, search_life_docs, save_preference,
]
# Every date in every tool result reaches the model with its weekday and relative day (today/tomorrow/...),
# because the model gets weekdays wrong when it works them out itself.
for _t in ALL_TOOLS:
    _t.func = _dated(_t.func)


# ---------- human-in-the-loop resolution (called from the UI) ----------
@store.atomic
def resolve_approval(approval_id: str, approve: bool) -> dict:
    data = store.load()
    appr = next((a for a in data["approvals"] if a["id"] == approval_id), None)
    if not appr or appr["status"] != "pending":
        return {"status": "not_found"}
    appr["status"] = "approved" if approve else "rejected"
    data["feedback"].append({"approval_id": approval_id, "kind": appr["kind"], "approved": approve,
                             "payload": appr["payload"], "at": store.now().isoformat(timespec="seconds")})
    store.save(data)
    store.log("approval", f"User {'APPROVED' if approve else 'REJECTED'}: {appr['summary']}")
    result = {"status": appr["status"]}
    if approve and appr["kind"] == "payment":
        pl = appr["payload"]
        result = _execute_payment(pl["biller"], pl["amount_inr"], pl["due_date"], pl.get("task_id", ""))
    elif approve and appr["kind"] == "booking":
        pl = appr["payload"]
        result = _confirm_booking(providers.get(pl["provider_id"]), pl["date"], pl["time"], pl["priority"],
                                  pl["duration_minutes"], pl.get("task_id", ""))
    learn_from_behavior()
    return result


@store.atomic
def resubmit_approval(approval_id: str) -> dict:
    """Send a REJECTED approval back to the Approvals panel as a new pending request (the rejection stays in history)."""
    data = store.load()
    old = next((a for a in data["approvals"] if a["id"] == approval_id), None)
    if not old or old["status"] != "rejected":
        return {"status": "not_found", "message": "Only rejected requests can be re-submitted."}
    for a in data["approvals"]:
        if a["status"] == "pending" and a["kind"] == old["kind"] and a["payload"] == old["payload"]:
            return {"status": "awaiting_user_approval", "approval": a, "message": "Already re-submitted and waiting."}
    appr = {"id": store.new_id("apr"), "kind": old["kind"], "status": "pending", "summary": old["summary"],
            "payload": deepcopy(old["payload"]), "resubmitted_from": approval_id}
    data["approvals"].append(appr)
    old["status"] = "rejected (re-submitted)"
    store.log("approval", f"Re-submitted for approval: {appr['summary']}", appr)
    return {"status": "awaiting_user_approval", "approval": appr,
            "message": "Re-submitted: it is now waiting in the Approvals panel."}
