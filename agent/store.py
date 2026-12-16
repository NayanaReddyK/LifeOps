"""Persistent state for LifeOps Agent.

Everything the agent "owns" lives in one JSON file: calendar, tasks, reminders,
bookings, payments, drafts, pending approvals, learned preferences and an
action log. This is the agent's long-term memory. Short-term memory is the
chat history kept by LangGraph.
"""
from __future__ import annotations

import functools
import json
import os
import threading
import uuid
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

DATA_DIR = Path(os.getenv("LIFEOPS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
STORE_PATH = DATA_DIR / "lifeops_store.json"
_LOCK = threading.RLock()
_TX = threading.local()  # the dict of this thread's open transaction, if any
# Servers (e.g. Streamlit Cloud) run in UTC, so "today" and "now" use the user's time zone.
TZ = ZoneInfo(os.getenv("LIFEOPS_TZ", "Asia/Kolkata"))


def now() -> datetime:
    return datetime.now(TZ).replace(tzinfo=None)


def today() -> date:
    return now().date()


DEFAULT_PREFERENCES = {
    "preferred_time_of_day": {"value": "any", "reason": "default", "learned_at": None},
    "max_budget_per_booking": {"value": 1500, "reason": "default (INR)", "learned_at": None},
    "auto_pay_limit": {"value": 2000, "reason": "default: payments above this need your approval", "learned_at": None},
    "reminder_lead_days": {"value": 2, "reason": "default", "learned_at": None},
    "city": {"value": "Bengaluru", "reason": "default", "learned_at": None},
    "priority_rule": {"value": "deadlines and health first, then money, then errands", "reason": "default", "learned_at": None},
}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:6]}"


def _seed() -> dict:
    """Sample week so conflicts can be demonstrated on any day."""
    t0 = today()

    def d(n: int) -> str:
        return (t0 + timedelta(days=n)).isoformat()

    events = [
        {"id": "evt_exam01", "title": "Agentic AI exam", "date": d(2), "start": "10:00", "end": "13:00", "priority": "high", "category": "academic", "source": "seed"},
        {"id": "evt_proj01", "title": "Team project meeting", "date": d(1), "start": "16:00", "end": "17:00", "priority": "medium", "category": "academic", "source": "seed"},
        {"id": "evt_gym001", "title": "Gym session", "date": d(3), "start": "07:00", "end": "08:00", "priority": "low", "category": "personal", "source": "seed"},
        {"id": "evt_movie1", "title": "Movie with friends", "date": d(3), "start": "18:00", "end": "21:00", "priority": "low", "category": "personal", "source": "seed"},
    ]
    return {
        "events": events,
        "tasks": [],
        "reminders": [],
        "bookings": [],
        "payments": [],
        "drafts": [],
        "approvals": [],
        "preferences": deepcopy(DEFAULT_PREFERENCES),
        "feedback": [],
        "log": [],
        "created_at": now().isoformat(timespec="seconds"),
    }


def _read() -> dict:
    if not STORE_PATH.exists():
        data = _seed()
        _write(data)
        return data
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def _write(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STORE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(STORE_PATH)


@contextmanager
def transaction():
    """Atomic read-modify-write of the store.

    LangGraph's ToolNode runs parallel tool calls in separate threads, so a plain
    load() ... save() can lose another thread's write. Inside a transaction the
    lock is held throughout; nested load()/save()/log()/transaction() calls on the
    same thread share the same dict, and it is written once when the outermost
    transaction exits without an exception.
    """
    with _LOCK:
        active = getattr(_TX, "data", None)
        if active is not None:
            yield active
            return
        data = _read()
        _TX.data = data
        try:
            yield data
            _write(data)
        finally:
            _TX.data = None


def atomic(fn):
    """Run fn inside one store transaction (see transaction())."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with transaction():
            return fn(*args, **kwargs)
    return wrapper


def load() -> dict:
    with _LOCK:
        active = getattr(_TX, "data", None)
        return active if active is not None else _read()


def save(data: dict) -> None:
    with _LOCK:
        active = getattr(_TX, "data", None)
        if active is None:
            _write(data)
        elif data is not active:  # replacing the whole store inside a transaction (e.g. reset)
            active.clear()
            active.update(data)


def reset() -> dict:
    data = _seed()
    save(data)
    return data


def log(kind: str, message: str, detail: dict | None = None) -> None:
    """Append to the agent's reasoning / action log (explainability)."""
    with transaction() as data:
        data["log"].append({
            "time": now().strftime("%H:%M:%S"),
            "kind": kind,
            "message": message,
            "detail": detail or {},
        })
        del data["log"][:-300]


def pref(name: str):
    return load()["preferences"].get(name, {}).get("value")
