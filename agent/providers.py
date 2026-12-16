"""Simulated service providers (the 'booking' side of the world).

A real product would call each provider's booking API. Here every provider
has a price, rating, distance and deterministic free slots, so demos are
repeatable and nothing real gets booked.
"""
from __future__ import annotations

import hashlib
from datetime import date

from . import store

PROVIDERS = [
    {"id": "dent_smile", "name": "SmileCare Dental", "service": "dentist", "price": 1200, "rating": 4.6, "distance_km": 2.1},
    {"id": "dent_bright", "name": "BrightTooth Clinic", "service": "dentist", "price": 800, "rating": 4.1, "distance_km": 5.4},
    {"id": "dent_prime", "name": "Prime Dental Studio", "service": "dentist", "price": 2200, "rating": 4.9, "distance_km": 3.0},
    {"id": "doc_city", "name": "CityCare General Physician", "service": "doctor", "price": 600, "rating": 4.3, "distance_km": 1.5},
    {"id": "doc_apollo", "name": "Wellness Multispeciality", "service": "doctor", "price": 1000, "rating": 4.7, "distance_km": 4.2},
    {"id": "car_speedy", "name": "Speedy Car Service", "service": "car service", "price": 3500, "rating": 4.2, "distance_km": 6.0},
    {"id": "car_auto", "name": "AutoCare Hub", "service": "car service", "price": 2800, "rating": 3.9, "distance_km": 8.5},
    {"id": "puc_center", "name": "Green PUC Testing Centre", "service": "puc test", "price": 120, "rating": 4.0, "distance_km": 2.8},
    {"id": "plumb_fix", "name": "FixIt Plumbing", "service": "plumber", "price": 450, "rating": 4.4, "distance_km": 1.2},
    {"id": "plumb_pro", "name": "ProFlow Plumbers", "service": "plumber", "price": 700, "rating": 4.8, "distance_km": 3.3},
    {"id": "salon_glow", "name": "Glow Salon", "service": "haircut", "price": 400, "rating": 4.5, "distance_km": 1.0},
    {"id": "pass_seva", "name": "Passport Seva Kendra", "service": "passport", "price": 1500, "rating": 4.0, "distance_km": 9.0},
]

ALL_HOURS = ["08:00", "09:00", "10:00", "11:00", "12:00", "14:00", "15:00", "16:00", "17:00", "18:00", "19:00"]


def services() -> list[str]:
    return sorted({p["service"] for p in PROVIDERS})


def find(service: str) -> list[dict]:
    s = service.lower().strip()
    return [p for p in PROVIDERS if s in p["service"] or p["service"] in s]


def get(provider_id: str) -> dict | None:
    return next((p for p in PROVIDERS if p["id"] == provider_id), None)


def free_slots(provider_id: str, day: date) -> list[str]:
    """Deterministic pseudo-random availability. Closed on Sundays. Never offers a slot in the past."""
    now = store.now()  # the user's time zone, not the server's
    if day.weekday() == 6 or day < now.date():
        return []
    out = []
    for h in ALL_HOURS:
        if day == now.date() and h <= now.strftime("%H:%M"):
            continue
        seed = int(hashlib.md5(f"{provider_id}{day.isoformat()}{h}".encode()).hexdigest(), 16)
        if seed % 100 < 55:
            out.append(h)
    return out
