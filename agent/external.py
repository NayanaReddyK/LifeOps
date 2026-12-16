"""Real external API integrations (no API key needed).

* Open-Meteo forecast + geocoding: https://open-meteo.com
* Nager.Date public holidays:     https://date.nager.at
"""
from __future__ import annotations

from datetime import date

import requests

TIMEOUT = 8

CITY_COORDS = {  # fallback if the geocoding call fails
    "bengaluru": (12.97, 77.59), "bangalore": (12.97, 77.59), "mumbai": (19.08, 72.88),
    "delhi": (28.61, 77.21), "new delhi": (28.61, 77.21), "chennai": (13.08, 80.27),
    "hyderabad": (17.39, 78.49), "pune": (18.52, 73.86), "kolkata": (22.57, 88.36),
}

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}

# India is not covered by Nager.Date, so fixed-date national holidays are used as a fallback.
INDIA_FIXED_HOLIDAYS = {"01-26": "Republic Day", "08-15": "Independence Day", "10-02": "Gandhi Jayanti", "12-25": "Christmas"}


def geocode(city: str) -> tuple[float, float, str]:
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1}, timeout=TIMEOUT,
        )
        r.raise_for_status()
        res = r.json().get("results") or []
        if res:
            return res[0]["latitude"], res[0]["longitude"], res[0]["name"]
    except requests.RequestException:
        pass
    lat, lon = CITY_COORDS.get(city.lower().strip(), CITY_COORDS["bengaluru"])
    return lat, lon, city


def weather_forecast(city: str, days: int = 7) -> dict:
    """Daily forecast for the next `days` days, keyed by ISO date."""
    lat, lon, name = geocode(city)
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": min(max(days, 1), 16),
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    daily = r.json()["daily"]
    out = {}
    for i, day in enumerate(daily["time"]):
        code = daily["weather_code"][i]
        out[day] = {
            "summary": WEATHER_CODES.get(code, f"code {code}"),
            "max_c": daily["temperature_2m_max"][i],
            "min_c": daily["temperature_2m_min"][i],
            "rain_chance_pct": daily["precipitation_probability_max"][i],
        }
    return {"city": name, "source": "open-meteo.com (live)", "days": out}


def public_holidays(country_code: str = "IN", year: int | None = None) -> dict:
    year = year or date.today().year
    try:
        r = requests.get(f"https://date.nager.at/api/v3/PublicHolidays/{year}/{country_code.upper()}", timeout=TIMEOUT)
        if r.status_code == 200 and r.text.strip():
            return {
                "country": country_code.upper(), "source": "date.nager.at (live)",
                "holidays": {h["date"]: h["localName"] for h in r.json()},
            }
    except requests.RequestException:
        pass
    if country_code.upper() == "IN":
        return {
            "country": "IN", "source": "built-in fixed national holidays (India is not covered by Nager.Date)",
            "holidays": {f"{year}-{k}": v for k, v in INDIA_FIXED_HOLIDAYS.items()},
        }
    return {"country": country_code.upper(), "source": "unavailable", "holidays": {}}
