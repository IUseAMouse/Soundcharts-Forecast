"""Dated events: releases, concerts and promotion, past or planned."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

EventKind = Literal["single", "album", "concert", "promo"]

EVENT_LABELS: dict[str, str] = {
    "single": "Single",
    "album": "Album / EP",
    "concert": "Concert",
    "promo": "Promo / clip",
}


class Event(BaseModel):
    """Something whose date is known in advance."""

    date: date
    kind: EventKind
    label: str = Field(default="", max_length=200)
    source: Literal["soundcharts", "user"] = "user"


def _day(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def events_from_api(albums: list[dict[str, Any]], concerts: list[dict[str, Any]]) -> list[Event]:
    """Convert the API's releases and concerts. Compilations are left out: they reissue old songs."""
    events = []
    for album in albums:
        day, kind = _day(album.get("releaseDate")), album.get("type") or "single"
        if day and kind in ("single", "album"):
            events.append(Event(date=day, kind=kind, label=(album.get("name") or "")[:200], source="soundcharts"))
    for concert in concerts:
        day = _day(concert.get("date") or concert.get("startedAt"))
        if day and concert.get("status") not in ("cancelled", "canceled"):
            events.append(Event(date=day, kind="concert", label=(concert.get("name") or "")[:200], source="soundcharts"))
    return sorted(events, key=lambda event: (event.date, event.kind, event.label))
