"""Tests for what is given to the models."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.data.events import Event
from src.forecast.features import build_inputs, parse_custom_covariates

TARGET = "spotify_listeners"
LAST = date(2026, 1, 1) + timedelta(days=299)


def test_reads_the_whole_history_by_default(frame):
    """Regression: the context was silently cut to 512 days."""
    n = 3000
    days = [date(2018, 1, 1) + timedelta(days=i) for i in range(n)]
    inputs = build_inputs(pl.DataFrame({"date": days, TARGET: np.arange(n, dtype=float)}), TARGET, 30)
    assert inputs.length == n


def test_context_can_be_shortened(frame):
    inputs = build_inputs(frame, TARGET, 30, context_days=90)
    assert inputs.length == 90 and inputs.origin == LAST and inputs.target[-1] == 1299
    assert inputs.start == LAST - timedelta(days=89)


def test_gaps_are_interpolated_but_counted_as_missing(frame):
    gap = pl.col("date").is_between(date(2026, 2, 1), date(2026, 2, 10))
    holed = frame.with_columns(pl.when(gap).then(None).otherwise(pl.col(TARGET)).alias(TARGET))
    inputs = build_inputs(holed, TARGET, 30)
    assert np.allclose(inputs.target, 1000 + np.arange(300))
    assert inputs.observed[""].sum() == 290


def test_past_covariates_are_aligned_and_filtered(frame):
    inputs = build_inputs(
        frame, TARGET, 30, past_covariates=[TARGET, "instagram_followers", "instagram_posts", "tiktok_followers", "nope"]
    )
    assert list(inputs.past) == ["Followers Instagram"]
    row = inputs.past["Followers Instagram"]
    assert row[7] == 7 and row[8] == 8 and len(row) == inputs.length
    assert np.isnan(row[295:]).all()  # last reading on day 294: the end is not made up
    assert inputs.observed["Followers Instagram"].sum() == 43
    assert len(inputs.notes) == 2  # one constant, one too short


def test_nothing_after_the_origin_is_visible(frame):
    origin = date(2026, 6, 1)
    inputs = build_inputs(frame, TARGET, 30, past_covariates=["instagram_followers"], origin=origin)
    assert inputs.origin == origin
    assert inputs.target[-1] == 1000 + (origin - date(2026, 1, 1)).days
    assert all(len(row) == inputs.length for row in inputs.past.values())


def test_events_cover_the_horizon(frame):
    events = [
        Event(date=LAST - timedelta(days=100), kind="single"),
        Event(date=LAST + timedelta(days=10), kind="single"),
        Event(date=LAST + timedelta(days=500), kind="single"),  # beyond the horizon
    ]
    inputs = build_inputs(frame, TARGET, 30, events=events)
    single = inputs.known["Calendrier : Single"]
    assert len(single) == 330
    assert np.flatnonzero(single).tolist() == [199, 309]
    window = inputs.known["28 jours après une sortie"]
    assert np.flatnonzero(window).tolist() == [*range(199, 227), *range(309, 330)]


def test_a_release_before_the_context_still_opens_its_window(frame):
    inputs = build_inputs(frame, TARGET, 5, events=[Event(date=date(2025, 12, 25), kind="album")])
    assert np.flatnonzero(inputs.known["28 jours après une sortie"]).tolist() == list(range(21))


def test_an_event_without_precedent_is_explained(frame):
    inputs = build_inputs(frame, TARGET, 30, events=[Event(date=LAST + timedelta(days=3), kind="concert")])
    assert inputs.known == {}
    assert "Concert" in inputs.notes[0]


def test_too_little_history(frame):
    with pytest.raises(ValueError, match="trop court"):
        build_inputs(frame.head(10), TARGET, 30)
    with pytest.raises(ValueError, match="Aucune donnée"):
        build_inputs(frame, "unknown", 30)


class TestCustomCsv:
    def test_french_excel_file(self):
        content = "Date;Budget pub\n31/01/2027;1 234,5\n01/02/2027;\n".encode("cp1252")
        df = parse_custom_covariates(content)
        assert df["date"].to_list() == [date(2027, 1, 31), date(2027, 2, 1)]
        assert df["Budget pub"].to_list() == [1234.5, None]

    def test_iso_file_with_byte_order_mark(self):
        df = parse_custom_covariates("\ufeffdate,a,b\n2027-01-02,1,2\n2027-01-01,3,4\n".encode())
        assert df["a"].to_list() == [3, 1]

    @pytest.mark.parametrize(
        "content, message",
        [
            (b"", "illisible"),
            (b"day,a\n2027-01-01,1", "colonne . date"),
            (b"date\n2027-01-01", "au moins une colonne"),
            (b"date,a\nhier,1", "Date illisible"),
            (b"date,a\n2027-01-01,beaucoup", "non num"),
            (b"date,a\n2027-01-01,nan", "non num"),
            (b"date,a\n2027-01-01,1\n2027-01-01,2", "plusieurs lignes"),
            (b"date,a\n", "aucune ligne"),
            (b"\x00\xff\xfe,;\n1", "."),
        ],
    )
    def test_problems_are_explained(self, content, message):
        with pytest.raises(ValueError, match=message):
            parse_custom_covariates(content)

    def covariate(self, first, last):
        days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
        return pl.DataFrame({"date": days, "pub": np.arange(len(days), dtype=float)})

    def test_known_in_advance_when_the_horizon_is_complete(self, frame):
        inputs = build_inputs(frame, TARGET, 30, custom=self.covariate(date(2026, 3, 1), LAST + timedelta(days=30)))
        assert list(inputs.known) == ["CSV : pub"] and inputs.notes == []

    def test_past_only_when_the_horizon_is_incomplete(self, frame):
        inputs = build_inputs(frame, TARGET, 30, custom=self.covariate(date(2026, 3, 1), LAST + timedelta(days=12)))
        assert list(inputs.past) == ["CSV : pub"] and "18 jours" in inputs.notes[0]

    def test_ignored_without_a_past(self, frame):
        inputs = build_inputs(frame, TARGET, 30, custom=self.covariate(LAST, LAST + timedelta(days=30)))
        assert not inputs.known and not inputs.past and "ignoré" in inputs.notes[0]
