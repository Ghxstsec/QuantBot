"""Tests for the pure-Python NYSE calendar and headline sentiment/red-flag scorer."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from quantbot.calendar_us import (
    NY_TZ,
    is_market_open,
    is_trading_day,
    seconds_until_next_check,
)
from quantbot.news_sentiment import score_headlines


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        # Weekends
        (date(2025, 1, 4), False),
        (date(2025, 1, 5), False),
        # Christmas (exact and observed)
        (date(2024, 12, 25), False),
        (date(2025, 12, 25), False),
        (date(2022, 12, 26), False),
        # Thanksgiving (4th Thursday of November)
        (date(2024, 11, 28), False),
        (date(2025, 11, 27), False),
        (date(2026, 11, 26), False),
        # Good Friday
        (date(2025, 4, 18), False),
        (date(2026, 4, 3), False),
        # Juneteenth (NYSE holiday from 2022 onwards)
        (date(2021, 6, 18), True),
        (date(2022, 6, 20), False),
        (date(2023, 6, 19), False),
        (date(2025, 6, 19), False),
        # Normal trading weekdays
        (date(2025, 1, 2), True),
        (date(2025, 4, 17), True),
        (date(2025, 11, 26), True),
    ],
)
def test_nyse_calendar_is_trading_day(day: date, expected: bool) -> None:
    assert is_trading_day(day) is expected


def test_is_market_open_session_boundaries() -> None:
    trading_day = date(2025, 1, 6)  # Monday
    assert is_market_open(datetime(2025, 1, 6, 9, 29, tzinfo=NY_TZ)) is False
    assert is_market_open(datetime(2025, 1, 6, 9, 30, tzinfo=NY_TZ)) is True
    assert is_market_open(datetime(2025, 1, 6, 15, 59, tzinfo=NY_TZ)) is True
    assert is_market_open(datetime(2025, 1, 6, 16, 0, tzinfo=NY_TZ)) is False
    assert is_trading_day(trading_day) is True

    # Holiday at 12:00 ET must be closed
    assert is_market_open(datetime(2025, 4, 18, 12, 0, tzinfo=NY_TZ)) is False


def test_seconds_until_next_check() -> None:
    # Market open -> returns open_poll_seconds
    dt_open = datetime(2025, 1, 6, 11, 0, tzinfo=NY_TZ)
    assert seconds_until_next_check(dt_open, open_poll_seconds=300) == 300
    assert seconds_until_next_check(dt_open, open_poll_seconds=120) == 120

    # 5 minutes before open -> 300 seconds
    dt_pre = datetime(2025, 1, 6, 9, 25, tzinfo=NY_TZ)
    assert seconds_until_next_check(dt_pre) == 300

    # 10 seconds before open -> clamped at 60 seconds
    dt_imminent = datetime(2025, 1, 6, 9, 29, 50, tzinfo=NY_TZ)
    assert seconds_until_next_check(dt_imminent) == 60

    # Weekend -> clamped at 1800 seconds
    dt_weekend = datetime(2025, 1, 4, 12, 0, tzinfo=NY_TZ)
    assert seconds_until_next_check(dt_weekend) == 1800


def test_score_headlines_red_flag_and_positive() -> None:
    severe = score_headlines(
        "AAPL",
        [
            {
                "title": "Company faces SEC investigation and accounting restatement",
                "published": "Mon, 06 Jan 2025 14:00:00 GMT",
                "link": "https://example.com/1",
            }
        ],
    )
    assert severe.symbol == "AAPL"
    assert severe.red_flag is True
    assert severe.score < 0.0
    assert severe.headline_count == 1
    assert len(severe.alerts) == 1

    positive = score_headlines(
        "AAPL",
        [
            {
                "title": "Company beats estimates and raises guidance",
                "published": "Mon, 06 Jan 2025 14:00:00 GMT",
                "link": "https://example.com/2",
            }
        ],
    )
    assert positive.symbol == "AAPL"
    assert positive.red_flag is False
    assert positive.score > 0.0
    assert positive.headline_count == 1
