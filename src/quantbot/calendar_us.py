"""Pure-Python NYSE trading calendar (2015-2035) in America/New_York."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
MARKET_OPEN_TIME = time(9, 30)
MARKET_CLOSE_TIME = time(16, 0)

MIN_CALENDAR_YEAR = 2015
MAX_CALENDAR_YEAR = 2035


def _observed_holiday(d: date) -> date:
    """Shift weekend holiday to Friday (if Saturday) or Monday (if Sunday)."""
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-indexed) of weekday (Mon=0..Sun=6) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (Mon=0..Sun=6) in month."""
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=32)
def nyse_holidays(year: int) -> frozenset[date]:
    """Return the set of NYSE market holiday dates for a given year."""
    holidays: set[date] = set()

    # New Year's Day: observed on Monday if Sunday; per NYSE Rule 7.2,
    # when Jan 1 falls on Saturday, Friday Dec 31 remains a trading day.
    jan1 = date(year, 1, 1)
    if jan1.weekday() == 6:
        holidays.add(date(year, 1, 2))
    elif jan1.weekday() < 5:
        holidays.add(jan1)

    # Martin Luther King Jr. Day: 3rd Monday in January
    holidays.add(_nth_weekday(year, 1, 0, 3))

    # Presidents' Day (Washington's Birthday): 3rd Monday in February
    holidays.add(_nth_weekday(year, 2, 0, 3))

    # Good Friday: 2 days before Easter Sunday
    holidays.add(_easter_sunday(year) - timedelta(days=2))

    # Memorial Day: last Monday in May
    holidays.add(_last_weekday(year, 5, 0))

    # Juneteenth National Independence Day (observed by NYSE starting 2022)
    if year >= 2022:
        holidays.add(_observed_holiday(date(year, 6, 19)))

    # Independence Day (observed)
    holidays.add(_observed_holiday(date(year, 7, 4)))

    # Labor Day: 1st Monday in September
    holidays.add(_nth_weekday(year, 9, 0, 1))

    # Thanksgiving Day: 4th Thursday in November
    holidays.add(_nth_weekday(year, 11, 3, 4))

    # Christmas Day (observed)
    holidays.add(_observed_holiday(date(year, 12, 25)))

    return frozenset(holidays)


def _to_ny(now: datetime | None) -> datetime:
    if now is None:
        return ny_now()
    if now.tzinfo is None:
        return now.replace(tzinfo=NY_TZ)
    return now.astimezone(NY_TZ)


def ny_now() -> datetime:
    """Return current timezone-aware datetime in America/New_York."""
    return datetime.now(NY_TZ)


def is_trading_day(d: date) -> bool:
    """Return True if date d is an NYSE regular trading day (Mon-Fri, non-holiday)."""
    if isinstance(d, datetime):
        d = d.date()
    if d.weekday() >= 5:
        return False
    return d not in nyse_holidays(d.year)


def is_market_open(now: datetime | None = None) -> bool:
    """Return True if NYSE regular session (09:30 <= t < 16:00 ET) is currently open."""
    dt = _to_ny(now)
    if not is_trading_day(dt.date()):
        return False
    t = dt.time()
    return MARKET_OPEN_TIME <= t < MARKET_CLOSE_TIME


def next_market_open(now: datetime | None = None) -> datetime:
    """Return the next NYSE regular market open timestamp (09:30 ET)."""
    dt = _to_ny(now)
    candidate = dt.date()
    if is_trading_day(candidate) and dt.time() < MARKET_OPEN_TIME:
        return datetime.combine(candidate, MARKET_OPEN_TIME, tzinfo=NY_TZ)
    candidate += timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return datetime.combine(candidate, MARKET_OPEN_TIME, tzinfo=NY_TZ)


def last_trading_day(d: date | None = None) -> date:
    """Return the most recent completed (or specified) NYSE trading day."""
    if d is None:
        now = ny_now()
        cur = now.date()
        if is_trading_day(cur) and now.time() < MARKET_CLOSE_TIME:
            cur -= timedelta(days=1)
    else:
        cur = d.date() if isinstance(d, datetime) else d

    while not is_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def seconds_until_next_check(
    now: datetime | None = None,
    open_poll_seconds: int = 300,
) -> int:
    """Return polling interval: open_poll_seconds when open, else clamped [60, 1800]."""
    dt = _to_ny(now)
    if is_market_open(dt):
        return int(open_poll_seconds)
    seconds_to_open = int((next_market_open(dt) - dt).total_seconds())
    return min(1800, max(60, seconds_to_open))
