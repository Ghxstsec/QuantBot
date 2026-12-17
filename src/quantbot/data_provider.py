"""Yahoo Finance OHLCV/quote provider with SQLite WAL caching and zero-ETF guards."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from quantbot.calendar_us import NY_TZ, last_trading_day, ny_now
from quantbot.config import (
    BENCHMARK_SYMBOL,
    UNIVERSE_STOCKS,
    StrategyConfig,
    assert_tradable_equity,
)
from quantbot.models import NonEquityInstrumentError, Quote, UniverseStock

_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_CHART_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
_OHLCV_COLUMNS = ["open", "high", "low", "close", "raw_close", "volume"]
_MIN_CACHED_ROWS = 252
_MIN_UNIVERSE_PANELS = 35


class YahooDataProvider:
    """Thread-safe Yahoo Finance market data client backed by SQLite WAL cache."""

    def __init__(
        self,
        cache_db_path: Path | None = None,
        min_request_interval: float = 0.12,
    ) -> None:
        self.cache_db_path = (
            Path(cache_db_path)
            if cache_db_path is not None
            else StrategyConfig().cache_db_path
        )
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_request_interval = max(0.0, float(min_request_interval))

        self._http_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._local = threading.local()
        self._last_request_ts = 0.0
        self.session = self._build_session()
        self._init_db()

    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": _USER_AGENT,
                "Accept": "application/json,text/plain,*/*",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        return session

    def _get_session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._build_session()
            self._local.session = session
        return session

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cache_db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._db_lock, self._connect_db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_daily (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    raw_close REAL NOT NULL,
                    volume REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS instrument_meta (
                    symbol TEXT PRIMARY KEY,
                    instrument_type TEXT NOT NULL,
                    last_synced TEXT NOT NULL,
                    last_bar_date TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _throttle(self) -> None:
        if self.min_request_interval <= 0:
            return
        with self._http_lock:
            now = time.monotonic()
            wait = self.min_request_interval - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()

    def _request_json(
        self,
        url: str,
        params: dict[str, str],
        max_retries: int = 3,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        session = self._get_session()
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            self._throttle()
            target_url = url.replace(
                _CHART_HOSTS[0],
                _CHART_HOSTS[attempt % len(_CHART_HOSTS)],
            )
            try:
                resp = session.get(target_url, params=params, timeout=timeout)
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    last_exc = requests.HTTPError(
                        f"HTTP {resp.status_code} for {target_url}", response=resp
                    )
                    if attempt < max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.isdigit()
                            else 0.6 * (2**attempt)
                        )
                        time.sleep(min(delay, 10.0))
                        continue
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(0.6 * (2**attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _load_cached_history(
        self,
        symbol: str,
        allow_index: bool = False,
    ) -> pd.DataFrame | None:
        target_date = str(last_trading_day())
        with self._db_lock, self._connect_db() as conn:
            meta_row = conn.execute(
                "SELECT instrument_type, last_bar_date FROM instrument_meta WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if meta_row is None:
                return None

            inst_type, last_bar_date = meta_row
            if not allow_index:
                assert_tradable_equity(symbol, inst_type)
            if not last_bar_date or last_bar_date < target_date:
                return None

            rows = conn.execute(
                """
                SELECT date, open, high, low, close, raw_close, volume
                FROM ohlcv_daily
                WHERE symbol = ?
                ORDER BY date ASC
                """,
                (symbol,),
            ).fetchall()

        if len(rows) < _MIN_CACHED_ROWS:
            return None

        df = pd.DataFrame(rows, columns=["date", *_OHLCV_COLUMNS])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df.index.name = "date"
        for col in _OHLCV_COLUMNS:
            df[col] = df[col].astype(float)
        return df

    def _save_cached_history(
        self,
        symbol: str,
        df: pd.DataFrame,
        instrument_type: str,
    ) -> None:
        if df.empty:
            return
        now_iso = ny_now().isoformat()
        last_bar_date = df.index.max().strftime("%Y-%m-%d")
        records = [
            (
                symbol,
                idx.strftime("%Y-%m-%d"),
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.raw_close),
                float(row.volume),
                now_iso,
            )
            for idx, row in df.iterrows()
        ]
        with self._db_lock, self._connect_db() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv_daily (
                    symbol, date, open, high, low, close, raw_close, volume, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    raw_close = excluded.raw_close,
                    volume = excluded.volume,
                    updated_at = excluded.updated_at
                """,
                records,
            )
            conn.execute(
                """
                INSERT INTO instrument_meta (symbol, instrument_type, last_synced, last_bar_date)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    instrument_type = excluded.instrument_type,
                    last_synced = excluded.last_synced,
                    last_bar_date = excluded.last_bar_date
                """,
                (symbol, instrument_type, now_iso, last_bar_date),
            )
            conn.commit()

    @staticmethod
    def _parse_chart_history(
        symbol: str,
        payload: dict[str, Any],
        allow_index: bool = False,
    ) -> tuple[pd.DataFrame, str]:
        chart = payload.get("chart") or {}
        if chart.get("error"):
            raise ValueError(f"Yahoo chart error for {symbol}: {chart['error']}")
        results = chart.get("result") or []
        if not results:
            raise ValueError(f"Empty Yahoo chart result for {symbol}")

        result = results[0]
        meta = result.get("meta") or {}
        instrument_type = str(meta.get("instrumentType") or "").strip().upper()
        if not allow_index:
            assert_tradable_equity(symbol, instrument_type or None)
            if not instrument_type:
                raise NonEquityInstrumentError(
                    f"Instrument '{symbol}' missing instrumentType; only 'EQUITY' is permitted."
                )
        elif instrument_type not in {"INDEX", "EQUITY"}:
            raise NonEquityInstrumentError(
                f"Benchmark '{symbol}' has disallowed instrumentType='{instrument_type}'."
            )

        timestamps = result.get("timestamp") or []
        if not timestamps:
            raise ValueError(f"No timestamps returned for {symbol}")

        indicators = result.get("indicators") or {}
        quotes = indicators.get("quote") or []
        if not quotes:
            raise ValueError(f"No OHLCV quote series returned for {symbol}")
        quote = quotes[0]

        raw_open = quote.get("open") or []
        raw_high = quote.get("high") or []
        raw_low = quote.get("low") or []
        raw_close = quote.get("close") or []
        volume = quote.get("volume") or []

        adj_blocks = indicators.get("adjclose") or []
        if (
            adj_blocks
            and isinstance(adj_blocks[0], dict)
            and adj_blocks[0].get("adjclose") is not None
        ):
            adjclose = adj_blocks[0]["adjclose"]
        else:
            adjclose = raw_close

        n = len(timestamps)
        if any(
            len(series) < n
            for series in (raw_open, raw_high, raw_low, raw_close, adjclose, volume)
        ):
            min_len = min(
                n,
                len(raw_open),
                len(raw_high),
                len(raw_low),
                len(raw_close),
                len(adjclose),
                len(volume),
            )
            timestamps = timestamps[:min_len]
            raw_open = raw_open[:min_len]
            raw_high = raw_high[:min_len]
            raw_low = raw_low[:min_len]
            raw_close = raw_close[:min_len]
            adjclose = adjclose[:min_len]
            volume = volume[:min_len]

        date_strings = [
            datetime.fromtimestamp(int(ts), tz=timezone.utc)
            .astimezone(NY_TZ)
            .strftime("%Y-%m-%d")
            for ts in timestamps
        ]

        raw_open_arr = pd.to_numeric(pd.Series(raw_open), errors="coerce").to_numpy(dtype=float)
        raw_high_arr = pd.to_numeric(pd.Series(raw_high), errors="coerce").to_numpy(dtype=float)
        raw_low_arr = pd.to_numeric(pd.Series(raw_low), errors="coerce").to_numpy(dtype=float)
        raw_close_arr = pd.to_numeric(pd.Series(raw_close), errors="coerce").to_numpy(dtype=float)
        adj_close_arr = pd.to_numeric(pd.Series(adjclose), errors="coerce").to_numpy(dtype=float)
        vol_arr = (
            pd.to_numeric(pd.Series(volume), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            adj_factor = np.where(raw_close_arr > 0.0, adj_close_arr / raw_close_arr, np.nan)

        df = pd.DataFrame(
            {
                "open": raw_open_arr * adj_factor,
                "high": raw_high_arr * adj_factor,
                "low": raw_low_arr * adj_factor,
                "close": adj_close_arr,
                "raw_close": raw_close_arr,
                "volume": vol_arr,
            },
            index=pd.DatetimeIndex(pd.to_datetime(date_strings), name="date"),
        )
        df = df.dropna(subset=["open", "high", "low", "close", "raw_close"])
        df = df[(df["close"] > 0.0) & (df["raw_close"] > 0.0)]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.index.name = "date"
        if df.empty:
            raise ValueError(f"All OHLCV rows invalid/empty for {symbol}")
        return df[_OHLCV_COLUMNS], instrument_type

    def _fetch_chart_history(
        self,
        symbol: str,
        range_str: str = "10y",
        force_refresh: bool = False,
        allow_index: bool = False,
    ) -> pd.DataFrame:
        norm = symbol.strip().upper()
        if not allow_index:
            assert_tradable_equity(norm)
        elif norm != BENCHMARK_SYMBOL and not norm.startswith("^"):
            assert_tradable_equity(norm)

        if not force_refresh:
            cached = self._load_cached_history(norm, allow_index=allow_index)
            if cached is not None:
                return cached

        payload = self._request_json(
            _CHART_URL.format(symbol=norm),
            params={"range": range_str, "interval": "1d"},
        )
        df, inst_type = self._parse_chart_history(norm, payload, allow_index=allow_index)
        self._save_cached_history(norm, df, inst_type)
        return df

    def fetch_equity_history(
        self,
        symbol: str,
        range_str: str = "10y",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch daily adjusted OHLCV history for a single tradable equity."""
        return self._fetch_chart_history(
            symbol=symbol,
            range_str=range_str,
            force_refresh=force_refresh,
            allow_index=False,
        )

    def fetch_benchmark_history(
        self,
        symbol: str = BENCHMARK_SYMBOL,
        range_str: str = "10y",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch read-only daily history for a benchmark index (never tradable)."""
        return self._fetch_chart_history(
            symbol=symbol,
            range_str=range_str,
            force_refresh=force_refresh,
            allow_index=True,
        )

    def fetch_universe_panel(
        self,
        stocks: list[UniverseStock] | tuple[UniverseStock, ...] = UNIVERSE_STOCKS,
        range_str: str = "10y",
        max_workers: int = 4,
        force_refresh: bool = False,
    ) -> tuple[dict[str, pd.DataFrame], list[str]]:
        """Fetch daily history for the stock universe; return (panel, skipped)."""
        panel: dict[str, pd.DataFrame] = {}
        failed_for_retry: list[UniverseStock] = []
        skipped: list[str] = []

        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(
                        self.fetch_equity_history,
                        stock.symbol,
                        range_str,
                        force_refresh,
                    ): stock
                    for stock in stocks
                }
                for future in as_completed(future_map):
                    stock = future_map[future]
                    try:
                        df = future.result()
                        if len(df) >= _MIN_CACHED_ROWS:
                            panel[stock.symbol] = df
                        else:
                            skipped.append(stock.symbol)
                    except NonEquityInstrumentError:
                        raise
                    except Exception:
                        failed_for_retry.append(stock)
        else:
            failed_for_retry = list(stocks)

        for stock in failed_for_retry:
            try:
                df = self.fetch_equity_history(
                    stock.symbol,
                    range_str=range_str,
                    force_refresh=force_refresh,
                )
                if len(df) >= _MIN_CACHED_ROWS:
                    panel[stock.symbol] = df
                else:
                    skipped.append(stock.symbol)
            except NonEquityInstrumentError:
                raise
            except Exception:
                skipped.append(stock.symbol)

        ordered_panel = {
            stock.symbol: panel[stock.symbol]
            for stock in stocks
            if stock.symbol in panel
        }
        if len(ordered_panel) < _MIN_UNIVERSE_PANELS:
            raise RuntimeError(
                f"Insufficient universe history: only {len(ordered_panel)} stocks loaded "
                f"(minimum {_MIN_UNIVERSE_PANELS} required; skipped={skipped})."
            )
        return ordered_panel, skipped

    def _extract_quote_from_chart(
        self,
        symbol: str,
        payload: dict[str, Any],
    ) -> Quote | None:
        chart = payload.get("chart") or {}
        results = chart.get("result") or []
        if not results:
            return None

        result = results[0]
        meta = result.get("meta") or {}
        inst_type = meta.get("instrumentType")
        assert_tradable_equity(symbol, str(inst_type) if inst_type is not None else None)
        if not inst_type:
            raise NonEquityInstrumentError(
                f"Instrument '{symbol}' missing instrumentType; only 'EQUITY' is permitted."
            )
        inst_norm = str(inst_type).strip().upper()

        timestamps = result.get("timestamp") or []
        indicators = result.get("indicators") or {}
        quotes = indicators.get("quote") or []
        if quotes and timestamps:
            quote_block = quotes[0]
            closes = quote_block.get("close") or []
            volumes = quote_block.get("volume") or []
            for idx in range(min(len(timestamps), len(closes)) - 1, -1, -1):
                px = closes[idx]
                if px is not None and np.isfinite(px) and float(px) > 0.0:
                    vol = (
                        float(volumes[idx])
                        if idx < len(volumes) and volumes[idx] is not None
                        else 0.0
                    )
                    ts_iso = (
                        datetime.fromtimestamp(int(timestamps[idx]), tz=timezone.utc)
                        .astimezone(NY_TZ)
                        .isoformat()
                    )
                    return Quote(
                        symbol=symbol,
                        price=float(px),
                        timestamp=ts_iso,
                        instrument_type=inst_norm,
                        volume=vol,
                    )

        market_price = meta.get("regularMarketPrice")
        if market_price is not None and float(market_price) > 0.0:
            market_ts = meta.get("regularMarketTime")
            ts_iso = (
                datetime.fromtimestamp(int(market_ts), tz=timezone.utc)
                .astimezone(NY_TZ)
                .isoformat()
                if market_ts is not None
                else ny_now().isoformat()
            )
            market_vol = float(meta.get("regularMarketVolume") or 0.0)
            return Quote(
                symbol=symbol,
                price=float(market_price),
                timestamp=ts_iso,
                instrument_type=inst_norm,
                volume=market_vol,
            )
        return None

    def fetch_live_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        """Fetch latest live/intraday quotes for tradable equities."""
        quotes: dict[str, Quote] = {}
        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            assert_tradable_equity(sym)

            quote: Quote | None = None
            for range_str, interval in (("2d", "1m"), ("5d", "1d")):
                try:
                    payload = self._request_json(
                        _CHART_URL.format(symbol=sym),
                        params={"range": range_str, "interval": interval},
                    )
                    quote = self._extract_quote_from_chart(sym, payload)
                    if quote is not None:
                        break
                except NonEquityInstrumentError:
                    raise
                except Exception:
                    continue

            if quote is not None:
                quotes[sym] = quote
        return quotes
