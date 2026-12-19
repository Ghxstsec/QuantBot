"""Read-only macroeconomic regime data provider and causal regime classifier."""

from __future__ import annotations

from dataclasses import dataclass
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
from quantbot.config import StrategyConfig

MACRO_SYMBOLS: tuple[str, ...] = (
    "^VIX",
    "^VIX3M",
    "^TNX",
    "^IRX",
    "DX-Y.NYB",
    "GC=F",
    "HG=F",
    "CL=F",
)

_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_CHART_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


@dataclass(frozen=True)
class MacroSnapshot:
    date: str
    regime: str
    vix: float
    vix3m: float
    vix_term_ratio: float
    tnx_10y: float
    irx_3m: float
    yield_curve_10y_3m: float
    tnx_change_63d_bps: float
    dxy: float
    dxy_trend_126d: float
    gold: float
    copper: float
    copper_gold_trend_126d: float
    wti_oil: float
    macro_score: float
    risk_budget_mult: float
    sector_tilts: dict[str, float]
    summary_es: str


@dataclass(frozen=True)
class MacroEvaluationResult:
    """Causal macro evaluation paired with explicit symbol-coverage and fallback status."""

    snapshot: MacroSnapshot
    available_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    status: str  # "OK" | "PARTIAL_FALLBACK" | "MISSING_ALL"
    fallback_used: bool
    observed_budget_mult: float | None
    note: str


class MacroDataProvider:
    """Thread-safe read-only Yahoo Finance macro series client backed by SQLite WAL."""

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
                CREATE TABLE IF NOT EXISTS macro_daily (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    close REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS macro_meta (
                    symbol TEXT PRIMARY KEY,
                    last_synced TEXT NOT NULL,
                    last_bar_date TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _throttle(self) -> None:
        if self.min_request_interval <= 0.0:
            return
        with self._http_lock:
            now = time.monotonic()
            wait = self.min_request_interval - (now - self._last_request_ts)
            if wait > 0.0:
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

    def _load_cached_series(self, symbol: str) -> pd.Series | None:
        target_date = str(last_trading_day())
        with self._db_lock, self._connect_db() as conn:
            meta_row = conn.execute(
                "SELECT last_bar_date FROM macro_meta WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if meta_row is None:
                return None

            last_bar_date = meta_row[0]
            if not last_bar_date or last_bar_date < target_date:
                return None

            rows = conn.execute(
                """
                SELECT date, close
                FROM macro_daily
                WHERE symbol = ?
                ORDER BY date ASC
                """,
                (symbol,),
            ).fetchall()

        if not rows:
            return None

        dates = pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows]), name="date")
        values = pd.to_numeric([r[1] for r in rows], errors="coerce").astype(float)
        series = pd.Series(values, index=dates, name=symbol, dtype=float)
        series = series.dropna()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        return series if not series.empty else None

    def _save_cached_series(self, symbol: str, series: pd.Series) -> None:
        if series.empty:
            return
        now_iso = ny_now().isoformat()
        last_bar_date = series.index.max().strftime("%Y-%m-%d")
        records = [
            (symbol, idx.strftime("%Y-%m-%d"), float(val), now_iso)
            for idx, val in series.items()
        ]
        with self._db_lock, self._connect_db() as conn:
            conn.executemany(
                """
                INSERT INTO macro_daily (symbol, date, close, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                    close = excluded.close,
                    updated_at = excluded.updated_at
                """,
                records,
            )
            conn.execute(
                """
                INSERT INTO macro_meta (symbol, last_synced, last_bar_date)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    last_synced = excluded.last_synced,
                    last_bar_date = excluded.last_bar_date
                """,
                (symbol, now_iso, last_bar_date),
            )
            conn.commit()

    @staticmethod
    def _parse_chart_series(symbol: str, payload: dict[str, Any]) -> pd.Series:
        chart = payload.get("chart") or {}
        if chart.get("error"):
            raise ValueError(f"Yahoo macro chart error for {symbol}: {chart['error']}")
        results = chart.get("result") or []
        if not results:
            raise ValueError(f"Empty Yahoo macro chart result for {symbol}")

        result = results[0]
        timestamps = result.get("timestamp") or []
        if not timestamps:
            raise ValueError(f"No timestamps returned for macro symbol {symbol}")

        indicators = result.get("indicators") or {}
        quotes = indicators.get("quote") or []
        if not quotes:
            raise ValueError(f"No quote block returned for macro symbol {symbol}")
        closes = quotes[0].get("close") or []

        n = min(len(timestamps), len(closes))
        if n == 0:
            raise ValueError(f"No macro close observations for {symbol}")

        date_strings = [
            datetime.fromtimestamp(int(ts), tz=timezone.utc)
            .astimezone(NY_TZ)
            .strftime("%Y-%m-%d")
            for ts in timestamps[:n]
        ]
        close_arr = pd.to_numeric(pd.Series(closes[:n]), errors="coerce").to_numpy(dtype=float)

        series = pd.Series(
            close_arr,
            index=pd.DatetimeIndex(pd.to_datetime(date_strings), name="date"),
            name=symbol,
            dtype=float,
        )
        series = series[np.isfinite(series.to_numpy(dtype=float))]
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series.index.name = "date"
        if series.empty:
            raise ValueError(f"All macro observations invalid/empty for {symbol}")
        return series

    def fetch_macro_series(
        self,
        symbol: str,
        range_str: str = "10y",
        force_refresh: bool = False,
    ) -> pd.Series:
        """Fetch read-only daily macro close series for a whitelisted MACRO_SYMBOLS ticker."""
        norm = symbol.strip().upper()
        if norm not in MACRO_SYMBOLS:
            raise ValueError(
                f"Symbol '{symbol}' is not in read-only MACRO_SYMBOLS {MACRO_SYMBOLS}."
            )

        if not force_refresh:
            cached = self._load_cached_series(norm)
            if cached is not None:
                return cached

        payload = self._request_json(
            _CHART_URL.format(symbol=norm),
            params={"range": range_str, "interval": "1d"},
        )
        series = self._parse_chart_series(norm, payload)
        self._save_cached_series(norm, series)
        return series

    def fetch_macro_panel(
        self,
        range_str: str = "10y",
        force_refresh: bool = False,
    ) -> dict[str, pd.Series]:
        """Fetch all read-only macro series, skipping any single symbol failure gracefully."""
        panel: dict[str, pd.Series] = {}
        for sym in MACRO_SYMBOLS:
            try:
                series = self.fetch_macro_series(
                    sym,
                    range_str=range_str,
                    force_refresh=force_refresh,
                )
                if not series.empty:
                    panel[sym] = series
            except Exception:
                continue
        return panel


def _to_naive_ny_ts(ts: pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is not None:
        return parsed.tz_convert(NY_TZ).tz_localize(None)
    return parsed


def _causal_slice(series: pd.Series | None, cutoff: pd.Timestamp) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().astype(float)
    if s.empty:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY_TZ).tz_localize(None)
    s = pd.Series(s.to_numpy(dtype=float), index=idx, dtype=float)
    s = s[s.index <= cutoff]
    return s.sort_index()


def _trailing_mean_trend(series: pd.Series, window: int = 126) -> float:
    if series.empty:
        return 0.0
    tail = series.iloc[-window:]
    mean_val = float(tail.mean())
    if not np.isfinite(mean_val) or mean_val <= 0.0:
        return 0.0
    return float(series.iloc[-1] / mean_val - 1.0)


def evaluate_macro_regime(
    macro_panel: dict[str, pd.Series],
    as_of_date: pd.Timestamp | str,
) -> MacroSnapshot:
    """Pure causal evaluation of the macro environment strictly <= as_of_date."""
    cutoff = _to_naive_ny_ts(as_of_date)
    date_str = cutoff.strftime("%Y-%m-%d")

    vix_s = _causal_slice(macro_panel.get("^VIX"), cutoff)
    vix3m_s = _causal_slice(macro_panel.get("^VIX3M"), cutoff)
    tnx_s = _causal_slice(macro_panel.get("^TNX"), cutoff)
    irx_s = _causal_slice(macro_panel.get("^IRX"), cutoff)
    dxy_s = _causal_slice(macro_panel.get("DX-Y.NYB"), cutoff)
    gold_s = _causal_slice(macro_panel.get("GC=F"), cutoff)
    copper_s = _causal_slice(macro_panel.get("HG=F"), cutoff)
    oil_s = _causal_slice(macro_panel.get("CL=F"), cutoff)

    vix = float(vix_s.iloc[-1]) if not vix_s.empty else 18.0
    vix3m = float(vix3m_s.iloc[-1]) if not vix3m_s.empty else vix + 1.0
    vix_term_ratio = float(vix / max(1.0, vix3m))

    tnx_10y = float(tnx_s.iloc[-1]) if not tnx_s.empty else 4.0
    irx_3m = float(irx_s.iloc[-1]) if not irx_s.empty else 3.5
    yield_curve_10y_3m = float(tnx_10y - irx_3m)

    if len(tnx_s) >= 2:
        ref_idx = max(0, len(tnx_s) - 64)
        tnx_change_63d_bps = float((tnx_s.iloc[-1] - tnx_s.iloc[ref_idx]) * 100.0)
    else:
        tnx_change_63d_bps = 0.0

    dxy = float(dxy_s.iloc[-1]) if not dxy_s.empty else 100.0
    dxy_trend_126d = _trailing_mean_trend(dxy_s, window=126)

    gold = float(gold_s.iloc[-1]) if not gold_s.empty else 2000.0
    copper = float(copper_s.iloc[-1]) if not copper_s.empty else 4.0

    if not copper_s.empty and not gold_s.empty:
        joined = pd.concat([copper_s.rename("cu"), gold_s.rename("au")], axis=1).dropna()
        joined = joined[joined["au"] > 0.0]
        if not joined.empty:
            cu_au_ratio = joined["cu"] / joined["au"]
            copper_gold_trend_126d = _trailing_mean_trend(cu_au_ratio, window=126)
        else:
            copper_gold_trend_126d = 0.0
    else:
        copper_gold_trend_126d = 0.0

    wti_oil = float(oil_s.iloc[-1]) if not oil_s.empty else 75.0

    if vix >= 30.0 or vix_term_ratio >= 1.05:
        regime = "CRISIS_RISK_OFF"
        risk_budget_mult = 0.45
        sector_tilts = {
            "Healthcare": 0.15,
            "Consumer Staples": 0.15,
            "Utilities & Materials": 0.10,
            "Technology": -0.15,
            "Consumer Discretionary": -0.15,
        }
    elif tnx_change_63d_bps >= 65.0:
        regime = "RATE_SHOCK"
        risk_budget_mult = 0.75
        sector_tilts = {
            "Energy": 0.25,
            "Financials": 0.15,
            "Consumer Staples": 0.10,
            "Healthcare": 0.10,
            "Technology": -0.15,
            "Communication Services": -0.10,
        }
    elif vix >= 22.0 and copper_gold_trend_126d < -0.05 and dxy_trend_126d > 0.03:
        regime = "LATE_CYCLE_CAUTION"
        risk_budget_mult = 0.80
        sector_tilts = {
            "Healthcare": 0.10,
            "Consumer Staples": 0.10,
            "Energy": 0.05,
            "Consumer Discretionary": -0.10,
        }
    else:
        regime = "EXPANSION_RISK_ON"
        risk_budget_mult = 1.00
        sector_tilts = {}

    vix_comp = float(np.clip((20.0 - vix) / 14.0, -1.0, 0.6))
    term_comp = float(np.clip((1.0 - vix_term_ratio) * 2.5, -0.8, 0.4))
    rate_comp = float(np.clip(-tnx_change_63d_bps / 120.0, -0.6, 0.4))
    curve_comp = float(np.clip(yield_curve_10y_3m / 3.0, -0.25, 0.25))
    growth_comp = float(np.clip(copper_gold_trend_126d * 2.5, -0.4, 0.4))
    usd_comp = float(np.clip(-dxy_trend_126d * 2.5, -0.35, 0.35))

    raw_score = (
        0.35 * vix_comp
        + 0.20 * term_comp
        + 0.20 * rate_comp
        + 0.10 * curve_comp
        + 0.10 * growth_comp
        + 0.05 * usd_comp
    )
    if regime == "CRISIS_RISK_OFF":
        raw_score = min(raw_score, -0.45)
    elif regime == "RATE_SHOCK":
        raw_score = min(raw_score, -0.15)
    elif regime == "LATE_CYCLE_CAUTION":
        raw_score = min(raw_score, -0.10)

    macro_score = float(np.clip(raw_score, -1.0, 1.0))

    regime_desc_es = {
        "CRISIS_RISK_OFF": "Estrés severo / aversión al riesgo (VIX elevado o backwardation en volatilidad)",
        "RATE_SHOCK": "Choque alcista de tipos largos (repunte rápido del 10Y)",
        "LATE_CYCLE_CAUTION": "Cautela de fin de ciclo (VIX tensionado, cobre/oro débil y dólar fuerte)",
        "EXPANSION_RISK_ON": "Expansión favorable al riesgo (volatilidad contenida y tipos estables)",
    }[regime]

    summary_es = (
        f"Régimen {regime} ({regime_desc_es}). "
        f"VIX={vix:.1f} (ratio VIX/VIX3M={vix_term_ratio:.2f}), "
        f"10Y={tnx_10y:.2f}% ({tnx_change_63d_bps:+.0f} pb en 63d, curva 10Y-3M={yield_curve_10y_3m:+.2f}%), "
        f"DXY tend.126d={dxy_trend_126d:+.1%}, Cobre/Oro tend.126d={copper_gold_trend_126d:+.1%}, "
        f"WTI=${wti_oil:.1f}. Presupuesto de riesgo={risk_budget_mult:.0%}, score={macro_score:+.2f}."
    )

    return MacroSnapshot(
        date=date_str,
        regime=regime,
        vix=vix,
        vix3m=vix3m,
        vix_term_ratio=vix_term_ratio,
        tnx_10y=tnx_10y,
        irx_3m=irx_3m,
        yield_curve_10y_3m=yield_curve_10y_3m,
        tnx_change_63d_bps=tnx_change_63d_bps,
        dxy=dxy,
        dxy_trend_126d=dxy_trend_126d,
        gold=gold,
        copper=copper,
        copper_gold_trend_126d=copper_gold_trend_126d,
        wti_oil=wti_oil,
        macro_score=macro_score,
        risk_budget_mult=risk_budget_mult,
        sector_tilts=sector_tilts,
        summary_es=summary_es,
    )


def evaluate_macro_regime_with_status(
    macro_panel: dict[str, pd.Series] | None,
    as_of_date: pd.Timestamp | str,
) -> MacroEvaluationResult:
    """Evaluate macro regime causally and report missing symbols / synthetic fallback usage."""
    panel = macro_panel if macro_panel is not None else {}
    cutoff = _to_naive_ny_ts(as_of_date)

    available: list[str] = []
    missing: list[str] = []
    for sym in MACRO_SYMBOLS:
        sliced = _causal_slice(panel.get(sym), cutoff)
        if not sliced.empty:
            available.append(sym)
        else:
            missing.append(sym)

    snapshot = evaluate_macro_regime(panel, as_of_date)
    if not available:
        status = "MISSING_ALL"
        fallback_used = True
        observed_budget_mult: float | None = None
        note = "All MACRO_SYMBOLS missing <= cutoff; evaluate_macro_regime used static defaults."
    elif missing:
        status = "PARTIAL_FALLBACK"
        fallback_used = True
        observed_budget_mult = float(snapshot.risk_budget_mult)
        note = f"Missing macro symbols defaulted in evaluate_macro_regime: {', '.join(missing)}"
    else:
        status = "OK"
        fallback_used = False
        observed_budget_mult = float(snapshot.risk_budget_mult)
        note = "All MACRO_SYMBOLS available <= cutoff."

    return MacroEvaluationResult(
        snapshot=snapshot,
        available_symbols=tuple(available),
        missing_symbols=tuple(missing),
        status=status,
        fallback_used=fallback_used,
        observed_budget_mult=observed_budget_mult,
        note=note,
    )
