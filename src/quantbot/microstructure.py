"""Pure mathematical market structure, orderflow, and BSM dealer gamma analytics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from quantbot.calendar_us import NY_TZ, ny_now
from quantbot.config import StrategyConfig, assert_tradable_equity
from quantbot.models import NonEquityInstrumentError

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
_OPTIONS_URL = "https://query1.finance.yahoo.com/v7/finance/options/{symbol}"
_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_COOKIE_URL = "https://fc.yahoo.com"
_CRUMB_URL = "https://query1.finance.yahoo.com/v1/test/getcrumb"


@dataclass(frozen=True)
class StructuralLevels:
    symbol: str
    date: str
    spot: float
    pivot_pp: float
    r1: float
    r2: float
    s1: float
    s2: float
    cam_h3: float
    cam_h4: float
    cam_l3: float
    cam_l4: float
    vpoc: float
    vah: float
    val: float
    nearest_support: float
    nearest_resistance: float
    dist_to_support_pct: float
    dist_to_resistance_pct: float
    dist_to_support_atr: float
    dist_to_resistance_atr: float
    risk_reward_ratio: float
    confluence_support: int
    confluence_resistance: int
    structure_signal: str
    structure_score: float


@dataclass(frozen=True)
class OrderflowMetrics:
    symbol: str
    date: str
    ofi_20: float
    ofi_63: float
    vpin_20: float
    amihud_20: float
    rvol_5_60: float
    absorption_detected: bool
    vwap_5d: float | None
    dist_to_vwap_pct: float | None
    intraday_cvd_ratio: float | None
    orderflow_score: float
    orderflow_label: str


@dataclass(frozen=True)
class GammaProfile:
    symbol: str
    spot: float
    timestamp: str
    source: str
    net_gex_usd: float
    gamma_regime: str
    call_wall: float | None
    put_wall: float | None
    gamma_flip: float | None
    dist_to_call_wall_pct: float | None
    dist_to_put_wall_pct: float | None
    call_put_oi_ratio: float
    expirations_used: int
    top_strikes: list[dict[str, Any]]


@dataclass(frozen=True)
class QuantMicrostructureSnapshot:
    symbol: str
    date: str
    spot: float
    structure: StructuralLevels
    orderflow: OrderflowMetrics
    gamma: GammaProfile
    combined_signal: str
    combined_score: float
    summary_es: str


def _format_bar_date(index_val: Any) -> str:
    if isinstance(index_val, (pd.Timestamp, datetime)):
        return index_val.strftime("%Y-%m-%d")
    return str(index_val)[:10]


def _compute_atr_series(df: pd.DataFrame, window: int = 20) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=1).mean()


def _cluster_levels(levels: list[float], band_pct: float = 0.015) -> list[float]:
    valid = sorted(float(lvl) for lvl in levels if np.isfinite(lvl) and lvl > 0.0)
    if not valid:
        return []
    clusters: list[list[float]] = [[valid[0]]]
    for lvl in valid[1:]:
        cluster_mean = sum(clusters[-1]) / len(clusters[-1])
        if abs(lvl - cluster_mean) / max(1e-9, cluster_mean) <= band_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [sum(c) / len(c) for c in clusters]


def _compute_volume_profile(df_vp: pd.DataFrame, n_bins: int = 28) -> tuple[float, float, float]:
    closes = df_vp["close"].to_numpy(dtype=float)
    volumes = np.maximum(0.0, df_vp["volume"].to_numpy(dtype=float))
    spot = float(closes[-1])
    p_min = float(np.nanmin(df_vp["low"].to_numpy(dtype=float)))
    p_max = float(np.nanmax(df_vp["high"].to_numpy(dtype=float)))
    if not np.isfinite(p_min) or not np.isfinite(p_max) or p_max <= p_min:
        return spot, spot, spot

    dollar_vol = closes * volumes
    if float(np.sum(dollar_vol)) <= 0.0:
        dollar_vol = np.ones_like(closes, dtype=float)

    hist, bin_edges = np.histogram(closes, bins=n_bins, range=(p_min, p_max), weights=dollar_vol)
    total_dv = float(np.sum(hist))
    if total_dv <= 0.0:
        return spot, p_max, p_min

    midpoints = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    poc_idx = int(np.argmax(hist))
    vpoc = float(midpoints[poc_idx])

    lo = poc_idx
    hi = poc_idx
    captured = float(hist[poc_idx])
    target = 0.70 * total_dv

    while captured < target and (lo > 0 or hi < len(hist) - 1):
        left_vol = float(hist[lo - 1]) if lo > 0 else -1.0
        right_vol = float(hist[hi + 1]) if hi < len(hist) - 1 else -1.0
        if right_vol >= left_vol:
            hi += 1
            captured += max(0.0, right_vol)
        else:
            lo -= 1
            captured += max(0.0, left_vol)

    val = float(bin_edges[lo])
    vah = float(bin_edges[hi + 1])
    return vpoc, vah, val


def compute_structural_levels(symbol: str, df_slice: pd.DataFrame) -> StructuralLevels:
    """Compute causal floor/Camarilla pivots, volume profile, and swing S/R levels."""
    norm = symbol.strip().upper()
    assert_tradable_equity(norm)

    if df_slice is None or df_slice.empty:
        raise ValueError(f"df_slice is empty for {norm}")
    for col in ("high", "low", "close", "volume"):
        if col not in df_slice.columns:
            raise ValueError(f"df_slice missing required column '{col}' for {norm}")

    df = df_slice.dropna(subset=["high", "low", "close"]).copy()
    if df.empty:
        raise ValueError(f"df_slice has no valid OHLC rows for {norm}")

    spot = float(df["close"].iloc[-1])
    date_str = _format_bar_date(df.index[-1])

    if len(df) >= 22:
        prior = df.iloc[-22:-1]
    elif len(df) >= 2:
        prior = df.iloc[:-1]
    else:
        prior = df.iloc[-1:]

    h_prev = float(prior["high"].max())
    l_prev = float(prior["low"].min())
    c_prev = float(prior["close"].iloc[-1])
    rng = max(0.0, h_prev - l_prev)

    pivot_pp = (h_prev + l_prev + c_prev) / 3.0
    r1 = 2.0 * pivot_pp - l_prev
    r2 = pivot_pp + rng
    s1 = 2.0 * pivot_pp - h_prev
    s2 = pivot_pp - rng

    cam_h3 = c_prev + rng * 1.1 / 4.0
    cam_h4 = c_prev + rng * 1.1 / 2.0
    cam_l3 = c_prev - rng * 1.1 / 4.0
    cam_l4 = c_prev - rng * 1.1 / 2.0

    vpoc, vah, val = _compute_volume_profile(df.iloc[-126:], n_bins=28)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    swing_highs: list[float] = []
    swing_lows: list[float] = []
    n_bars = len(df)
    if n_bars >= 11:
        for k in range(5, n_bars - 5):
            win_h = highs[k - 5 : k + 6]
            win_l = lows[k - 5 : k + 6]
            if highs[k] >= np.max(win_h):
                swing_highs.append(float(highs[k]))
            if lows[k] <= np.min(win_l):
                swing_lows.append(float(lows[k]))

    clustered_highs = _cluster_levels(swing_highs, band_pct=0.015)
    clustered_lows = _cluster_levels(swing_lows, band_pct=0.015)

    all_candidates = [
        *clustered_highs,
        *clustered_lows,
        pivot_pp,
        r1,
        r2,
        s1,
        s2,
        cam_h3,
        cam_h4,
        cam_l3,
        cam_l4,
        vpoc,
        vah,
        val,
    ]
    valid_candidates = [float(lvl) for lvl in all_candidates if np.isfinite(lvl) and lvl > 0.0]

    support_candidates = [lvl for lvl in valid_candidates if lvl < spot * 0.999]
    if not support_candidates:
        support_candidates = [lvl for lvl in (s1, s2, cam_l3, cam_l4) if 0.0 < lvl < spot]
    if not support_candidates:
        support_candidates = [max(0.01, spot * 0.95)]

    resistance_candidates = [lvl for lvl in valid_candidates if lvl > spot * 1.001]
    if not resistance_candidates:
        resistance_candidates = [lvl for lvl in (r1, r2, cam_h3, cam_h4) if lvl > spot]
    if not resistance_candidates:
        resistance_candidates = [spot * 1.05]

    nearest_support = float(max(support_candidates))
    nearest_resistance = float(min(resistance_candidates))

    atr_20 = float(_compute_atr_series(df, window=20).iloc[-1])
    atr_safe = max(1e-6, atr_20)

    dist_to_support_pct = float((spot - nearest_support) / max(1e-6, spot))
    dist_to_resistance_pct = float((nearest_resistance - spot) / max(1e-6, spot))
    dist_to_support_atr = float((spot - nearest_support) / atr_safe)
    dist_to_resistance_atr = float((nearest_resistance - spot) / atr_safe)
    risk_reward_ratio = float(
        (nearest_resistance - spot) / max(1e-4, spot - nearest_support)
    )

    confluence_support = sum(
        1
        for lvl in valid_candidates
        if abs(lvl - nearest_support) / max(1e-6, nearest_support) <= 0.015
    )
    confluence_resistance = sum(
        1
        for lvl in valid_candidates
        if abs(lvl - nearest_resistance) / max(1e-6, nearest_resistance) <= 0.015
    )

    if spot > r1 and spot > vah:
        structure_signal = "BREAKOUT"
    elif spot < s1 and spot < val:
        structure_signal = "BELOW_SUPPORT"
    elif (dist_to_support_pct <= 0.025 or dist_to_support_atr <= 0.85) and risk_reward_ratio >= 1.4:
        structure_signal = "SUPPORT_BOUNCE"
    elif (dist_to_resistance_pct <= 0.02 or dist_to_resistance_atr <= 0.70) and risk_reward_ratio < 1.0:
        structure_signal = "NEAR_RESISTANCE"
    else:
        structure_signal = "NEUTRAL"

    rr_comp = float(np.clip((risk_reward_ratio - 1.0) / 2.0, -0.5, 0.5))
    va_comp = 0.20 if spot > vah else (-0.20 if spot < val else (0.10 if spot >= vpoc else -0.10))
    pivot_comp = 0.15 if spot >= pivot_pp else -0.15
    sig_bias = {
        "BREAKOUT": 0.35,
        "SUPPORT_BOUNCE": 0.25,
        "NEUTRAL": 0.0,
        "NEAR_RESISTANCE": -0.25,
        "BELOW_SUPPORT": -0.45,
    }[structure_signal]
    structure_score = float(np.clip(rr_comp + va_comp + pivot_comp + sig_bias, -1.0, 1.0))

    return StructuralLevels(
        symbol=norm,
        date=date_str,
        spot=spot,
        pivot_pp=float(pivot_pp),
        r1=float(r1),
        r2=float(r2),
        s1=float(s1),
        s2=float(s2),
        cam_h3=float(cam_h3),
        cam_h4=float(cam_h4),
        cam_l3=float(cam_l3),
        cam_l4=float(cam_l4),
        vpoc=float(vpoc),
        vah=float(vah),
        val=float(val),
        nearest_support=nearest_support,
        nearest_resistance=nearest_resistance,
        dist_to_support_pct=dist_to_support_pct,
        dist_to_resistance_pct=dist_to_resistance_pct,
        dist_to_support_atr=dist_to_support_atr,
        dist_to_resistance_atr=dist_to_resistance_atr,
        risk_reward_ratio=risk_reward_ratio,
        confluence_support=int(confluence_support),
        confluence_resistance=int(confluence_resistance),
        structure_signal=structure_signal,
        structure_score=structure_score,
    )


def compute_orderflow_metrics(
    symbol: str,
    df_slice: pd.DataFrame,
    intraday_5m_df: pd.DataFrame | None = None,
) -> OrderflowMetrics:
    """Compute causal Bulk Volume Classification (CLV/OFI/VPIN/Amihud/RVOL) & 5m VWAP."""
    norm = symbol.strip().upper()
    assert_tradable_equity(norm)

    if df_slice is None or df_slice.empty:
        raise ValueError(f"df_slice is empty for {norm}")
    for col in ("high", "low", "close", "volume"):
        if col not in df_slice.columns:
            raise ValueError(f"df_slice missing required column '{col}' for {norm}")

    df = df_slice.dropna(subset=["high", "low", "close"]).copy()
    if df.empty:
        raise ValueError(f"df_slice has no valid rows for {norm}")

    date_str = _format_bar_date(df.index[-1])
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    vol = np.maximum(0.0, df["volume"].fillna(0.0).to_numpy(dtype=float))
    spot = float(close[-1])

    hl_range = np.maximum(1e-6, high - low)
    clv = np.clip(((close - low) - (high - close)) / hl_range, -1.0, 1.0)

    def _ofi(window: int) -> float:
        v_win = vol[-window:]
        c_win = clv[-window:]
        v_sum = float(np.sum(v_win))
        if v_sum <= 0.0:
            return 0.0
        return float(np.sum(c_win * v_win) / v_sum)

    ofi_20 = _ofi(20)
    ofi_63 = _ofi(63)

    buy_vol = vol * (0.5 + 0.5 * clv)
    sell_vol = vol * (0.5 - 0.5 * clv)
    vol_20_sum = float(np.sum(vol[-20:]))
    vpin_20 = (
        float(np.sum(np.abs(buy_vol[-20:] - sell_vol[-20:])) / vol_20_sum)
        if vol_20_sum > 0.0
        else 0.0
    )

    abs_ret = df["close"].astype(float).pct_change().abs().fillna(0.0).to_numpy(dtype=float)
    dollar_vol = np.maximum(1.0, close * vol)
    amihud_20 = float(np.mean(abs_ret[-20:] / dollar_vol[-20:]) * 1e9)

    vol_mean_5 = float(np.mean(vol[-5:])) if len(vol) >= 1 else 0.0
    vol_mean_60 = float(np.mean(vol[-60:])) if len(vol) >= 1 else 1.0
    rvol_5_60 = float(vol_mean_5 / max(1.0, vol_mean_60))

    atr_20 = float(_compute_atr_series(df, window=20).iloc[-1])
    range_today = float(high[-1] - low[-1])
    clv_today = float(clv[-1])
    absorption_detected = bool(
        rvol_5_60 > 1.3 and range_today < 0.85 * atr_20 and clv_today > 0.2
    )

    vwap_5d: float | None = None
    dist_to_vwap_pct: float | None = None
    intraday_cvd_ratio: float | None = None

    if (
        intraday_5m_df is not None
        and not intraday_5m_df.empty
        and all(c in intraday_5m_df.columns for c in ("close", "high", "low", "volume"))
    ):
        intra = intraday_5m_df.dropna(subset=["close", "high", "low", "volume"])
        if not intra.empty:
            ic = intra["close"].to_numpy(dtype=float)
            ih = intra["high"].to_numpy(dtype=float)
            il = intra["low"].to_numpy(dtype=float)
            iv = np.maximum(0.0, intra["volume"].to_numpy(dtype=float))
            iv_sum = float(np.sum(iv))
            if iv_sum > 0.0:
                typical_px = (ih + il + ic) / 3.0
                vwap_val = float(np.sum(typical_px * iv) / iv_sum)
                if np.isfinite(vwap_val) and vwap_val > 0.0:
                    vwap_5d = vwap_val
                    dist_to_vwap_pct = float((spot - vwap_val) / vwap_val)
                i_rng = np.maximum(1e-6, ih - il)
                i_clv = np.clip(((ic - il) - (ih - ic)) / i_rng, -1.0, 1.0)
                intraday_cvd_ratio = float(np.sum(i_clv * iv) / iv_sum)

    score = 0.50 * ofi_20 + 0.30 * ofi_63 + (0.15 if absorption_detected else 0.0)
    if intraday_cvd_ratio is not None:
        score += 0.20 * intraday_cvd_ratio
    if dist_to_vwap_pct is not None:
        score += float(np.clip(dist_to_vwap_pct * 3.0, -0.15, 0.15))
    orderflow_score = float(np.clip(score, -1.0, 1.0))

    if orderflow_score >= 0.35:
        orderflow_label = "ACUMULACION_FUERTE"
    elif orderflow_score >= 0.12:
        orderflow_label = "ACUMULACION"
    elif orderflow_score <= -0.35:
        orderflow_label = "DISTRIBUCION_FUERTE"
    elif orderflow_score <= -0.12:
        orderflow_label = "DISTRIBUCION"
    else:
        orderflow_label = "NEUTRAL"

    return OrderflowMetrics(
        symbol=norm,
        date=date_str,
        ofi_20=float(ofi_20),
        ofi_63=float(ofi_63),
        vpin_20=float(vpin_20),
        amihud_20=float(amihud_20),
        rvol_5_60=float(rvol_5_60),
        absorption_detected=absorption_detected,
        vwap_5d=vwap_5d,
        dist_to_vwap_pct=dist_to_vwap_pct,
        intraday_cvd_ratio=intraday_cvd_ratio,
        orderflow_score=orderflow_score,
        orderflow_label=orderflow_label,
    )


def bs_gamma(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    risk_free_rate: float = 0.045,
) -> float:
    """Black-Scholes-Merton Gamma per 1 unit of underlying."""
    if (
        not np.isfinite(spot)
        or not np.isfinite(strike)
        or not np.isfinite(t_years)
        or not np.isfinite(iv)
        or spot <= 0.0
        or strike <= 0.0
        or t_years <= 0.0
        or iv <= 0.0
    ):
        return 0.0
    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = iv * sqrt_t
    if vol_sqrt_t <= 0.0:
        return 0.0
    d1 = (math.log(spot / strike) + (risk_free_rate + 0.5 * iv * iv) * t_years) / vol_sqrt_t
    return float(norm.pdf(d1) / (spot * vol_sqrt_t))


def compute_gamma_profile_from_chain(
    symbol: str,
    spot: float,
    contracts: list[dict[str, Any]],
    risk_free_rate: float = 0.045,
    timestamp: str = "",
    source: str = "yahoo_options_bs",
    expirations_used: int = 0,
) -> GammaProfile:
    """Compute dealer GEX profile, call/put walls, and gamma flip from option contracts."""
    norm = symbol.strip().upper()
    assert_tradable_equity(norm)

    ts_out = timestamp or ny_now().isoformat()
    if spot <= 0.0 or not contracts:
        return GammaProfile(
            symbol=norm,
            spot=float(spot),
            timestamp=ts_out,
            source=source,
            net_gex_usd=0.0,
            gamma_regime="POSITIVE_GAMMA",
            call_wall=None,
            put_wall=None,
            gamma_flip=None,
            dist_to_call_wall_pct=None,
            dist_to_put_wall_pct=None,
            call_put_oi_ratio=1.0,
            expirations_used=int(expirations_used),
            top_strikes=[],
        )

    parsed: list[tuple[str, float, float, float, float]] = []
    strike_map: dict[float, dict[str, float]] = {}
    total_call_oi = 0.0
    total_put_oi = 0.0

    for item in contracts:
        opt_type = str(item.get("option_type") or "").strip().upper()
        if opt_type not in {"CALL", "PUT"}:
            continue
        strike = float(item.get("strike") or 0.0)
        oi = float(item.get("open_interest") or 0.0)
        iv = float(item.get("implied_volatility") or 0.0)
        t_years = float(item.get("t_years") or 0.0)
        if strike <= 0.0 or oi <= 0.0 or iv <= 0.0 or t_years <= 0.0:
            continue

        parsed.append((opt_type, strike, oi, iv, t_years))
        gamma = bs_gamma(spot, strike, t_years, iv, risk_free_rate=risk_free_rate)
        gex_mag = gamma * oi * 100.0 * (spot ** 2) * 0.01

        bucket = strike_map.setdefault(
            strike,
            {
                "strike": strike,
                "call_gex_usd": 0.0,
                "put_gex_usd": 0.0,
                "net_gex_usd": 0.0,
                "call_oi": 0.0,
                "put_oi": 0.0,
            },
        )
        if opt_type == "CALL":
            bucket["call_gex_usd"] += gex_mag
            bucket["net_gex_usd"] += gex_mag
            bucket["call_oi"] += oi
            total_call_oi += oi
        else:
            bucket["put_gex_usd"] -= gex_mag
            bucket["net_gex_usd"] -= gex_mag
            bucket["put_oi"] += oi
            total_put_oi += oi

    net_gex_usd = float(sum(b["net_gex_usd"] for b in strike_map.values()))
    gamma_regime = "POSITIVE_GAMMA" if net_gex_usd >= 0.0 else "NEGATIVE_GAMMA"

    call_candidates = [
        b for k, b in strike_map.items() if k >= 0.99 * spot and b["call_gex_usd"] > 0.0
    ]
    call_wall = (
        float(max(call_candidates, key=lambda b: b["call_gex_usd"])["strike"])
        if call_candidates
        else None
    )

    put_candidates = [
        b for k, b in strike_map.items() if k <= 1.01 * spot and abs(b["put_gex_usd"]) > 0.0
    ]
    put_wall = (
        float(max(put_candidates, key=lambda b: abs(b["put_gex_usd"]))["strike"])
        if put_candidates
        else None
    )

    gamma_flip: float | None = None
    if parsed:
        grid = np.linspace(0.80 * spot, 1.20 * spot, 35)
        grid_gex: list[float] = []
        for s_pt in grid:
            s_val = float(s_pt)
            scale = 100.0 * (s_val ** 2) * 0.01
            total_g = 0.0
            for opt_type, strike, oi, iv, t_years in parsed:
                g = bs_gamma(s_val, strike, t_years, iv, risk_free_rate=risk_free_rate)
                signed = g * oi * scale
                total_g += signed if opt_type == "CALL" else -signed
            grid_gex.append(total_g)

        crossings: list[float] = []
        for idx in range(len(grid) - 1):
            g0, g1 = grid_gex[idx], grid_gex[idx + 1]
            s0, s1 = float(grid[idx]), float(grid[idx + 1])
            if g0 == 0.0:
                crossings.append(s0)
            elif (g0 < 0.0 and g1 > 0.0) or (g0 > 0.0 and g1 < 0.0):
                flip = s0 - g0 * (s1 - s0) / (g1 - g0)
                crossings.append(float(flip))
        if crossings:
            gamma_flip = min(crossings, key=lambda x: abs(x - spot))

    dist_to_call_wall_pct = (
        float((call_wall - spot) / spot) if call_wall is not None and spot > 0.0 else None
    )
    dist_to_put_wall_pct = (
        float((spot - put_wall) / spot) if put_wall is not None and spot > 0.0 else None
    )
    call_put_oi_ratio = (
        float(total_call_oi / max(1.0, total_put_oi))
        if (total_call_oi > 0.0 or total_put_oi > 0.0)
        else 1.0
    )

    nearest_buckets = sorted(
        strike_map.values(), key=lambda b: abs(b["strike"] - spot)
    )[:14]
    top_strikes = sorted(nearest_buckets, key=lambda b: b["strike"])

    return GammaProfile(
        symbol=norm,
        spot=float(spot),
        timestamp=ts_out,
        source=source,
        net_gex_usd=net_gex_usd,
        gamma_regime=gamma_regime,
        call_wall=call_wall,
        put_wall=put_wall,
        gamma_flip=gamma_flip,
        dist_to_call_wall_pct=dist_to_call_wall_pct,
        dist_to_put_wall_pct=dist_to_put_wall_pct,
        call_put_oi_ratio=call_put_oi_ratio,
        expirations_used=int(expirations_used),
        top_strikes=top_strikes,
    )


class OptionsGammaAnalyzer:
    """Thread-safe Yahoo options chain & 5m intraday analyzer with SQLite WAL TTL cache."""

    def __init__(
        self,
        cache_db_path: Path | None = None,
        ttl_seconds: int = 1800,
    ) -> None:
        self.cache_db_path = (
            Path(cache_db_path)
            if cache_db_path is not None
            else StrategyConfig().cache_db_path
        )
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(0, int(ttl_seconds))

        self._db_lock = threading.Lock()
        self._auth_lock = threading.Lock()
        self._crumb: str | None = None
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

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cache_db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._db_lock, self._connect_db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS options_gamma_cache (
                    symbol TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    fetched_at REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _ensure_crumb(self, force: bool = False) -> str | None:
        with self._auth_lock:
            if self._crumb and not force:
                return self._crumb
            try:
                self.session.get(_COOKIE_URL, timeout=8.0)
                resp = self.session.get(_CRUMB_URL, timeout=8.0)
                if resp.status_code == 200 and resp.text.strip():
                    self._crumb = resp.text.strip()
                    return self._crumb
            except Exception:
                return None
        return None

    def _load_cached_gamma(self, symbol: str) -> GammaProfile | None:
        now_ts = time.time()
        with self._db_lock, self._connect_db() as conn:
            row = conn.execute(
                "SELECT payload_json, fetched_at FROM options_gamma_cache WHERE symbol = ?",
                (symbol,),
            ).fetchone()
        if row is None:
            return None
        payload_json, fetched_at = row
        if now_ts - float(fetched_at) > self.ttl_seconds:
            return None
        try:
            data = json.loads(payload_json)
            return GammaProfile(**data)
        except Exception:
            return None

    def _save_cached_gamma(self, profile: GammaProfile) -> None:
        now_ts = time.time()
        now_iso = ny_now().isoformat()
        payload_json = json.dumps(asdict(profile))
        with self._db_lock, self._connect_db() as conn:
            conn.execute(
                """
                INSERT INTO options_gamma_cache (symbol, payload_json, fetched_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at,
                    updated_at = excluded.updated_at
                """,
                (profile.symbol, payload_json, now_ts, now_iso),
            )
            conn.commit()

    def _fetch_options_payload(
        self,
        symbol: str,
        exp_ts: int | None = None,
    ) -> dict[str, Any]:
        crumb = self._ensure_crumb()
        params: dict[str, Any] = {}
        if exp_ts is not None:
            params["date"] = int(exp_ts)
        if crumb:
            params["crumb"] = crumb

        url = _OPTIONS_URL.format(symbol=symbol)
        resp = self.session.get(url, params=params, timeout=12.0)
        if resp.status_code in (401, 403):
            crumb = self._ensure_crumb(force=True)
            if crumb:
                params["crumb"] = crumb
            resp = self.session.get(url, params=params, timeout=12.0)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _neutral_unavailable(symbol: str, spot: float) -> GammaProfile:
        return GammaProfile(
            symbol=symbol,
            spot=float(spot),
            timestamp=ny_now().isoformat(),
            source="unavailable",
            net_gex_usd=0.0,
            gamma_regime="POSITIVE_GAMMA",
            call_wall=None,
            put_wall=None,
            gamma_flip=None,
            dist_to_call_wall_pct=None,
            dist_to_put_wall_pct=None,
            call_put_oi_ratio=1.0,
            expirations_used=0,
            top_strikes=[],
        )

    @staticmethod
    def _extract_contracts_from_block(
        option_block: dict[str, Any],
        now_ts: float,
    ) -> list[dict[str, Any]]:
        exp_ts = float(option_block.get("expirationDate") or 0.0)
        t_years = max(1.0 / 365.0, (exp_ts - now_ts) / (365.0 * 86400.0))
        extracted: list[dict[str, Any]] = []
        for key, opt_type in (("calls", "CALL"), ("puts", "PUT")):
            for item in option_block.get(key) or []:
                strike = float(item.get("strike") or 0.0)
                oi = float(item.get("openInterest") or 0.0)
                iv = float(item.get("impliedVolatility") or 0.0)
                if strike > 0.0 and oi > 0.0 and iv > 0.0:
                    extracted.append(
                        {
                            "option_type": opt_type,
                            "strike": strike,
                            "open_interest": oi,
                            "implied_volatility": iv,
                            "t_years": t_years,
                        }
                    )
        return extracted

    def fetch_gamma_profile(
        self,
        symbol: str,
        spot_hint: float | None = None,
        force_refresh: bool = False,
    ) -> GammaProfile:
        """Fetch options chain (<= 60 DTE, up to 3 expirations) and compute GammaProfile."""
        norm = symbol.strip().upper()
        assert_tradable_equity(norm)

        if not force_refresh:
            cached = self._load_cached_gamma(norm)
            if cached is not None:
                return cached

        fallback_spot = float(spot_hint) if spot_hint and spot_hint > 0.0 else 0.0
        try:
            root_payload = self._fetch_options_payload(norm)
            chain = root_payload.get("optionChain") or {}
            results = chain.get("result") or []
            if not results:
                return self._neutral_unavailable(norm, fallback_spot)

            result = results[0]
            quote = result.get("quote") or {}
            quote_type = quote.get("quoteType")
            if quote_type is not None:
                assert_tradable_equity(norm, str(quote_type))

            spot = float(quote.get("regularMarketPrice") or fallback_spot or 0.0)
            if spot <= 0.0:
                return self._neutral_unavailable(norm, 0.0)

            now_ts = time.time()
            exp_dates = [
                int(ts)
                for ts in (result.get("expirationDates") or [])
                if (int(ts) - now_ts) <= 60.0 * 86400.0 and int(ts) >= int(now_ts) - 86400
            ][:3]

            contracts: list[dict[str, Any]] = []
            seen_expirations: set[int] = set()

            options_list = result.get("options") or []
            if options_list:
                first_block = options_list[0]
                first_exp = int(first_block.get("expirationDate") or 0)
                if not exp_dates or first_exp in exp_dates:
                    contracts.extend(self._extract_contracts_from_block(first_block, now_ts))
                    if first_exp > 0:
                        seen_expirations.add(first_exp)

            for exp_ts in exp_dates:
                if exp_ts in seen_expirations:
                    continue
                try:
                    sub_payload = self._fetch_options_payload(norm, exp_ts=exp_ts)
                    sub_results = (sub_payload.get("optionChain") or {}).get("result") or []
                    if sub_results:
                        sub_options = sub_results[0].get("options") or []
                        if sub_options:
                            contracts.extend(
                                self._extract_contracts_from_block(sub_options[0], now_ts)
                            )
                            seen_expirations.add(exp_ts)
                except Exception:
                    continue

            if not contracts:
                return self._neutral_unavailable(norm, spot)

            profile = compute_gamma_profile_from_chain(
                symbol=norm,
                spot=spot,
                contracts=contracts,
                timestamp=ny_now().isoformat(),
                source="yahoo_options_bs",
                expirations_used=len(seen_expirations),
            )
            self._save_cached_gamma(profile)
            return profile
        except NonEquityInstrumentError:
            raise
        except Exception:
            return self._neutral_unavailable(norm, fallback_spot)

    def fetch_intraday_5m(
        self,
        symbol: str,
        range_str: str = "5d",
    ) -> pd.DataFrame | None:
        """Fetch 5-minute intraday OHLCV bars for a tradable equity."""
        norm = symbol.strip().upper()
        assert_tradable_equity(norm)

        try:
            resp = self.session.get(
                _CHART_URL.format(symbol=norm),
                params={"range": range_str, "interval": "5m"},
                timeout=12.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            chart = payload.get("chart") or {}
            results = chart.get("result") or []
            if not results:
                return None

            result = results[0]
            meta = result.get("meta") or {}
            inst_type = meta.get("instrumentType")
            if inst_type is not None:
                assert_tradable_equity(norm, str(inst_type))

            timestamps = result.get("timestamp") or []
            quotes = (result.get("indicators") or {}).get("quote") or []
            if not timestamps or not quotes:
                return None

            q = quotes[0]
            opens = q.get("open") or []
            highs = q.get("high") or []
            lows = q.get("low") or []
            closes = q.get("close") or []
            vols = q.get("volume") or []
            n = min(len(timestamps), len(opens), len(highs), len(lows), len(closes), len(vols))
            if n == 0:
                return None

            idx = pd.DatetimeIndex(
                [
                    datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(NY_TZ)
                    for ts in timestamps[:n]
                ],
                name="timestamp",
            )
            df = pd.DataFrame(
                {
                    "open": pd.to_numeric(pd.Series(opens[:n]), errors="coerce").to_numpy(dtype=float),
                    "high": pd.to_numeric(pd.Series(highs[:n]), errors="coerce").to_numpy(dtype=float),
                    "low": pd.to_numeric(pd.Series(lows[:n]), errors="coerce").to_numpy(dtype=float),
                    "close": pd.to_numeric(pd.Series(closes[:n]), errors="coerce").to_numpy(dtype=float),
                    "volume": pd.to_numeric(pd.Series(vols[:n]), errors="coerce").fillna(0.0).to_numpy(dtype=float),
                },
                index=idx,
            )
            df = df.dropna(subset=["open", "high", "low", "close"])
            df = df[df["close"] > 0.0]
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df if not df.empty else None
        except NonEquityInstrumentError:
            raise
        except Exception:
            return None

    def fetch_batch_gamma(
        self,
        symbols: list[str],
        spot_map: dict[str, float] | None = None,
        max_workers: int = 3,
    ) -> dict[str, GammaProfile]:
        """Fetch GammaProfile across multiple tradable equities."""
        normalized: list[str] = []
        for raw_sym in symbols:
            norm = raw_sym.strip().upper()
            assert_tradable_equity(norm)
            if norm not in normalized:
                normalized.append(norm)

        results: dict[str, GammaProfile] = {}
        spots = spot_map or {}
        if max_workers > 1 and len(normalized) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self.fetch_gamma_profile, sym, spots.get(sym)): sym
                    for sym in normalized
                }
                for future in as_completed(future_map):
                    sym = future_map[future]
                    try:
                        results[sym] = future.result()
                    except NonEquityInstrumentError:
                        raise
                    except Exception:
                        results[sym] = self._neutral_unavailable(sym, spots.get(sym, 0.0))
        else:
            for sym in normalized:
                results[sym] = self.fetch_gamma_profile(sym, spot_hint=spots.get(sym))

        return {sym: results[sym] for sym in normalized if sym in results}


def build_quant_microstructure_snapshot(
    symbol: str,
    df_slice: pd.DataFrame,
    intraday_5m_df: pd.DataFrame | None = None,
    gamma_profile: GammaProfile | None = None,
) -> QuantMicrostructureSnapshot:
    """Combine structural S/R, orderflow, and dealer gamma into a unified snapshot."""
    norm = symbol.strip().upper()
    assert_tradable_equity(norm)

    structure = compute_structural_levels(norm, df_slice)
    orderflow = compute_orderflow_metrics(norm, df_slice, intraday_5m_df=intraday_5m_df)
    spot = structure.spot

    if gamma_profile is None:
        gamma = GammaProfile(
            symbol=norm,
            spot=spot,
            timestamp=structure.date,
            source="unavailable",
            net_gex_usd=0.0,
            gamma_regime="POSITIVE_GAMMA",
            call_wall=None,
            put_wall=None,
            gamma_flip=None,
            dist_to_call_wall_pct=None,
            dist_to_put_wall_pct=None,
            call_put_oi_ratio=1.0,
            expirations_used=0,
            top_strikes=[],
        )
    else:
        gamma = gamma_profile

    has_gamma = gamma.source != "unavailable"
    near_call_wall = (
        has_gamma
        and gamma.call_wall is not None
        and spot > 0.0
        and abs(spot - gamma.call_wall) / spot <= 0.015
    )
    above_call_wall = (
        has_gamma
        and gamma.call_wall is not None
        and spot > gamma.call_wall * 1.002
    )
    near_put_wall = (
        has_gamma
        and gamma.put_wall is not None
        and spot > 0.0
        and abs(spot - gamma.put_wall) / spot <= 0.02
    )

    if near_call_wall and gamma.gamma_regime == "POSITIVE_GAMMA":
        combined_signal = "PINNED_AT_CALL_WALL"
    elif (above_call_wall or structure.structure_signal == "BREAKOUT") and (
        has_gamma and gamma.gamma_regime == "NEGATIVE_GAMMA"
    ):
        combined_signal = "GAMMA_BREAKOUT"
    elif near_put_wall and orderflow.orderflow_score >= 0.0:
        combined_signal = "PUT_WALL_SUPPORT"
    elif structure.structure_signal == "BREAKOUT":
        combined_signal = "BREAKOUT"
    elif structure.structure_signal == "SUPPORT_BOUNCE":
        combined_signal = "SUPPORT_BOUNCE"
    elif structure.structure_signal == "NEAR_RESISTANCE":
        combined_signal = "NEAR_RESISTANCE"
    else:
        combined_signal = "NEUTRAL"

    if has_gamma:
        gamma_comp = 0.25 if gamma.gamma_regime == "POSITIVE_GAMMA" else -0.15
        if combined_signal == "GAMMA_BREAKOUT":
            gamma_comp = 0.35
        elif combined_signal == "PUT_WALL_SUPPORT":
            gamma_comp = 0.40
        elif combined_signal == "PINNED_AT_CALL_WALL":
            gamma_comp = -0.15
        if gamma.call_put_oi_ratio > 1.2:
            gamma_comp += 0.10
        elif gamma.call_put_oi_ratio < 0.8:
            gamma_comp -= 0.10
        gamma_comp = float(np.clip(gamma_comp, -1.0, 1.0))
        raw_score = (
            0.45 * structure.structure_score
            + 0.35 * orderflow.orderflow_score
            + 0.20 * gamma_comp
        )
    else:
        raw_score = 0.55 * structure.structure_score + 0.45 * orderflow.orderflow_score

    combined_score = float(np.clip(raw_score, -1.0, 1.0))

    gamma_txt = (
        f"GEX neto=${gamma.net_gex_usd / 1e6:+.2f}M ({gamma.gamma_regime}, "
        f"CW={gamma.call_wall or 'N/A'}, PW={gamma.put_wall or 'N/A'})"
        if has_gamma
        else "Gamma de opciones no disponible (modo estructura+flujo)"
    )
    summary_es = (
        f"{norm} ({structure.date}) @ ${spot:.2f}: señal={combined_signal} (score={combined_score:+.2f}). "
        f"Estructura={structure.structure_signal} (S={structure.nearest_support:.2f}, "
        f"R={structure.nearest_resistance:.2f}, R/R={structure.risk_reward_ratio:.2f}, "
        f"VPOC={structure.vpoc:.2f}). "
        f"Flujo={orderflow.orderflow_label} (OFI20={orderflow.ofi_20:+.2f}, "
        f"VPIN20={orderflow.vpin_20:.2f}, RVOL={orderflow.rvol_5_60:.2f}). {gamma_txt}."
    )

    return QuantMicrostructureSnapshot(
        symbol=norm,
        date=structure.date,
        spot=spot,
        structure=structure,
        orderflow=orderflow,
        gamma=gamma,
        combined_signal=combined_signal,
        combined_score=combined_score,
        summary_es=summary_es,
    )
