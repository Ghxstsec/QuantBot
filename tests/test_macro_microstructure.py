"""Tests for causal macro regime, structural levels, orderflow, and BSM dealer gamma."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbot.config import StrategyConfig
from quantbot.macro import MACRO_SYMBOLS, MacroDataProvider, evaluate_macro_regime
from quantbot.microstructure import (
    OptionsGammaAnalyzer,
    bs_gamma,
    compute_gamma_profile_from_chain,
    compute_orderflow_metrics,
    compute_structural_levels,
)
from quantbot.models import NonEquityInstrumentError
from quantbot.strategies import MacroOrderflowGammaStrategy


def _build_synthetic_macro_panel(
    n_days: int = 260,
    vix_level: float = 16.5,
    vix3m_level: float = 19.0,
    tnx_start: float = 4.00,
    tnx_end: float = 4.10,
) -> dict[str, pd.Series]:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    idx = np.arange(n_days, dtype=float)
    return {
        "^VIX": pd.Series(np.full(n_days, vix_level) + 0.3 * np.sin(idx / 7.0), index=dates, name="^VIX"),
        "^VIX3M": pd.Series(np.full(n_days, vix3m_level) + 0.2 * np.cos(idx / 9.0), index=dates, name="^VIX3M"),
        "^TNX": pd.Series(np.linspace(tnx_start, tnx_end, n_days), index=dates, name="^TNX"),
        "^IRX": pd.Series(np.full(n_days, 3.60), index=dates, name="^IRX"),
        "DX-Y.NYB": pd.Series(np.linspace(101.0, 102.5, n_days), index=dates, name="DX-Y.NYB"),
        "GC=F": pd.Series(np.linspace(1950.0, 2150.0, n_days), index=dates, name="GC=F"),
        "HG=F": pd.Series(np.linspace(3.80, 4.25, n_days), index=dates, name="HG=F"),
        "CL=F": pd.Series(np.linspace(72.0, 78.0, n_days), index=dates, name="CL=F"),
    }


def _build_synthetic_ohlcv(n_days: int = 280, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rets = 0.0007 + rng.normal(0.0, 0.011, size=n_days)
    close = 120.0 * np.exp(np.cumsum(rets))
    open_px = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
    spread = np.abs(rng.normal(0.008, 0.003, size=n_days))
    high = np.maximum(open_px, close) * (1.0 + spread)
    low = np.minimum(open_px, close) * (1.0 - spread)
    volume = 1_800_000.0 + rng.uniform(0.0, 400_000.0, size=n_days)
    return pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "raw_close": close,
            "volume": volume,
        },
        index=dates,
    )


def test_evaluate_macro_regime_zero_lookahead() -> None:
    macro_panel = _build_synthetic_macro_panel(n_days=260)
    assert set(macro_panel.keys()) == set(MACRO_SYMBOLS)
    dates = macro_panel["^VIX"].index
    t0 = dates[180]

    snap_before = evaluate_macro_regime(macro_panel, t0)

    mutated_panel: dict[str, pd.Series] = {}
    for sym, series in macro_panel.items():
        s_copy = series.copy()
        future_mask = s_copy.index > t0
        if sym == "^VIX":
            s_copy.loc[future_mask] = 60.0
        elif sym == "HG=F":
            s_copy.loc[future_mask] = 0.5
        elif sym == "^TNX":
            s_copy.loc[future_mask] = 8.5
        else:
            s_copy.loc[future_mask] *= 2.5
        mutated_panel[sym] = s_copy

    snap_after = evaluate_macro_regime(mutated_panel, t0)
    assert snap_before == snap_after

    # Verify CRISIS_RISK_OFF (vix >= 30 -> risk_budget_mult == 0.45)
    crisis_panel = _build_synthetic_macro_panel(n_days=200, vix_level=32.5, vix3m_level=28.0)
    crisis_snap = evaluate_macro_regime(crisis_panel, crisis_panel["^VIX"].index[-1])
    assert crisis_snap.vix >= 30.0
    assert crisis_snap.regime == "CRISIS_RISK_OFF"
    assert crisis_snap.risk_budget_mult == 0.45

    # Verify RATE_SHOCK (tnx_change_63d_bps >= 65 -> risk_budget_mult == 0.75)
    rate_panel = _build_synthetic_macro_panel(n_days=200, vix_level=17.0, vix3m_level=20.0)
    tnx = rate_panel["^TNX"].copy()
    tnx.iloc[:-64] = 3.50
    tnx.iloc[-64:] = np.linspace(3.50, 4.35, 64)
    rate_panel["^TNX"] = tnx
    rate_snap = evaluate_macro_regime(rate_panel, tnx.index[-1])
    assert rate_snap.tnx_change_63d_bps >= 65.0
    assert rate_snap.regime == "RATE_SHOCK"
    assert rate_snap.risk_budget_mult == 0.75


def test_structural_levels_and_orderflow_zero_lookahead() -> None:
    df = _build_synthetic_ohlcv(n_days=280, seed=19)
    t0 = df.index[260]
    slice_before = df.loc[df.index <= t0].copy()

    struct_before = compute_structural_levels("AAPL", slice_before)
    of_before = compute_orderflow_metrics("AAPL", slice_before)

    df_mut = df.copy()
    future_mask = df_mut.index > t0
    df_mut.loc[future_mask, ["open", "high", "low", "close", "raw_close"]] *= 4.0
    df_mut.loc[future_mask, "volume"] *= 80.0

    slice_after = df_mut.loc[df_mut.index <= t0].copy()
    struct_after = compute_structural_levels("AAPL", slice_after)
    of_after = compute_orderflow_metrics("AAPL", slice_after)

    assert struct_before.pivot_pp == struct_after.pivot_pp
    assert struct_before.vpoc == struct_after.vpoc
    assert struct_before.nearest_support == struct_after.nearest_support
    assert struct_before.nearest_resistance == struct_after.nearest_resistance
    assert of_before.ofi_20 == of_after.ofi_20
    assert of_before.vpin_20 == of_after.vpin_20

    assert struct_before.vpoc > 0.0
    assert struct_before.val <= struct_before.vpoc <= struct_before.vah

    # Verify intraday_5m populates vwap_5d and intraday_cvd_ratio
    intra_dates = pd.date_range("2024-01-02 09:30", periods=120, freq="5min", tz="America/New_York")
    base_px = float(slice_before["close"].iloc[-1])
    intra_close = base_px * (1.0 + np.linspace(-0.005, 0.012, len(intra_dates)))
    intraday_5m = pd.DataFrame(
        {
            "open": intra_close * 0.999,
            "high": intra_close * 1.002,
            "low": intra_close * 0.997,
            "close": intra_close,
            "volume": np.full(len(intra_dates), 25_000.0),
        },
        index=intra_dates,
    )
    of_intra = compute_orderflow_metrics("AAPL", slice_before, intraday_5m_df=intraday_5m)
    assert of_intra.vwap_5d is not None and of_intra.vwap_5d > 0.0
    assert of_intra.intraday_cvd_ratio is not None
    assert -1.0 <= of_intra.intraday_cvd_ratio <= 1.0


def test_black_scholes_gamma_and_gex_walls() -> None:
    atm_gamma = bs_gamma(spot=100.0, strike=100.0, t_years=30.0 / 365.0, iv=0.25)
    assert atm_gamma > 0.0
    assert bs_gamma(spot=100.0, strike=100.0, t_years=0.0, iv=0.25) == 0.0
    assert bs_gamma(spot=100.0, strike=100.0, t_years=30.0 / 365.0, iv=0.0) == 0.0

    t_years = 30.0 / 365.0
    iv = 0.25
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]

    def _build_chain(call_wall_oi: float, put_wall_oi: float) -> list[dict[str, object]]:
        contracts: list[dict[str, object]] = []
        for k in strikes:
            c_oi = call_wall_oi if k == 105.0 else 250.0
            p_oi = put_wall_oi if k == 95.0 else 250.0
            contracts.append(
                {
                    "option_type": "CALL",
                    "strike": k,
                    "open_interest": c_oi,
                    "implied_volatility": iv,
                    "t_years": t_years,
                }
            )
            contracts.append(
                {
                    "option_type": "PUT",
                    "strike": k,
                    "open_interest": p_oi,
                    "implied_volatility": iv,
                    "t_years": t_years,
                }
            )
        return contracts

    pos_profile = compute_gamma_profile_from_chain(
        symbol="AAPL",
        spot=100.0,
        contracts=_build_chain(call_wall_oi=15_000.0, put_wall_oi=5_000.0),
    )
    assert pos_profile.call_wall == 105.0
    assert pos_profile.put_wall == 95.0
    assert pos_profile.gamma_flip is not None
    assert 90.0 <= pos_profile.gamma_flip <= 110.0
    assert pos_profile.gamma_regime == "POSITIVE_GAMMA"

    # Flip dominant OI from calls (15k vs 5k) to puts (5k vs 15k) -> switches to NEGATIVE_GAMMA
    neg_profile = compute_gamma_profile_from_chain(
        symbol="AAPL",
        spot=100.0,
        contracts=_build_chain(call_wall_oi=5_000.0, put_wall_oi=15_000.0),
    )
    assert neg_profile.call_wall == 105.0
    assert neg_profile.put_wall == 95.0
    assert neg_profile.gamma_flip is not None
    assert 90.0 <= neg_profile.gamma_flip <= 110.0
    assert neg_profile.gamma_regime == "NEGATIVE_GAMMA"


def test_etf_guards_on_gamma_and_macro_strategy(tmp_path: Path) -> None:
    cfg = StrategyConfig(
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "cache.db",
        paper_db_path=tmp_path / "data" / "paper.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )
    gamma_analyzer = OptionsGammaAnalyzer(cache_db_path=cfg.cache_db_path)
    with pytest.raises(NonEquityInstrumentError):
        gamma_analyzer.fetch_gamma_profile("SPY")

    df = _build_synthetic_ohlcv(n_days=270, seed=33)
    strat = MacroOrderflowGammaStrategy(cfg)
    with pytest.raises(NonEquityInstrumentError):
        strat.compute_signals(df.index[-1], {"SPY": df}, {"SPY": "ETF"})

    macro_provider = MacroDataProvider(cache_db_path=cfg.cache_db_path, min_request_interval=0.0)
    with pytest.raises(ValueError):
        macro_provider.fetch_macro_series("SPY")
