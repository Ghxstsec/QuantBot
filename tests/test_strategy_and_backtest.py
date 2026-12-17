"""Tests for causal signal generation, constraints, bear regime, and backtesting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.backtest import run_backtest
from quantbot.config import UNIVERSE_STOCKS, StrategyConfig
from quantbot.strategy import HybridEquityAlphaStrategy


def _build_synthetic_panel(
    n_stocks: int = 40,
    n_days: int = 460,
    bear_mode: bool = False,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, str]]:
    """Create deterministic synthetic multi-stock OHLCV panel and benchmark."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    stocks = UNIVERSE_STOCKS[:n_stocks]
    sector_map = {s.symbol: s.sector for s in stocks}
    panel: dict[str, pd.DataFrame] = {}

    for idx, stock in enumerate(stocks):
        if bear_mode:
            # 32 stocks downtrend in second half -> breadth = 8/40 = 0.20 (< 0.35)
            if idx < 8:
                drift = np.full(n_days, 0.0008 + idx * 0.00005)
            else:
                drift = np.where(np.arange(n_days) < 200, 0.0005, -0.0022 - (idx % 5) * 0.0002)
        else:
            # Cross-section of positive uptrends with distinct slopes
            drift = np.full(n_days, 0.0004 + (idx % 12) * 0.00012)

        noise = rng.normal(0.0, 0.011, size=n_days)
        rets = drift + noise
        close = 100.0 * np.exp(np.cumsum(rets))
        close = np.maximum(close, 15.0)
        open_px = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
        spread = np.abs(rng.normal(0.006, 0.002, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        volume = np.full(n_days, 1_500_000.0) + rng.uniform(0.0, 250_000.0, size=n_days)

        panel[stock.symbol] = pd.DataFrame(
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

    bench_close = 4000.0 * np.exp(np.cumsum(np.full(n_days, 0.0004)))
    benchmark_df = pd.DataFrame(
        {
            "open": bench_close * 0.999,
            "high": bench_close * 1.005,
            "low": bench_close * 0.995,
            "close": bench_close,
            "raw_close": bench_close,
            "volume": np.full(n_days, 10_000_000.0),
        },
        index=dates,
    )
    return panel, benchmark_df, sector_map


def _make_config(tmp_path: Path, **overrides: float | int) -> StrategyConfig:
    return StrategyConfig(
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "cache.db",
        paper_db_path=tmp_path / "data" / "paper.db",
        log_path=tmp_path / "data" / "quantbot.log",
        **overrides,
    )


def test_zero_lookahead_at_t0(tmp_path: Path) -> None:
    panel, _, sector_map = _build_synthetic_panel(n_stocks=40, n_days=460, seed=11)
    strategy = HybridEquityAlphaStrategy(_make_config(tmp_path))

    sample_dates = next(iter(panel.values())).index
    t0 = sample_dates[320]

    target_before = strategy.compute_signals(t0, panel, sector_map)

    mutated_panel: dict[str, pd.DataFrame] = {}
    for sym, df in panel.items():
        copy_df = df.copy()
        future_mask = copy_df.index > t0
        copy_df.loc[future_mask, ["open", "high", "low", "close", "raw_close"]] *= 0.25
        copy_df.loc[future_mask, "volume"] *= 50.0
        mutated_panel[sym] = copy_df

    target_after = strategy.compute_signals(t0, mutated_panel, sector_map)

    assert target_before.weights == target_after.weights
    assert target_before.regime_breadth == target_after.regime_breadth
    assert [s.composite_score for s in target_before.signals] == [
        s.composite_score for s in target_after.signals
    ]


def test_weight_and_sector_constraints(tmp_path: Path) -> None:
    panel, _, sector_map = _build_synthetic_panel(n_stocks=40, n_days=460, seed=21)
    config = _make_config(tmp_path)
    strategy = HybridEquityAlphaStrategy(config)
    as_of = next(iter(panel.values())).index[-1]

    target = strategy.compute_signals(as_of, panel, sector_map)
    assert len(target.weights) > 0
    assert target.gross_exposure <= 1.0 + 1e-9

    sector_totals: dict[str, float] = {}
    for sym, weight in target.weights.items():
        assert weight <= config.max_single_weight + 1e-9
        sec = sector_map[sym]
        sector_totals[sec] = sector_totals.get(sec, 0.0) + weight

    for sec_sum in sector_totals.values():
        assert sec_sum <= config.max_sector_weight + 1e-9


def test_bear_regime_caps_gross_exposure(tmp_path: Path) -> None:
    panel, _, sector_map = _build_synthetic_panel(
        n_stocks=40,
        n_days=460,
        bear_mode=True,
        seed=31,
    )
    config = _make_config(tmp_path)
    strategy = HybridEquityAlphaStrategy(config)
    as_of = next(iter(panel.values())).index[-1]

    target = strategy.compute_signals(as_of, panel, sector_map)
    assert target.regime_breadth < 0.35
    assert target.gross_exposure <= 0.41


def test_causal_backtest_slippage_and_chandelier_stop_cooldown(tmp_path: Path) -> None:
    panel, benchmark_df, sector_map = _build_synthetic_panel(n_stocks=40, n_days=460, seed=42)
    config = _make_config(tmp_path)

    res_low_slip = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=5.0,
    )
    res_high_slip = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=40.0,
    )

    assert res_low_slip["metrics"].total_trades > 0
    assert float(res_low_slip["equity_curve"].iloc[-1]) > 0.0
    assert float(res_high_slip["equity_curve"].iloc[-1]) < float(
        res_low_slip["equity_curve"].iloc[-1]
    )

    # Construct a controlled crash + rebound + second crash to verify Chandelier stop & cooldown.
    # Only 9 other stocks are given positive momentum so leader_sym is guaranteed top_k=10 whenever eligible.
    crash_panel, crash_bench, crash_sectors = _build_synthetic_panel(
        n_stocks=40,
        n_days=300,
        bear_mode=True,
        seed=99,
    )
    dates = crash_bench.index
    leader_sym = UNIVERSE_STOCKS[0].symbol

    # Smooth uptrend through idx 253 (i=2) with small ATR so Chandelier stop triggers cleanly on -22% drop
    base_curve = np.linspace(100.0, 200.0, 300)
    # 1st crash at idx 254..255 (i=3..4): -22% off peak -> triggers STOP_LOSS at i=3, sold at i=4,
    # setting cooldown until i = 3 + 10 = 13 (idx 264).
    base_curve[254] = 156.0
    base_curve[255] = 154.0
    # Rebound from idx 256..266 so leader_sym is eligible again at rebalance i=10 (idx 261)
    base_curve[256:267] = np.linspace(205.0, 215.0, 11)
    # 2nd crash at idx 267..268 (i=16..17) so any unblocked re-entry at i=11 is closed and recorded in trades
    base_curve[267:] = 150.0

    crash_panel[leader_sym] = pd.DataFrame(
        {
            "open": base_curve * 0.999,
            "high": base_curve * 1.003,
            "low": base_curve * 0.997,
            "close": base_curve,
            "raw_close": base_curve,
            "volume": np.full(300, 2_000_000.0),
        },
        index=dates,
    )

    end_dt = dates[275].strftime("%Y-%m-%d")
    res_cd = run_backtest(
        panel=crash_panel,
        benchmark_df=crash_bench,
        sector_map=crash_sectors,
        config=_make_config(
            tmp_path,
            cooldown_days=10,
            rebalance_every_n_days=10,
            stop_loss_atr_mult=3.5,
            stop_loss_min_pct=0.14,
        ),
        end_date=end_dt,
    )
    res_no_cd = run_backtest(
        panel=crash_panel,
        benchmark_df=crash_bench,
        sector_map=crash_sectors,
        config=_make_config(
            tmp_path,
            cooldown_days=0,
            rebalance_every_n_days=10,
            stop_loss_atr_mult=3.5,
            stop_loss_min_pct=0.14,
        ),
        end_date=end_dt,
    )

    stop_trades = [
        t
        for t in res_cd["trades"]
        if t["symbol"] == leader_sym and t["reason"] == "STOP_LOSS"
    ]
    assert len(stop_trades) == 1

    # With cooldown=0, leader_sym is re-entered at i=10 (filled at i=11 = dates[262]) and exited on 2nd crash;
    # with cooldown=10, re-entry at i=10 is blocked because cooldown_until=13 > 10.
    reenter_day = dates[262].strftime("%Y-%m-%d")
    no_cd_reentries = [
        t for t in res_no_cd["trades"] if t["symbol"] == leader_sym and t["entry_date"] == reenter_day
    ]
    cd_reentries = [
        t for t in res_cd["trades"] if t["symbol"] == leader_sym and t["entry_date"] == reenter_day
    ]
    assert len(no_cd_reentries) == 1
    assert len(cd_reentries) == 0
