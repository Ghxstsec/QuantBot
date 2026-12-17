"""Tests for causal online adaptive learning, stop post-mortems, SQLite persistence, and web payload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.broker import LocalPaperBroker
from quantbot.config import UNIVERSE_STOCKS, StrategyConfig
from quantbot.learner import FACTOR_BOUNDS, STOP_BOUNDS, AdaptiveQuantLearner
from quantbot.models import LearnerState, LearningEvent, TradePostMortem
from quantbot.web_panel import build_overview_payload


def _make_config(tmp_path: Path, **overrides: float | int) -> StrategyConfig:
    cfg = StrategyConfig(
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_trading.db",
        log_path=tmp_path / "data" / "quantbot.log",
        **overrides,
    )
    cfg.ensure_dirs()
    return cfg


def _build_synthetic_panel(
    n_stocks: int = 30,
    n_days: int = 460,
    seed: int = 77,
) -> tuple[dict[str, pd.DataFrame], dict[str, str], pd.DatetimeIndex]:
    """Build deterministic synthetic multi-stock panel meeting price/liquidity requirements."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    stocks = UNIVERSE_STOCKS[:n_stocks]
    sector_map = {s.symbol: s.sector for s in stocks}
    panel: dict[str, pd.DataFrame] = {}

    for idx, stock in enumerate(stocks):
        drift = np.full(n_days, 0.0002 + (idx % 10) * 0.00018)
        noise = rng.normal(0.0, 0.011, size=n_days)
        close = 100.0 * np.exp(np.cumsum(drift + noise))
        close = np.maximum(close, 20.0)
        open_px = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
        spread = np.abs(rng.normal(0.006, 0.002, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        volume = np.full(n_days, 1_800_000.0) + rng.uniform(0.0, 200_000.0, size=n_days)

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
    return panel, sector_map, dates


def test_learner_zero_lookahead_at_t0(tmp_path: Path) -> None:
    panel, sector_map, dates = _build_synthetic_panel(n_stocks=30, n_days=460, seed=101)
    t0 = dates[350]
    t0_str = t0.strftime("%Y-%m-%d")

    syms = sorted(panel.keys())[:4]
    exit_dt = dates[315].strftime("%Y-%m-%d")
    pending_stops = []
    for i, sym in enumerate(syms):
        c_t0 = float(panel[sym].loc[t0, "close"])
        # Alternate exit prices so stops classify as whipsaws and true saves.
        exit_px = c_t0 / 1.18 if i % 2 == 0 else c_t0 / 0.85
        pending_stops.append(
            {
                "trade_id": f"stop-{i}",
                "symbol": sym,
                "exit_date": exit_dt,
                "exit_price": exit_px,
                "pnl": -120.0,
                "return_pct": -0.10,
            }
        )

    cfg = _make_config(tmp_path)
    learner_before = AdaptiveQuantLearner(cfg)
    ev_before = learner_before.update_quarterly_ic(t0_str, panel, sector_map)
    pms_before, stop_evs_before = learner_before.evaluate_matured_stops(
        t0_str, pending_stops, panel
    )

    assert ev_before is not None
    assert len(pms_before) == 4
    assert len(stop_evs_before) >= 1

    mutated_panel: dict[str, pd.DataFrame] = {}
    for sym, df in panel.items():
        copy_df = df.copy()
        future_mask = copy_df.index > t0
        copy_df.loc[future_mask, ["open", "high", "low", "close", "raw_close"]] *= 0.15
        copy_df.loc[future_mask, "volume"] *= 25.0
        mutated_panel[sym] = copy_df

    learner_after = AdaptiveQuantLearner(cfg)
    ev_after = learner_after.update_quarterly_ic(t0_str, mutated_panel, sector_map)
    pms_after, _ = learner_after.evaluate_matured_stops(
        t0_str, pending_stops, mutated_panel
    )

    assert ev_after is not None
    assert learner_before.state.factor_weights == learner_after.state.factor_weights
    assert learner_before.state.dynamic_stop_pct == learner_after.state.dynamic_stop_pct
    assert [
        (p.trade_id, p.symbol, p.category, p.post_21d_return) for p in pms_before
    ] == [
        (p.trade_id, p.symbol, p.category, p.post_21d_return) for p in pms_after
    ]


def test_stop_classification_and_bounded_dynamic_stop(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", periods=40)
    sym = "AAPL"
    close_vals = np.full(40, 100.0)
    panel = {
        sym: pd.DataFrame(
            {
                "open": close_vals,
                "high": close_vals * 1.01,
                "low": close_vals * 0.99,
                "close": close_vals,
                "volume": np.full(40, 2_000_000.0),
            },
            index=dates,
        )
    }

    exit_date = dates[5].strftime("%Y-%m-%d")
    too_early_date = dates[25].strftime("%Y-%m-%d")  # 20 bars after exit -> must not mature
    mature_date = dates[26].strftime("%Y-%m-%d")  # 21 bars after exit -> matures

    cfg = _make_config(tmp_path)

    # 1. Verify < 21 bars does not classify, and 4 whipsaws (>= 21 bars) widen stop toward 0.30
    whipsaw_stops = [
        {
            "trade_id": f"whip-{i}",
            "symbol": sym,
            "exit_date": exit_date,
            "exit_price": 80.0,  # +25% rebound to 100.0 (> +10%) -> STOP_LOSS_WHIPSAW
            "pnl": -100.0,
            "return_pct": -0.15,
        }
        for i in range(4)
    ]
    learner_whip = AdaptiveQuantLearner(cfg)
    assert learner_whip.state.dynamic_stop_pct == cfg.stop_loss_min_pct

    early_pms, early_evs = learner_whip.evaluate_matured_stops(
        too_early_date, whipsaw_stops, panel
    )
    assert early_pms == []
    assert early_evs == []

    whip_pms, whip_evs = learner_whip.evaluate_matured_stops(
        mature_date, whipsaw_stops, panel
    )
    assert len(whip_pms) == 4
    assert all(pm.category == "STOP_LOSS_WHIPSAW" for pm in whip_pms)
    assert learner_whip.state.whipsaw_count == 4
    assert learner_whip.state.true_save_count == 0
    assert STOP_BOUNDS[0] <= learner_whip.state.dynamic_stop_pct <= STOP_BOUNDS[1]
    assert learner_whip.state.dynamic_stop_pct == STOP_BOUNDS[1]
    assert len(whip_evs) == 1 and whip_evs[0].event_type == "STOP_ADAPTATION"

    # 2. Verify 4 true crash saves tighten dynamic_stop_pct toward 0.22
    save_stops = [
        {
            "trade_id": f"save-{i}",
            "symbol": sym,
            "exit_date": exit_date,
            "exit_price": 120.0,  # -16.7% drop to 100.0 (< -5%) -> TRUE_CRASH_SAVE
            "pnl": -90.0,
            "return_pct": -0.12,
        }
        for i in range(4)
    ]
    learner_save = AdaptiveQuantLearner(cfg)
    save_pms, save_evs = learner_save.evaluate_matured_stops(
        mature_date, save_stops, panel
    )
    assert len(save_pms) == 4
    assert all(pm.category == "TRUE_CRASH_SAVE" for pm in save_pms)
    assert learner_save.state.true_save_count == 4
    assert learner_save.state.whipsaw_count == 0
    assert STOP_BOUNDS[0] <= learner_save.state.dynamic_stop_pct <= STOP_BOUNDS[1]
    assert learner_save.state.dynamic_stop_pct == STOP_BOUNDS[0]
    assert len(save_evs) == 1 and save_evs[0].event_type == "STOP_ADAPTATION"


def test_symbol_loss_streak_penalty_and_reset(tmp_path: Path) -> None:
    learner = AdaptiveQuantLearner(_make_config(tmp_path))

    # First loss: streak = 1 -> no penalty yet
    learner.record_closed_trade(
        trade_id="tr-1",
        symbol="NVDA",
        exit_date="2025-01-10",
        exit_reason="STOP_LOSS",
        pnl=-150.0,
        return_pct=-0.12,
    )
    assert learner.get_symbol_penalty("NVDA", "2025-01-15") == 0.0

    # Second consecutive loss within 180 days: streak = 2 -> negative penalty < 0
    learner.record_closed_trade(
        trade_id="tr-2",
        symbol="NVDA",
        exit_date="2025-03-01",
        exit_reason="REBALANCE_EXIT",
        pnl=-80.0,
        return_pct=-0.06,
    )
    penalty = learner.get_symbol_penalty("NVDA", "2025-03-05")
    assert penalty < 0.0

    # Subsequent profitable exit resets streak and penalty to 0.0
    learner.record_closed_trade(
        trade_id="tr-3",
        symbol="NVDA",
        exit_date="2025-03-20",
        exit_reason="REBALANCE_EXIT",
        pnl=210.0,
        return_pct=0.14,
    )
    assert learner.get_symbol_penalty("NVDA", "2025-03-25") == 0.0


def test_quarterly_ic_keeps_factor_weights_bounded_and_normalized(tmp_path: Path) -> None:
    panel, sector_map, dates = _build_synthetic_panel(n_stocks=30, n_days=460, seed=202)
    learner = AdaptiveQuantLearner(_make_config(tmp_path))

    # Run two sequential quarterly IC updates spaced >= 63 trading days apart
    ev1 = learner.update_quarterly_ic(dates[350].strftime("%Y-%m-%d"), panel, sector_map)
    assert ev1 is not None
    assert ev1.event_type == "QUARTERLY_IC_UPDATE"

    # Immediate call before 63 trading days elapsed must be skipped
    assert learner.update_quarterly_ic(dates[360].strftime("%Y-%m-%d"), panel, sector_map) is None

    ev2 = learner.update_quarterly_ic(dates[420].strftime("%Y-%m-%d"), panel, sector_map)
    assert ev2 is not None

    weights = learner.state.factor_weights
    assert len(weights) == 4
    assert abs(sum(weights) - 1.0) < 1e-9
    for w, (lo, hi) in zip(weights, FACTOR_BOUNDS):
        assert lo - 1e-9 <= w <= hi + 1e-9


def test_sqlite_learner_persistence_and_web_overview_payload(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    broker = LocalPaperBroker(cfg)

    state = LearnerState(
        factor_weights=(0.52, 0.28, 0.14, 0.06),
        dynamic_stop_pct=0.275,
        whipsaw_count=3,
        true_save_count=1,
        total_postmortems=4,
        symbol_loss_streaks={"AMD": (2, "2026-01-10")},
        ic_history=[[0.12, 0.08, 0.03, -0.02]],
        last_learn_date="2026-01-05",
        updated_at="2026-01-15T12:00:00+00:00",
    )
    broker.save_learner_state(state)
    loaded = broker.load_learner_state()
    assert loaded is not None
    assert loaded.factor_weights == state.factor_weights
    assert loaded.dynamic_stop_pct == state.dynamic_stop_pct
    assert loaded.whipsaw_count == state.whipsaw_count
    assert loaded.true_save_count == state.true_save_count
    assert loaded.total_postmortems == state.total_postmortems
    assert loaded.symbol_loss_streaks == state.symbol_loss_streaks
    assert loaded.ic_history == state.ic_history
    assert loaded.last_learn_date == state.last_learn_date

    # Insert initial pending postmortem then upsert same trade_id with matured evaluation
    pm_initial = TradePostMortem(
        trade_id="trade-stop-42",
        symbol="AMD",
        exit_date="2025-12-10",
        exit_reason="STOP_LOSS",
        pnl=-110.0,
        return_pct=-0.11,
        post_21d_return=None,
        category="PENDING_STOP_EVAL",
        lesson="Pending 21d evaluation.",
        evaluated_at="2025-12-10T21:00:00+00:00",
    )
    pm_matured = TradePostMortem(
        trade_id="trade-stop-42",
        symbol="AMD",
        exit_date="2025-12-10",
        exit_reason="STOP_LOSS",
        pnl=-110.0,
        return_pct=-0.11,
        post_21d_return=0.145,
        category="STOP_LOSS_WHIPSAW",
        lesson="Rebounded +14.5% after 21 bars.",
        evaluated_at="2026-01-14T21:00:00+00:00",
    )
    broker.record_postmortem(pm_initial)
    broker.record_postmortem(pm_matured)

    pms = broker.get_recent_postmortems(limit=10)
    assert len(pms) == 1
    assert pms[0]["trade_id"] == "trade-stop-42"
    assert pms[0]["category"] == "STOP_LOSS_WHIPSAW"
    assert pms[0]["post_21d_return"] == 0.145

    ev = LearningEvent(
        timestamp="2026-01-14",
        event_type="STOP_ADAPTATION",
        summary="Adjusted dynamic stop to 27.5%",
        details_json=json.dumps({"old_stop_pct": 0.25, "new_stop_pct": 0.275}),
    )
    broker.record_learning_event(ev)
    events = broker.get_recent_learning_events(limit=10)
    assert len(events) == 1
    assert events[0]["event_type"] == "STOP_ADAPTATION"

    overview = build_overview_payload(cfg, start_monotonic=0.0)
    assert "learning" in overview
    learning = overview["learning"]
    assert learning["source"] == "live_db"
    assert learning["factor_weights"] == [0.52, 0.28, 0.14, 0.06]
    assert learning["dynamic_stop_pct"] == 0.275
    assert len(learning["postmortems"]) == 1
    assert learning["postmortems"][0]["trade_id"] == "trade-stop-42"
    assert len(learning["events"]) == 1
    assert learning["events"][0]["event_type"] == "STOP_ADAPTATION"
