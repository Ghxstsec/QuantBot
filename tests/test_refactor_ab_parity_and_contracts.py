"""Offline deterministic parity, temporal-order, metrics, and artifact-schema tests (Pass 1: A & B)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quantbot.arena import (
    ArenaDaemon,
    effective_strategy_config,
    inspect_hybrid_backtest_vs_arena_paper_diff,
    run_arena_backtest,
    run_strategy_backtest,
)
from quantbot.backtest import (
    ARTIFACT_SCHEMA_VERSION,
    STOP_EVALUATION_TIMING,
    StopLossPolicy,
    compute_metrics,
    run_backtest,
    run_equal_weight_stock_baseline,
    run_full_evaluation,
    run_portfolio_simulation,
)
from quantbot.broker import AlpacaPaperBroker
from quantbot.config import (
    SECTOR_MAP,
    UNIVERSE_STOCKS,
    StrategyConfig,
    compute_sell_reg_fee,
)
from quantbot.learner import AdaptiveQuantLearner
from quantbot.models import NonEquityInstrumentError
from quantbot.report import generate_html_report
from quantbot.web_panel import _read_arena_data, build_overview_payload

_BASELINE_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "baseline_f9fbd89.json"


def _build_baseline_panel(
    n_stocks: int = 24,
    n_days: int = 460,
    seed: int = 2026,
    start_date: str = "2023-01-02",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, str]]:
    """Rebuild the exact deterministic synthetic panel recorded in baseline_f9fbd89.json."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    by_sec: dict[str, list[str]] = {}
    for s in UNIVERSE_STOCKS:
        by_sec.setdefault(s.sector, []).append(s.symbol)
    symbols: list[str] = []
    idx = 0
    while len(symbols) < n_stocks:
        for syms in by_sec.values():
            if idx < len(syms):
                symbols.append(syms[idx])
                if len(symbols) >= n_stocks:
                    break
        idx += 1
    sector_map = {s: SECTOR_MAP[s] for s in symbols}
    panel: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        drift = np.full(n_days, 0.00035 + (i % 10) * 0.00012)
        if i == 0:
            drift[275:290] = -0.025
        noise = rng.normal(0.0, 0.011, size=n_days)
        close = np.maximum(15.0, 100.0 * np.exp(np.cumsum(drift + noise)))
        open_px = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
        spread = np.abs(rng.normal(0.006, 0.002, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        volume = 1_500_000.0 + rng.uniform(0.0, 300_000.0, size=n_days)
        panel[sym] = pd.DataFrame(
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
    bclose = 4000.0 * np.exp(np.cumsum(np.full(n_days, 0.0004)))
    bench = pd.DataFrame(
        {
            "open": bclose * 0.999,
            "high": bclose * 1.005,
            "low": bclose * 0.995,
            "close": bclose,
            "raw_close": bclose,
            "volume": np.full(n_days, 1e7),
        },
        index=dates,
    )
    return panel, bench, sector_map


def _eq_sha16(eq: pd.Series) -> str:
    return hashlib.sha256(",".join(f"{float(v):.8f}" for v in eq.to_numpy()).encode()).hexdigest()[:16]


def _make_cfg(tmp_path: Path, **overrides: Any) -> StrategyConfig:
    cfg = StrategyConfig(
        initial_capital=float(overrides.pop("initial_capital", 3_000.0)),
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_trading.db",
        log_path=tmp_path / "data" / "quantbot.log",
        **overrides,
    )
    cfg.ensure_dirs()
    return cfg


def test_baseline_parity_against_f9fbd89_fixture() -> None:
    baseline = json.loads(_BASELINE_FIXTURE_PATH.read_text(encoding="utf-8"))
    spec = baseline["fixture_spec"]
    panel, bench, sector_map = _build_baseline_panel(
        n_stocks=spec["n_stocks"],
        n_days=spec["n_days"],
        seed=spec["seed"],
        start_date=spec["start_date"],
    )
    cfg = StrategyConfig(initial_capital=spec["initial_capital"])

    res_hybrid = run_backtest(
        panel=panel,
        benchmark_df=bench,
        sector_map=sector_map,
        config=cfg,
        enable_learning=True,
    )
    res_mom = run_strategy_backtest(
        "pure_momentum",
        panel=panel,
        benchmark_df=bench,
        sector_map=sector_map,
        config=cfg,
    )
    res_ew = run_equal_weight_stock_baseline(
        panel=panel,
        sector_map=sector_map,
        config=cfg,
        start_date=res_hybrid["metrics"].start_date,
        end_date=res_hybrid["metrics"].end_date,
    )

    for key, res in (
        ("hybrid_alpha", res_hybrid),
        ("pure_momentum", res_mom),
        ("equal_weight_stocks", res_ew),
    ):
        ref = baseline["runs"][key]
        eq = res["equity_curve"]
        m = res["metrics"]
        assert len(eq) == ref["n_sessions"]
        assert [pd.Timestamp(d).strftime("%Y-%m-%d") for d in eq.index] == ref["dates"]
        assert np.allclose(eq.to_numpy(dtype=float), np.array(ref["nav"], dtype=float), atol=1e-9, rtol=0.0)
        assert _eq_sha16(eq) == ref["eq_sha16"]
        assert m.total_trades == ref["metrics"]["total_trades"]
        assert math.isclose(m.annual_turnover or 0.0, ref["annual_turnover"], rel_tol=0.0, abs_tol=1e-9)
        assert m.total_orders >= m.total_fills
        assert m.total_fills > m.total_trades
        assert m.closed_trades <= m.total_trades
        for tr, ref_tr in zip(res["trades"], ref["trades"]):
            assert tr["symbol"] == ref_tr["symbol"]
            assert tr["exit_date"] == ref_tr["exit_date"]
            assert math.isclose(tr["pnl"], ref_tr["pnl"], abs_tol=1e-9)

    ref_ls = baseline["runs"]["hybrid_alpha"]["learner_state"]
    ls = res_hybrid["learner_state"]
    assert ls is not None
    assert np.allclose(list(ls.factor_weights), ref_ls["factor_weights"], atol=1e-12)
    assert math.isclose(ls.dynamic_stop_pct, ref_ls["dynamic_stop_pct"], abs_tol=1e-12)
    assert ls.whipsaw_count == ref_ls["whipsaw_count"]
    assert ls.true_save_count == ref_ls["true_save_count"]
    assert ls.total_postmortems == ref_ls["total_postmortems"]
    assert {k: [int(v[0]), str(v[1])] for k, v in ls.symbol_loss_streaks.items()} == ref_ls["symbol_loss_streaks"]
    assert ls.last_learn_date == ref_ls["last_learn_date"]
    assert len(res_hybrid["postmortems"]) == baseline["runs"]["hybrid_alpha"]["postmortems_count"]
    assert len(res_hybrid["learning_events"]) == baseline["runs"]["hybrid_alpha"]["learning_events_count"]


def test_temporal_order_close_signal_next_open_fill_and_sells_before_buys() -> None:
    panel, bench, sector_map = _build_baseline_panel(n_stocks=24, n_days=460, seed=2026)
    cfg = StrategyConfig(initial_capital=3_000.0, base_slippage_bps=10.0)
    res = run_backtest(
        panel=panel,
        benchmark_df=bench,
        sector_map=sector_map,
        config=cfg,
        enable_learning=False,
    )
    fills = res["fills"]
    assert len(fills) > 0
    slip = cfg.base_slippage_bps / 10_000.0

    by_exec_date: dict[str, list[dict[str, Any]]] = {}
    for f in fills:
        # Signal evaluated at close[t] must strictly execute on a later date > t
        assert f["execution_date"] > f["signal_date"]
        if f["side"] == "BUY":
            assert math.isclose(f["fill_price"], f["open_price"] * (1.0 + slip), rel_tol=1e-12)
            assert f["fee"] == 0.0
        else:
            expected_fill = f["open_price"] * (1.0 - slip)
            expected_fee = compute_sell_reg_fee(f["quantity"], expected_fill)
            assert math.isclose(f["fill_price"], expected_fill, rel_tol=1e-12)
            assert math.isclose(f["fee"], expected_fee, rel_tol=1e-12)
        by_exec_date.setdefault(f["execution_date"], []).append(f)

    # On every rebalance date with both sells and buys, all sells execute before any buy
    saw_both = False
    for day_fills in by_exec_date.values():
        sides = [f["side"] for f in day_fills]
        if "SELL" in sides and "BUY" in sides:
            saw_both = True
            last_sell = max(i for i, s in enumerate(sides) if s == "SELL")
            first_buy = min(i for i, s in enumerate(sides) if s == "BUY")
            assert last_sell < first_buy
    assert saw_both


def test_missing_open_explicit_policies(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    df = pd.DataFrame(
        {
            "open": [100.0, np.nan, 102.0, 103.0, 104.0, 105.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            "close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "raw_close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "volume": [1_000_000.0] * 6,
        },
        index=dates,
    )
    panel = {"AAPL": df}
    sector_map = {"AAPL": "Technology"}
    cfg = _make_cfg(tmp_path, base_slippage_bps=0.0)

    def _buy_once_at_day0(
        _dt: pd.Timestamp,
        day_idx: int,
        _panel: dict[str, pd.DataFrame],
        _holdings: set[str],
        _learner: AdaptiveQuantLearner | None,
    ) -> tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None]:
        return ({"AAPL": 1.0} if day_idx == 0 else {}), None, None

    res_expire = run_portfolio_simulation(
        panel=panel,
        benchmark_df=None,
        sector_map=sector_map,
        config=cfg,
        target_weights_fn=_buy_once_at_day0,
        name="expire_test",
        rebalance_every_n_days=99,
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=False),
        missing_open_policy="expire",
    )
    assert res_expire["orders"][0]["status"] == "EXPIRED_MISSING_OPEN"
    assert res_expire["orders"][0]["status_reason"] != ""
    assert res_expire["fills"] == []

    res_reject = run_portfolio_simulation(
        panel=panel,
        benchmark_df=None,
        sector_map=sector_map,
        config=cfg,
        target_weights_fn=_buy_once_at_day0,
        name="reject_test",
        rebalance_every_n_days=99,
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=False),
        missing_open_policy="reject",
    )
    assert res_reject["orders"][0]["status"] == "REJECTED_MISSING_OPEN"
    assert res_reject["fills"] == []

    res_retry = run_portfolio_simulation(
        panel=panel,
        benchmark_df=None,
        sector_map=sector_map,
        config=cfg,
        target_weights_fn=_buy_once_at_day0,
        name="retry_test",
        rebalance_every_n_days=99,
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=False),
        missing_open_policy="retry_next_session",
    )
    statuses = [o["status"] for o in res_retry["orders"]]
    # Requested 30 shares at day-0 close (100.0); day-2 open (102.0) cash-caps fill at 3000/102 -> PARTIAL
    assert statuses == ["CARRIED", "PARTIAL"]
    assert len(res_retry["fills"]) == 1
    assert res_retry["fills"][0]["execution_date"] == dates[2].strftime("%Y-%m-%d")
    assert res_retry["fills"][0]["open_price"] == 102.0
    assert math.isclose(res_retry["fills"][0]["quantity"], 3_000.0 / 102.0, rel_tol=1e-12)


def test_close_stop_not_intraday_and_gap_semantics(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    # Day 0 close=100 -> buy at Day 1 open=100 (peak=100).
    # Day 2 dips intrabar low=60 (way below 80 stop!) BUT closes at 95 -> NO stop may trigger!
    # Day 3 closes at 75 (< 80 stop) -> triggers close-evaluated stop!
    # Day 4 gaps down open=55 -> fills at 55 (NOT impossible stop_level ~80)!
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 99.0, 94.0, 55.0, 56.0],
            "high": [101.0, 101.0, 100.0, 95.0, 58.0, 57.0],
            "low": [99.0, 99.0, 60.0, 74.0, 54.0, 55.0],
            "close": [100.0, 100.0, 95.0, 75.0, 56.0, 56.0],
            "raw_close": [100.0, 100.0, 95.0, 75.0, 56.0, 56.0],
            "volume": [1_000_000.0] * 6,
        },
        index=dates,
    )
    cfg = _make_cfg(tmp_path, base_slippage_bps=0.0)

    def _buy_and_hold(
        _dt: pd.Timestamp,
        _day_idx: int,
        _panel: dict[str, pd.DataFrame],
        _holdings: set[str],
        _learner: AdaptiveQuantLearner | None,
    ) -> tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None]:
        return {"AAPL": 1.0}, None, None

    res = run_portfolio_simulation(
        panel={"AAPL": df},
        benchmark_df=None,
        sector_map={"AAPL": "Technology"},
        config=cfg,
        target_weights_fn=_buy_and_hold,
        name="stop_gap_test",
        rebalance_every_n_days=99,
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=True, stop_loss_pct=0.20, atr_mult=0.5, cooldown_days=5),
    )
    assert res["stop_evaluation_timing"] == STOP_EVALUATION_TIMING
    stop_trades = [t for t in res["trades"] if t["reason"] == "STOP_LOSS"]
    assert len(stop_trades) == 1
    st = stop_trades[0]
    assert st["signal_date"] == dates[3].strftime("%Y-%m-%d")
    assert st["exit_date"] == dates[4].strftime("%Y-%m-%d")
    assert st["stop_evaluation_timing"] == STOP_EVALUATION_TIMING
    assert st["stop_trigger_price"] == pytest.approx(80.0)
    # Must fill at gapped next-open (55.0), NEVER at the higher stop trigger (80.0)
    assert st["exit_price"] == pytest.approx(55.0)
    assert st["is_full_exit"] is True


def test_hybrid_config_diff_backtest_vs_arena_paper(tmp_path: Path) -> None:
    custom_cfg = _make_cfg(
        tmp_path,
        top_k=6,
        rebalance_every_n_days=15,
        stop_loss_min_pct=0.22,
    )
    diff = inspect_hybrid_backtest_vs_arena_paper_diff(custom_cfg)
    assert set(diff["legacy_config_diffs_fixed"].keys()) == {
        "top_k",
        "rebalance_every_n_days",
        "stop_loss_min_pct",
    }
    assert diff["config_fields_diff"] == {}
    assert len(diff["execution_and_signal_diffs"]) >= 5

    daemon = ArenaDaemon(custom_cfg)
    hyb_cfg = daemon.configs["hybrid_alpha"]
    assert hyb_cfg.top_k == 6
    assert hyb_cfg.rebalance_every_n_days == 15
    assert hyb_cfg.stop_loss_min_pct == 0.22

    # Non-Hybrid strategies keep their StrategyProfile parameters
    mom_cfg = effective_strategy_config(custom_cfg, "pure_momentum")
    assert mom_cfg.top_k == 6
    assert mom_cfg.rebalance_every_n_days == 21
    assert mom_cfg.stop_loss_min_pct == 0.28

    # Live 'trailing_stop' exit reason must now match backtest 'STOP_LOSS' in learner
    learner = AdaptiveQuantLearner(custom_cfg)
    pm1 = learner.record_closed_trade(
        trade_id="live-stop-1",
        symbol="NVDA",
        exit_date="2025-02-01",
        exit_reason="trailing_stop",
        pnl=-100.0,
        return_pct=-0.10,
    )
    assert pm1.category == "PENDING_STOP_EVAL"
    assert learner.state.symbol_loss_streaks["NVDA"] == (1, "2025-02-01")


def test_compute_metrics_null_states_and_orders_fills_trades_separation() -> None:
    # 1. Empty series
    m_empty = compute_metrics("empty", pd.Series(dtype=float), [], 0.0)
    assert m_empty.metric_status == "INSUFFICIENT_DATA"
    assert m_empty.cagr is None
    assert m_empty.sharpe is None
    assert m_empty.sortino is None
    assert m_empty.calmar is None
    assert m_empty.win_rate is None
    assert m_empty.profit_factor is None
    assert m_empty.null_reasons["sharpe"] == "empty_or_all_nan_equity_curve"

    # 2. All-NaN series
    idx = pd.bdate_range("2024-01-02", periods=5)
    m_nan = compute_metrics("all_nan", pd.Series([np.nan] * 5, index=idx), [], 0.0)
    assert m_nan.metric_status == "INSUFFICIENT_DATA"
    assert m_nan.total_return is None
    assert m_nan.max_drawdown is None
    assert m_nan.null_reasons["cagr"] == "empty_or_all_nan_equity_curve"

    # 3. Constant NAV series
    m_const = compute_metrics("const", pd.Series([3000.0] * 10, index=pd.bdate_range("2024-01-02", periods=10)), [], 0.0)
    assert m_const.metric_status == "DEGENERATE_SERIES"
    assert m_const.cagr == 0.0
    assert m_const.ann_vol == 0.0
    assert m_const.max_drawdown == 0.0
    assert m_const.sharpe is None and m_const.null_reasons["sharpe"] == "zero_return_volatility"
    assert m_const.sortino is None and m_const.null_reasons["sortino"] == "zero_downside_deviation"
    assert m_const.calmar is None and m_const.null_reasons["calmar"] == "zero_max_drawdown"
    assert m_const.win_rate is None and m_const.null_reasons["win_rate"] == "no_closed_or_sell_trades"
    assert m_const.profit_factor is None and m_const.null_reasons["profit_factor"] == "no_closed_or_sell_trades"

    # 4. No losing trades -> profit_factor must be None (NOT 99.99)
    trades_win_only = [
        {"pnl": 50.0, "is_full_exit": False},
        {"pnl": 120.0, "is_full_exit": True},
    ]
    nav_vals = pd.Series([100.0, 110.0, 99.0, 120.0], index=pd.bdate_range("2024-01-02", periods=4))
    m_num = compute_metrics(
        "hand_verified",
        nav_vals,
        trades_win_only,
        turnover_dollars=200.0,
        total_orders=5,
        total_fills=4,
    )
    assert m_num.metric_status == "OK"
    assert m_num.win_rate == 1.0
    assert m_num.profit_factor is None
    assert m_num.null_reasons["profit_factor"] == "no_losing_trades_zero_gross_loss"
    assert m_num.total_orders == 5
    assert m_num.total_fills == 4
    assert m_num.total_trades == 2
    assert m_num.closed_trades == 1

    # Hand-verified exact formulas (252 base, rf=0, ddof=1, all-obs Sortino)
    rets = np.array([0.10, -0.10, 21.0 / 99.0])
    expected_cagr = (120.0 / 100.0) ** (252.0 / 3.0) - 1.0
    expected_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0))
    expected_mean_ann = float(np.mean(rets) * 252.0)
    expected_sharpe = expected_mean_ann / expected_vol
    expected_ddev = math.sqrt(np.mean(np.minimum(0.0, rets) ** 2) * 252.0)
    expected_sortino = expected_mean_ann / expected_ddev
    expected_mdd = 99.0 / 110.0 - 1.0
    expected_calmar = expected_cagr / abs(expected_mdd)
    expected_turnover = 0.5 * 200.0 / (float(nav_vals.mean()) * (3.0 / 252.0))

    assert math.isclose(m_num.cagr or 0.0, expected_cagr, rel_tol=1e-12)
    assert math.isclose(m_num.ann_vol or 0.0, expected_vol, rel_tol=1e-12)
    assert math.isclose(m_num.sharpe or 0.0, expected_sharpe, rel_tol=1e-12)
    assert math.isclose(m_num.sortino or 0.0, expected_sortino, rel_tol=1e-12)
    assert math.isclose(m_num.max_drawdown or 0.0, expected_mdd, rel_tol=1e-12)
    assert math.isclose(m_num.calmar or 0.0, expected_calmar, rel_tol=1e-12)
    assert math.isclose(m_num.annual_turnover or 0.0, expected_turnover, rel_tol=1e-12)


def test_versioned_panel_artifacts_and_no_second_metric_engine(tmp_path: Path) -> None:
    panel, bench, sector_map = _build_baseline_panel(n_stocks=24, n_days=310, seed=99)
    cfg = _make_cfg(tmp_path)

    run_full_evaluation(panel, bench, sector_map, cfg)
    run_arena_backtest(panel, bench, sector_map, cfg, macro_panel={})

    for fname in ("backtest_metrics.json", "arena_metrics.json"):
        data = json.loads((cfg.reports_dir / fname).read_text(encoding="utf-8"))
        assert data["schema_version"] == ARTIFACT_SCHEMA_VERSION
        assert data["run_id"]
        assert data["git_commit"]
        assert {"start_date", "end_date", "n_sessions"} <= set(data["date_range"].keys())
        assert "initial_capital" in data["effective_config"]
        assert "equity_panel" in data["data_sources"]
        assert "missing_open_policy" in data["coverage_status"]
        assert data["formulas"]["annualization_sessions"] == 252
        # 10% hurdle is deterministic zero-vol -> Sharpe/Calmar must be explicit null
        assert data["metrics"]["hurdle_10pct"]["sharpe"] is None
        assert data["metrics"]["hurdle_10pct"]["calmar"] is None
        assert data["metrics"]["hurdle_10pct"]["null_reasons"]["sharpe"] == "zero_return_volatility"

    # HTML report renders cleanly with null metrics
    html_path = generate_html_report(cfg)
    assert html_path.is_file()

    # Inject sentinel into JSON and confirm web_panel surfaces it verbatim (zero recomputation)
    bt_path = cfg.reports_dir / "backtest_metrics.json"
    bt_json = json.loads(bt_path.read_text(encoding="utf-8"))
    bt_json["metrics"]["base"]["sharpe"] = 123.456789
    bt_path.write_text(json.dumps(bt_json), encoding="utf-8")

    ar_path = cfg.reports_dir / "arena_metrics.json"
    ar_json = json.loads(ar_path.read_text(encoding="utf-8"))
    ar_json["metrics"]["hybrid_alpha"]["sharpe"] = None
    ar_json["metrics"]["hybrid_alpha"]["null_reasons"]["sharpe"] = "sentinel_null_reason"
    ar_path.write_text(json.dumps(ar_json), encoding="utf-8")

    ov = build_overview_payload(cfg, start_monotonic=0.0)
    assert ov["backtest"]["schema_version"] == ARTIFACT_SCHEMA_VERSION
    assert ov["backtest"]["metrics"]["base"]["sharpe"] == 123.456789
    assert ov["backtest"]["formulas"]["risk_free_rate_annual"] == 0.0

    ar = _read_arena_data(cfg)
    assert ar["schema_version"] == ARTIFACT_SCHEMA_VERSION
    hyb_row = next(r for r in ar["leaderboard"] if r["strategy_id"] == "hybrid_alpha")
    assert hyb_row["sharpe"] is None
    assert hyb_row["null_reasons"]["sharpe"] == "sentinel_null_reason"
    assert hyb_row["total_orders"] >= hyb_row["total_fills"]


def test_guards_intact_etf_and_paper_only(tmp_path: Path) -> None:
    assert AlpacaPaperBroker.BASE_URL == "https://paper-api.alpaca.markets"
    cfg = _make_cfg(tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame(
        {
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.0] * 5,
            "raw_close": [100.0] * 5,
            "volume": [1_000_000.0] * 5,
        },
        index=dates,
    )
    for blocked in ("SPY", "QQQ", "^GSPC"):
        with pytest.raises(NonEquityInstrumentError):
            run_backtest({blocked: df}, None, {blocked: "ETF"}, cfg)
        with pytest.raises(NonEquityInstrumentError):
            run_equal_weight_stock_baseline({blocked: df}, {blocked: "ETF"}, cfg)
        with pytest.raises(NonEquityInstrumentError):
            run_strategy_backtest("pure_momentum", {blocked: df}, None, {blocked: "ETF"}, cfg)
        with pytest.raises(NonEquityInstrumentError):
            run_portfolio_simulation(
                panel={blocked: df},
                benchmark_df=None,
                sector_map={blocked: "ETF"},
                config=cfg,
                target_weights_fn=lambda *_: ({}, None, None),
                name="guard_test",
            )
