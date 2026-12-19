"""Offline deterministic tests for prospective EW paper controls and daily audit snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantbot import arena as arena_mod
from quantbot.arena import (
    DAILY_SNAPSHOT_CUTOFF_POLICY,
    ArenaDaemon,
    get_arena_live_status,
)
from quantbot.broker import AlpacaPaperBroker, LocalPaperBroker
from quantbot.calendar_us import NY_TZ
from quantbot.cli import build_parser
from quantbot.config import StrategyConfig
from quantbot.macro import MACRO_SYMBOLS, MacroEvaluationResult, MacroSnapshot
from quantbot.models import NewsRiskSummary, NonEquityInstrumentError, Order, Quote
from quantbot.strategies import (
    CONTROL_STRATEGY_PROFILES,
    STRATEGY_PROFILES,
    EqualWeight15Strategy,
    EqualWeightUniverseControlStrategy,
    MacroOrderflowGammaStrategy,
    compute_equal_weight_eligible_weights,
    strategy_db_path,
)


def _make_daily_df(
    dates: pd.DatetimeIndex,
    base_price: float = 100.0,
    drift: float = 0.0005,
    volume: float = 1_500_000.0,
) -> pd.DataFrame:
    n = len(dates)
    close = base_price * np.exp(np.cumsum(np.full(n, drift)))
    open_px = close * 0.998
    high = close * 1.01
    low = close * 0.99
    return pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, volume),
        },
        index=dates,
    )


def _make_panel(
    symbols: list[str],
    n_days: int = 270,
    end: str = "2025-06-16",
    price_overrides: dict[str, float] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str], str]:
    dates = pd.bdate_range(end=end, periods=n_days)
    sectors = ["Technology", "Financials", "Healthcare", "Industrials", "Energy", "Consumer Staples"]
    overrides = price_overrides or {}
    panel: dict[str, pd.DataFrame] = {}
    sector_map: dict[str, str] = {}
    for idx, sym in enumerate(symbols):
        base = overrides.get(sym, 80.0 + idx * 10.0)
        panel[sym] = _make_daily_df(dates, base_price=base, drift=0.0004 + (idx % 3) * 0.0002)
        sector_map[sym] = sectors[idx % len(sectors)]
    return panel, sector_map, dates[-1].strftime("%Y-%m-%d")


def _make_macro_panel(dates: pd.DatetimeIndex, *, vix_level: float = 16.0) -> dict[str, pd.Series]:
    n = len(dates)
    return {
        "^VIX": pd.Series(np.full(n, vix_level), index=dates),
        "^VIX3M": pd.Series(np.full(n, max(vix_level + 2.0, 19.0)), index=dates),
        "^TNX": pd.Series(np.full(n, 4.1), index=dates),
        "^IRX": pd.Series(np.full(n, 3.8), index=dates),
        "DX-Y.NYB": pd.Series(np.full(n, 102.0), index=dates),
        "GC=F": pd.Series(np.full(n, 2100.0), index=dates),
        "HG=F": pd.Series(np.full(n, 4.2), index=dates),
        "CL=F": pd.Series(np.full(n, 74.0), index=dates),
    }


def _make_config(tmp_path: Path, initial_capital: float = 3000.0) -> StrategyConfig:
    return StrategyConfig(
        initial_capital=initial_capital,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_hybrid.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )


class _FakeProvider:
    def __init__(self, panel: dict[str, pd.DataFrame], extra_quotes: dict[str, Quote] | None = None) -> None:
        self.panel = panel
        self.extra_quotes = extra_quotes or {}

    def fetch_universe_panel(self, symbols: list[str], refresh: bool = False) -> dict[str, pd.DataFrame]:
        del refresh
        return {s: self.panel[s] for s in symbols if s in self.panel}

    def fetch_live_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        out: dict[str, Quote] = {}
        for s in symbols:
            if s in self.extra_quotes:
                out[s] = self.extra_quotes[s]
            elif s in self.panel and not self.panel[s].empty:
                px = float(self.panel[s]["close"].iloc[-1])
                out[s] = Quote(symbol=s, price=px, timestamp="2025-06-16T15:55:00+00:00", instrument_type="EQUITY")
        return out


class _FakeNewsAnalyzer:
    def __init__(self, risks: dict[str, NewsRiskSummary] | None = None) -> None:
        self.risks = risks or {}

    def fetch_batch_news_risk(self, symbols: list[str]) -> dict[str, NewsRiskSummary]:
        return {s: self.risks[s] for s in symbols if s in self.risks}


class _FakeMacroProvider:
    def __init__(self, macro_panel: dict[str, pd.Series]) -> None:
        self.macro_panel = macro_panel
        self.calls = 0

    def fetch_macro_panel(self, range_str: str = "10y", force_refresh: bool = False) -> dict[str, pd.Series]:
        del range_str, force_refresh
        self.calls += 1
        return dict(self.macro_panel)


class _FakeGammaAnalyzer:
    def fetch_batch_gamma(self, symbols: list[str], spot_map: dict[str, float] | None = None) -> dict:
        del symbols, spot_map
        return {}

    def fetch_intraday_5m(self, symbol: str) -> pd.DataFrame:
        del symbol
        return pd.DataFrame()


def _make_fixed_macro_eval(as_of_date: str, budget: float, regime: str = "RATE_SHOCK") -> MacroEvaluationResult:
    snap = MacroSnapshot(
        date=as_of_date,
        regime=regime,
        vix=22.0,
        vix3m=24.0,
        vix_term_ratio=22.0 / 24.0,
        tnx_10y=4.8,
        irx_3m=4.0,
        yield_curve_10y_3m=0.8,
        tnx_change_63d_bps=75.0,
        dxy=104.0,
        dxy_trend_126d=0.01,
        gold=2100.0,
        copper=4.2,
        copper_gold_trend_126d=-0.01,
        wti_oil=76.0,
        macro_score=-0.25,
        risk_budget_mult=budget,
        sector_tilts={},
        summary_es="synthetic test macro snapshot",
    )
    return MacroEvaluationResult(
        snapshot=snap,
        available_symbols=MACRO_SYMBOLS,
        missing_symbols=(),
        status="OK",
        fallback_used=False,
        observed_budget_mult=budget,
        note="synthetic test macro OK",
    )


def test_ew_controls_budget_1_00_and_0_60_and_distinct_from_ew15(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    syms4 = ["AAPL", "MSFT", "NVDA", "JPM"]
    panel4, s_map4, as_of = _make_panel(syms4, price_overrides={"PENNY": 2.0})
    panel4["PENNY"] = _make_daily_df(panel4["AAPL"].index, base_price=2.0, drift=0.0)
    s_map4["PENNY"] = "Energy"

    red_news = {
        "AAPL": NewsRiskSummary(
            symbol="AAPL",
            score=-0.9,
            red_flag=True,
            headline_count=2,
            alerts=[],
        )
    }

    ctrl_a = EqualWeightUniverseControlStrategy(cfg, use_macro_budget=False)
    ctrl_b = EqualWeightUniverseControlStrategy(cfg, use_macro_budget=True)

    tgt_a = ctrl_a.compute_signals(as_of, panel4, s_map4, news_risks=red_news, macro_budget_override=0.60)
    tgt_b_100 = ctrl_b.compute_signals(as_of, panel4, s_map4, news_risks=red_news, macro_budget_override=1.00)
    tgt_b_060 = ctrl_b.compute_signals(as_of, panel4, s_map4, news_risks=red_news, macro_budget_override=0.60)

    assert sorted(tgt_a.weights.keys()) == sorted(syms4)
    assert sorted(tgt_b_100.weights.keys()) == sorted(syms4)
    assert sorted(tgt_b_060.weights.keys()) == sorted(syms4)
    assert "PENNY" not in tgt_a.weights
    assert "PENNY" not in tgt_b_060.weights

    assert tgt_a.gross_exposure == pytest.approx(1.0)
    assert tgt_b_100.gross_exposure == pytest.approx(1.0)
    assert tgt_b_060.gross_exposure == pytest.approx(0.60)
    for sym in syms4:
        assert tgt_a.weights[sym] == pytest.approx(0.25)
        assert tgt_b_100.weights[sym] == pytest.approx(0.25)
        assert tgt_b_060.weights[sym] == pytest.approx(0.15)
    assert (1.0 - tgt_b_060.gross_exposure) == pytest.approx(0.40)

    # Distinct from equal_weight_15 on a 20-stock universe
    syms20 = [f"EQ{i:02d}" for i in range(20)]
    panel20, s_map20, as_of20 = _make_panel(syms20)
    ew15_tgt = EqualWeight15Strategy(cfg).compute_signals(as_of20, panel20, s_map20)
    ctrl_a_20 = ctrl_a.compute_signals(as_of20, panel20, s_map20)
    assert len(ew15_tgt.weights) <= 15
    assert len(ctrl_a_20.weights) == 20


def test_opt_in_default_keeps_six_strategies_and_isolates_dbs(tmp_path: Path) -> None:
    assert len(STRATEGY_PROFILES) == 6
    assert set(CONTROL_STRATEGY_PROFILES.keys()) == {
        "ew_universe_unscaled",
        "ew_universe_macro_scaled",
    }

    cfg = _make_config(tmp_path)
    default_daemon = ArenaDaemon(cfg, provider=_FakeProvider({}), news_analyzer=_FakeNewsAnalyzer(), macro_provider=_FakeMacroProvider({}), gamma_analyzer=_FakeGammaAnalyzer())
    assert list(default_daemon.brokers.keys()) == list(STRATEGY_PROFILES.keys())
    assert len(default_daemon.brokers) == 6

    ctrl_daemon = ArenaDaemon(
        cfg,
        provider=_FakeProvider({}),
        news_analyzer=_FakeNewsAnalyzer(),
        macro_provider=_FakeMacroProvider({}),
        gamma_analyzer=_FakeGammaAnalyzer(),
        include_controls=True,
        run_id="pilot-opt-in",
        run_mode="pilot",
    )
    assert len(ctrl_daemon.brokers) == 8
    db_paths = [str(b.db_path) for b in ctrl_daemon.brokers.values()]
    assert len(db_paths) == len(set(db_paths))
    assert strategy_db_path(cfg, "ew_universe_unscaled").name == "paper_ew_universe_unscaled.db"
    assert strategy_db_path(cfg, "ew_universe_macro_scaled").name == "paper_ew_universe_macro_scaled.db"

    assert len(get_arena_live_status(cfg)["strategies"]) == 6
    assert len(get_arena_live_status(cfg, include_controls=True)["strategies"]) == 8


def test_shared_single_cycle_macro_budget_and_db_isolation(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, initial_capital=4000.0)
    syms = ["AAPL", "MSFT", "NVDA", "JPM"]
    panel, s_map, as_of = _make_panel(syms)
    macro_panel = _make_macro_panel(panel["AAPL"].index, vix_level=20.0)
    red_news = {
        "AAPL": NewsRiskSummary(symbol="AAPL", score=-0.9, red_flag=True, headline_count=1, alerts=[])
    }
    macro_eval_060 = _make_fixed_macro_eval(as_of, budget=0.60, regime="RATE_SHOCK")

    daemon = ArenaDaemon(
        cfg,
        provider=_FakeProvider(panel),
        news_analyzer=_FakeNewsAnalyzer(red_news),
        sector_map=s_map,
        macro_provider=_FakeMacroProvider(macro_panel),
        gamma_analyzer=_FakeGammaAnalyzer(),
        include_controls=True,
        run_id="pilot-shared-060",
        run_mode="pilot",
    )

    fixed_now = datetime(2025, 6, 16, 16, 5, tzinfo=NY_TZ)
    with (
        patch("quantbot.calendar_us.ny_now", return_value=fixed_now),
        patch("quantbot.calendar_us.is_market_open", return_value=False),
        patch("quantbot.arena.evaluate_macro_regime_with_status", return_value=macro_eval_060) as mock_eval,
        patch("quantbot.strategies.evaluate_macro_regime", side_effect=AssertionError("must reuse cycle macro_snapshot")),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "RATE_SHOCK"}, "symbols": {}}),
    ):
        summary = daemon.run_once(force_rebalance=True)

    assert mock_eval.call_count == 1
    assert summary["shared_macro_budget"] == pytest.approx(0.60)
    assert summary["snapshot_kind"] == "EOD_FINAL"
    assert summary["cutoff_policy"] == DAILY_SNAPSHOT_CUTOFF_POLICY

    mog = summary["strategies"]["macro_orderflow_gamma"]
    ctrl_a = summary["strategies"]["ew_universe_unscaled"]
    ctrl_b = summary["strategies"]["ew_universe_macro_scaled"]

    assert mog["macro_budget_target"] == pytest.approx(0.60)
    assert ctrl_b["macro_budget_target"] == pytest.approx(0.60)
    assert ctrl_a["macro_budget_target"] is None
    assert ctrl_b["target_gross_exposure"] == pytest.approx(0.60)
    assert ctrl_a["target_gross_exposure"] == pytest.approx(1.00)
    assert "AAPL" in daemon.brokers["ew_universe_unscaled"].get_positions()
    assert "AAPL" in daemon.brokers["ew_universe_macro_scaled"].get_positions()
    assert "deliberate_diffs_vs_active" in ctrl_b

    # Direct check: MacroOrderflowGammaStrategy reuses passed macro_snapshot without calling evaluate_macro_regime
    with patch("quantbot.strategies.evaluate_macro_regime", side_effect=AssertionError("unexpected recompute")):
        tgt = MacroOrderflowGammaStrategy(cfg).compute_signals(
            as_of,
            panel,
            s_map,
            macro_snapshot=macro_eval_060.snapshot,
            macro_budget_override=0.60,
        )
    assert tgt.gross_exposure <= 0.60 + 1e-9

    # Verify DB snapshot isolation & reconciliation for all 3 portfolios
    for sid in ("macro_orderflow_gamma", "ew_universe_unscaled", "ew_universe_macro_scaled"):
        snaps = daemon.brokers[sid].get_daily_audit_snapshots(run_id="pilot-shared-060")
        assert len(snaps) == 1
        snap = snaps[0]
        assert snap["nav"] == pytest.approx(snap["cash"] + snap["positions_value"], abs=1e-6)
        assert snap["realized_gross_exposure"] == pytest.approx(snap["positions_value"] / snap["nav"], abs=1e-9)
        assert snap["order_ids"] == snap["fill_order_ids"]
        assert snap["simulated_total_cost_usd"] == pytest.approx(
            snap["simulated_slippage_usd"] + snap["simulated_fees_usd"], abs=1e-9
        )
        assert daemon.brokers[sid].get_daily_audit_snapshots(run_id="formal-other") == []

    snap_a = daemon.brokers["ew_universe_unscaled"].get_daily_audit_snapshots(run_id="pilot-shared-060")[0]
    assert snap_a["null_reasons"]["macro_budget_target"] == "not_applicable_unscaled_strategy"
    assert snap_a["null_reasons"]["macro_regime"] == "not_applicable_unscaled_strategy"


def test_missing_macro_policies_neutral_fallback_and_skip_rebalance(tmp_path: Path) -> None:
    syms = ["AAPL", "MSFT", "NVDA", "JPM"]
    panel, s_map, _ = _make_panel(syms)
    fixed_now = datetime(2025, 6, 16, 16, 5, tzinfo=NY_TZ)

    # 1. neutral_fallback
    cfg_fb = _make_config(tmp_path / "fb")
    daemon_fb = ArenaDaemon(
        cfg_fb,
        provider=_FakeProvider(panel),
        news_analyzer=_FakeNewsAnalyzer(),
        sector_map=s_map,
        macro_provider=_FakeMacroProvider({}),
        gamma_analyzer=_FakeGammaAnalyzer(),
        include_controls=True,
        run_id="pilot-missing-fb",
        run_mode="pilot",
        macro_missing_policy="neutral_fallback",
    )
    with (
        patch("quantbot.calendar_us.ny_now", return_value=fixed_now),
        patch("quantbot.calendar_us.is_market_open", return_value=False),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "EXPANSION_RISK_ON"}, "symbols": {}}),
    ):
        res_fb = daemon_fb.run_once(force_rebalance=True)

    assert res_fb["macro_status"] == "MISSING_ALL"
    assert res_fb["macro_fallback_used"] is True
    assert res_fb["shared_macro_budget"] == pytest.approx(1.0)
    assert res_fb["macro_regime"] is None
    snap_fb_b = daemon_fb.brokers["ew_universe_macro_scaled"].get_daily_audit_snapshots(run_id="pilot-missing-fb")[0]
    assert snap_fb_b["macro_regime"] is None
    assert snap_fb_b["null_reasons"]["macro_regime"] == "all_macro_symbols_missing"
    assert snap_fb_b["macro_budget_target"] == pytest.approx(1.0)
    assert snap_fb_b["data_status"]["macro_fallback_used"] is True
    assert snap_fb_b["data_status"]["macro_policy"] == "neutral_fallback"

    # 2. skip_rebalance
    cfg_sk = _make_config(tmp_path / "skip")
    daemon_sk = ArenaDaemon(
        cfg_sk,
        provider=_FakeProvider(panel),
        news_analyzer=_FakeNewsAnalyzer(),
        sector_map=s_map,
        macro_provider=_FakeMacroProvider({}),
        gamma_analyzer=_FakeGammaAnalyzer(),
        include_controls=True,
        run_id="pilot-missing-skip",
        run_mode="pilot",
        macro_missing_policy="skip_rebalance",
    )
    with (
        patch("quantbot.calendar_us.ny_now", return_value=fixed_now),
        patch("quantbot.calendar_us.is_market_open", return_value=False),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "EXPANSION_RISK_ON"}, "symbols": {}}),
    ):
        res_sk = daemon_sk.run_once(force_rebalance=True)

    assert res_sk["macro_status"] == "MISSING_ALL"
    assert res_sk["shared_macro_budget"] is None
    assert res_sk["strategies"]["macro_orderflow_gamma"]["rebalance_status"] == "skipped_missing_macro"
    assert res_sk["strategies"]["macro_orderflow_gamma"]["orders_executed"] == 0
    assert res_sk["strategies"]["ew_universe_macro_scaled"]["rebalance_status"] == "skipped_missing_macro"
    assert res_sk["strategies"]["ew_universe_macro_scaled"]["orders_executed"] == 0
    assert daemon_sk.brokers["ew_universe_macro_scaled"].get_last_rebalance_date() is None
    assert res_sk["strategies"]["ew_universe_unscaled"]["rebalance_status"] == "rebalanced"
    assert res_sk["strategies"]["ew_universe_unscaled"]["orders_executed"] == 4

    snap_sk_b = daemon_sk.brokers["ew_universe_macro_scaled"].get_daily_audit_snapshots(run_id="pilot-missing-skip")[0]
    assert snap_sk_b["macro_budget_target"] is None
    assert snap_sk_b["target_gross_exposure"] is None
    assert snap_sk_b["null_reasons"]["macro_budget_target"] == "all_macro_symbols_missing_skip_rebalance"
    assert snap_sk_b["null_reasons"]["target_gross_exposure"] == "rebalance_skipped_missing_macro"


def test_restart_idempotency_and_intraday_to_eod_final_latch(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    syms = ["AAPL", "MSFT", "NVDA", "JPM"]
    panel, s_map, as_of = _make_panel(syms)
    macro_eval_060 = _make_fixed_macro_eval(as_of, budget=0.60, regime="RATE_SHOCK")

    intraday_now = datetime(2025, 6, 16, 11, 30, tzinfo=NY_TZ)
    eod_now = datetime(2025, 6, 16, 16, 10, tzinfo=NY_TZ)

    def _build_daemon() -> ArenaDaemon:
        return ArenaDaemon(
            cfg,
            provider=_FakeProvider(panel),
            news_analyzer=_FakeNewsAnalyzer(),
            sector_map=s_map,
            macro_provider=_FakeMacroProvider({}),
            gamma_analyzer=_FakeGammaAnalyzer(),
            include_controls=True,
            run_id="pilot-restart",
            run_mode="pilot",
        )

    # First run (INTRADAY)
    d1 = _build_daemon()
    with (
        patch("quantbot.calendar_us.ny_now", return_value=intraday_now),
        patch("quantbot.calendar_us.is_market_open", return_value=True),
        patch("quantbot.calendar_us.last_trading_day", return_value=datetime(2025, 6, 16).date()),
        patch("quantbot.arena.evaluate_macro_regime_with_status", return_value=macro_eval_060),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "RATE_SHOCK"}, "symbols": {}}),
    ):
        r1 = d1.run_once(force_rebalance=False)

    assert r1["snapshot_kind"] == "INTRADAY"
    assert r1["strategies"]["ew_universe_macro_scaled"]["orders_executed"] == 4
    initial_orders = d1.brokers["ew_universe_macro_scaled"].get_session_order_and_fill_refs(as_of)["order_ids"]
    assert len(initial_orders) == 4

    # Restart daemon (INTRADAY) -> zero new orders, still 1 snapshot row
    d2 = _build_daemon()
    with (
        patch("quantbot.calendar_us.ny_now", return_value=intraday_now),
        patch("quantbot.calendar_us.is_market_open", return_value=True),
        patch("quantbot.calendar_us.last_trading_day", return_value=datetime(2025, 6, 16).date()),
        patch("quantbot.arena.evaluate_macro_regime_with_status", return_value=macro_eval_060),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "RATE_SHOCK"}, "symbols": {}}),
    ):
        r2 = d2.run_once(force_rebalance=False)

    assert r2["strategies"]["ew_universe_macro_scaled"]["orders_executed"] == 0
    assert r2["strategies"]["ew_universe_macro_scaled"]["rebalance_status"] == "not_due"
    snaps_after_r2 = d2.brokers["ew_universe_macro_scaled"].get_daily_audit_snapshots(run_id="pilot-restart")
    assert len(snaps_after_r2) == 1
    assert snaps_after_r2[0]["snapshot_kind"] == "INTRADAY"
    assert snaps_after_r2[0]["order_ids"] == initial_orders

    # After close (EOD_FINAL) -> upgrades INTRADAY to EOD_FINAL, zero new orders
    d3 = _build_daemon()
    with (
        patch("quantbot.calendar_us.ny_now", return_value=eod_now),
        patch("quantbot.calendar_us.is_market_open", return_value=False),
        patch("quantbot.calendar_us.last_trading_day", return_value=datetime(2025, 6, 16).date()),
        patch("quantbot.arena.evaluate_macro_regime_with_status", return_value=macro_eval_060),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "RATE_SHOCK"}, "symbols": {}}),
    ):
        r3 = d3.run_once(force_rebalance=False)

    assert r3["strategies"]["ew_universe_macro_scaled"]["orders_executed"] == 0
    assert r3["strategies"]["ew_universe_macro_scaled"]["snapshot_status"] == "upgraded_eod_final"
    eod_snap = d3.brokers["ew_universe_macro_scaled"].get_daily_audit_snapshots(run_id="pilot-restart")[0]
    assert eod_snap["snapshot_kind"] == "EOD_FINAL"

    # Subsequent INTRADAY cycle -> must NOT downgrade EOD_FINAL
    with (
        patch("quantbot.calendar_us.ny_now", return_value=intraday_now),
        patch("quantbot.calendar_us.is_market_open", return_value=True),
        patch("quantbot.calendar_us.last_trading_day", return_value=datetime(2025, 6, 16).date()),
        patch("quantbot.arena.evaluate_macro_regime_with_status", return_value=macro_eval_060),
        patch("quantbot.arena.compute_and_save_quant_intel", return_value={"macro": {"regime": "RATE_SHOCK"}, "symbols": {}}),
    ):
        r4 = d3.run_once(force_rebalance=False)

    assert r4["strategies"]["ew_universe_macro_scaled"]["snapshot_status"] == "kept_eod_final"
    final_snaps = d3.brokers["ew_universe_macro_scaled"].get_daily_audit_snapshots(run_id="pilot-restart")
    assert len(final_snaps) == 1
    assert final_snaps[0]["snapshot_kind"] == "EOD_FINAL"
    assert final_snaps[0]["valuation_timestamp"] == eod_snap["valuation_timestamp"]


def test_guards_paper_only_and_no_etfs(tmp_path: Path) -> None:
    assert AlpacaPaperBroker.BASE_URL == "https://paper-api.alpaca.markets"

    cfg = _make_config(tmp_path)
    dates = pd.bdate_range(end="2025-06-16", periods=10)
    for bad_sym in ("SPY", "QQQ", "^GSPC"):
        bad_panel = {bad_sym: _make_daily_df(dates, base_price=400.0)}
        with pytest.raises(NonEquityInstrumentError):
            compute_equal_weight_eligible_weights("2025-06-16", bad_panel)
        with pytest.raises(NonEquityInstrumentError):
            EqualWeightUniverseControlStrategy(cfg, use_macro_budget=True).compute_signals(
                "2025-06-16", bad_panel, {bad_sym: "Index"}
            )

    broker = LocalPaperBroker(cfg)
    with pytest.raises(NonEquityInstrumentError):
        broker.submit_order(
            Order(
                client_order_id="bad-spy",
                symbol="SPY",
                side="BUY",
                quantity=1.0,
                order_type="MARKET",
                ref_price=500.0,
                reason="test",
                created_at="2025-06-16T15:00:00+00:00",
            )
        )
    with pytest.raises(NonEquityInstrumentError):
        broker.submit_order(
            Order(
                client_order_id="bad-etf-type",
                symbol="AAPL",
                side="BUY",
                quantity=1.0,
                order_type="MARKET",
                ref_price=200.0,
                reason="test",
                created_at="2025-06-16T15:00:00+00:00",
            ),
            instrument_type="ETF",
        )


def test_cli_opt_in_flags_parsing() -> None:
    parser = build_parser()

    default_args = parser.parse_args(["arena-run"])
    assert default_args.include_ew_controls is False
    assert default_args.run_id is None
    assert default_args.run_mode == "pilot"
    assert default_args.macro_missing_policy == "neutral_fallback"

    daemon_args = parser.parse_args(
        [
            "arena-daemon",
            "--include-ew-controls",
            "--run-id",
            "pilot-ew-macro-v1",
            "--run-mode",
            "pilot",
            "--macro-missing-policy",
            "skip_rebalance",
            "--cycles",
            "1",
        ]
    )
    assert daemon_args.include_ew_controls is True
    assert daemon_args.run_id == "pilot-ew-macro-v1"
    assert daemon_args.run_mode == "pilot"
    assert daemon_args.macro_missing_policy == "skip_rebalance"
    assert daemon_args.cycles == 1

    status_args = parser.parse_args(
        ["arena-status", "--include-ew-controls", "--snapshots", "--run-id", "pilot-ew-macro-v1"]
    )
    assert status_args.include_ew_controls is True
    assert status_args.snapshots is True
    assert status_args.run_id == "pilot-ew-macro-v1"
