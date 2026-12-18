"""Tests for the 6-strategy QuantBot Arena, zero-ETF/zero-lookahead invariants, daemon, and web API."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from quantbot.arena import ArenaDaemon, run_arena_backtest
from quantbot.config import SECTOR_MAP, UNIVERSE_STOCKS, StrategyConfig
from quantbot.microstructure import GammaProfile
from quantbot.models import NewsRiskSummary, NonEquityInstrumentError, Quote
from quantbot.strategies import (
    STRATEGY_PROFILES,
    EqualWeight15Strategy,
    MacroOrderflowGammaStrategy,
    PureMomentumStrategy,
    QualityReversionStrategy,
    SectorRotationStrategy,
    create_strategy,
    strategy_db_path,
)
from quantbot.web_panel import create_web_server


def _select_20_sector_balanced_stocks() -> list[str]:
    """Select 20 stocks from UNIVERSE_STOCKS covering all 9 sectors in SECTOR_MAP."""
    by_sector: dict[str, list[str]] = {}
    for item in UNIVERSE_STOCKS:
        by_sector.setdefault(item.sector, []).append(item.symbol)

    selected: list[str] = []
    idx = 0
    while len(selected) < 20:
        added = False
        for sec_syms in by_sector.values():
            if idx < len(sec_syms):
                selected.append(sec_syms[idx])
                added = True
                if len(selected) >= 20:
                    break
        if not added:
            break
        idx += 1
    return selected


def _build_synthetic_arena_panel(
    n_days: int = 460,
    seed: int = 42,
    start_date: str = "2023-01-02",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, str]]:
    """Build deterministic 20-stock 460-day OHLCV panel + benchmark across SECTOR_MAP."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    symbols = _select_20_sector_balanced_stocks()
    sector_map = {sym: SECTOR_MAP[sym] for sym in symbols}
    panel: dict[str, pd.DataFrame] = {}

    for idx, sym in enumerate(symbols):
        drift = np.full(n_days, 0.00045 + (idx % 10) * 0.00010)
        noise = rng.normal(0.0, 0.011, size=n_days)
        close = 100.0 * np.exp(np.cumsum(drift + noise))
        close = np.maximum(close, 15.0)
        open_px = close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
        spread = np.abs(rng.normal(0.006, 0.002, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        volume = 1_500_000.0 + rng.uniform(0.0, 350_000.0, size=n_days)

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


def _build_synthetic_macro_panel(dates: pd.DatetimeIndex) -> dict[str, pd.Series]:
    n_days = len(dates)
    idx = np.arange(n_days, dtype=float)
    return {
        "^VIX": pd.Series(16.5 + 0.5 * np.sin(idx / 10.0), index=dates, name="^VIX"),
        "^VIX3M": pd.Series(19.0 + 0.3 * np.cos(idx / 12.0), index=dates, name="^VIX3M"),
        "^TNX": pd.Series(np.linspace(3.9, 4.1, n_days), index=dates, name="^TNX"),
        "^IRX": pd.Series(np.full(n_days, 3.6), index=dates, name="^IRX"),
        "DX-Y.NYB": pd.Series(np.linspace(101.0, 102.0, n_days), index=dates, name="DX-Y.NYB"),
        "GC=F": pd.Series(np.linspace(1950.0, 2100.0, n_days), index=dates, name="GC=F"),
        "HG=F": pd.Series(np.linspace(3.8, 4.2, n_days), index=dates, name="HG=F"),
        "CL=F": pd.Series(np.linspace(72.0, 77.0, n_days), index=dates, name="CL=F"),
    }


def _make_config(tmp_path: Path, initial_capital: float = 3_000.0) -> StrategyConfig:
    cfg = StrategyConfig(
        initial_capital=initial_capital,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_trading.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )
    cfg.ensure_dirs()
    return cfg


def test_all_six_strategies_reject_etfs(tmp_path: Path) -> None:
    assert len(STRATEGY_PROFILES) == 6
    cfg = _make_config(tmp_path)
    dates = pd.bdate_range("2023-01-02", periods=260)
    close = np.linspace(100.0, 130.0, len(dates))
    df = pd.DataFrame(
        {
            "open": close * 0.998,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "raw_close": close,
            "volume": np.full(len(dates), 2_000_000.0),
        },
        index=dates,
    )

    for sid in STRATEGY_PROFILES:
        strat = create_strategy(sid, cfg)
        for blocked in ("SPY", "QQQ", "^GSPC"):
            with pytest.raises(NonEquityInstrumentError):
                strat.compute_signals(dates[-1], {blocked: df}, {blocked: "ETF"})


def test_all_arena_strategies_zero_lookahead(tmp_path: Path) -> None:
    panel, benchmark_df, sector_map = _build_synthetic_arena_panel(n_days=460, seed=17)
    dates = benchmark_df.index
    t0 = dates[320]
    macro_panel = _build_synthetic_macro_panel(dates)
    cfg = _make_config(tmp_path)

    mutated_panel: dict[str, pd.DataFrame] = {}
    for sym, df in panel.items():
        copy_df = df.copy()
        future_mask = copy_df.index > t0
        copy_df.loc[future_mask, ["open", "high", "low", "close", "raw_close"]] *= 0.2
        copy_df.loc[future_mask, "volume"] *= 60.0
        mutated_panel[sym] = copy_df

    mutated_macro: dict[str, pd.Series] = {}
    for sym, series in macro_panel.items():
        s_copy = series.copy()
        s_copy.loc[s_copy.index > t0] = 99.0 if sym == "^VIX" else 0.1
        mutated_macro[sym] = s_copy

    strategies = [
        PureMomentumStrategy(cfg),
        QualityReversionStrategy(cfg),
        SectorRotationStrategy(cfg),
        EqualWeight15Strategy(cfg),
        MacroOrderflowGammaStrategy(cfg),
    ]

    for strat in strategies:
        if isinstance(strat, MacroOrderflowGammaStrategy):
            before = strat.compute_signals(t0, panel, sector_map, macro_panel=macro_panel)
            after = strat.compute_signals(t0, mutated_panel, sector_map, macro_panel=mutated_macro)
        else:
            before = strat.compute_signals(t0, panel, sector_map)
            after = strat.compute_signals(t0, mutated_panel, sector_map)

        assert len(before.weights) > 0
        assert before.weights == after.weights
        assert before.gross_exposure == after.gross_exposure


def test_run_arena_backtest_all_six_strategies(tmp_path: Path) -> None:
    panel, benchmark_df, sector_map = _build_synthetic_arena_panel(
        n_days=460,
        seed=42,
        start_date="2023-01-02",
    )
    macro_panel = _build_synthetic_macro_panel(benchmark_df.index)
    cfg = _make_config(tmp_path, initial_capital=3_000.0)

    res = run_arena_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=cfg,
        macro_panel=macro_panel,
    )

    payload = res["payload"]
    for sid in STRATEGY_PROFILES:
        assert sid in payload["metrics"]
        assert sid in payload["curves"]
        assert sid in res["strategies"]
        assert len(payload["curves"][sid]["dates"]) > 0

    report_path = cfg.reports_dir / "arena_metrics.json"
    assert report_path.is_file()
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert written["initial_capital"] == 3_000.0
    for sid in STRATEGY_PROFILES:
        assert sid in written["metrics"]
        assert sid in written["curves"]


class _MockProvider:
    def __init__(self, panel: dict[str, pd.DataFrame]) -> None:
        self._panel = panel

    def fetch_universe_panel(self, symbols: list[str], refresh: bool = False) -> dict[str, pd.DataFrame]:
        del refresh
        return {sym: self._panel[sym] for sym in symbols if sym in self._panel}

    def fetch_live_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        quotes: dict[str, Quote] = {}
        for sym in symbols:
            df = self._panel.get(sym)
            if df is None or df.empty:
                continue
            quotes[sym] = Quote(
                symbol=sym,
                price=float(df["close"].iloc[-1]),
                timestamp=df.index[-1].strftime("%Y-%m-%dT16:00:00+00:00"),
                instrument_type="EQUITY",
                volume=float(df["volume"].iloc[-1]),
            )
        return quotes


class _MockNewsAnalyzer:
    def fetch_batch_news_risk(self, symbols: list[str]) -> dict[str, NewsRiskSummary]:
        return {
            sym: NewsRiskSummary(symbol=sym, score=0.0, red_flag=False, headline_count=0, alerts=[])
            for sym in symbols
        }


class _MockMacroProvider:
    def __init__(self, macro_panel: dict[str, pd.Series]) -> None:
        self._macro_panel = macro_panel

    def fetch_macro_panel(self) -> dict[str, pd.Series]:
        return self._macro_panel


class _MockGammaAnalyzer:
    def __init__(self, panel: dict[str, pd.DataFrame]) -> None:
        self._panel = panel

    def fetch_batch_gamma(
        self,
        symbols: list[str],
        spot_map: dict[str, float] | None = None,
    ) -> dict[str, GammaProfile]:
        spots = spot_map or {}
        out: dict[str, GammaProfile] = {}
        for sym in symbols:
            spot = float(spots.get(sym) or self._panel[sym]["close"].iloc[-1])
            out[sym] = GammaProfile(
                symbol=sym,
                spot=spot,
                timestamp="2024-10-04T16:00:00+00:00",
                source="mock_gamma",
                net_gex_usd=1_500_000.0,
                gamma_regime="POSITIVE_GAMMA",
                call_wall=round(spot * 1.05, 2),
                put_wall=round(spot * 0.95, 2),
                gamma_flip=round(spot * 0.98, 2),
                dist_to_call_wall_pct=0.05,
                dist_to_put_wall_pct=0.05,
                call_put_oi_ratio=1.25,
                expirations_used=2,
                top_strikes=[],
            )
        return out

    def fetch_intraday_5m(self, symbol: str) -> pd.DataFrame | None:
        df = self._panel.get(symbol)
        if df is None or df.empty:
            return None
        last_close = float(df["close"].iloc[-1])
        intra_idx = pd.date_range("2024-10-04 09:30", periods=24, freq="5min", tz="America/New_York")
        px = np.linspace(last_close * 0.995, last_close, len(intra_idx))
        return pd.DataFrame(
            {
                "open": px * 0.999,
                "high": px * 1.002,
                "low": px * 0.998,
                "close": px,
                "volume": np.full(len(intra_idx), 15_000.0),
            },
            index=intra_idx,
        )


def test_arena_daemon_and_web_api_endpoints(tmp_path: Path) -> None:
    panel, benchmark_df, sector_map = _build_synthetic_arena_panel(n_days=460, seed=55)
    macro_panel = _build_synthetic_macro_panel(benchmark_df.index)
    cfg = _make_config(tmp_path, initial_capital=3_000.0)

    daemon = ArenaDaemon(
        config=cfg,
        provider=_MockProvider(panel),
        news_analyzer=_MockNewsAnalyzer(),
        sector_map=sector_map,
        macro_provider=_MockMacroProvider(macro_panel),
        gamma_analyzer=_MockGammaAnalyzer(panel),
    )
    cycle = daemon.run_once(force_rebalance=True)
    assert len(cycle["strategies"]) == 6

    db_paths = {strategy_db_path(cfg, sid) for sid in STRATEGY_PROFILES}
    assert len(db_paths) == 6
    assert cfg.paper_db_path in db_paths
    for sid in STRATEGY_PROFILES:
        db_file = strategy_db_path(cfg, sid)
        assert db_file.is_file()
        assert 2_900.0 <= float(cycle["strategies"][sid]["equity"]) <= 3_100.0

    intel_path = cfg.reports_dir / "quant_intel.json"
    assert intel_path.is_file()

    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])

    try:
        arena_resp = requests.get(f"http://127.0.0.1:{port}/api/arena", timeout=5.0)
        assert arena_resp.status_code == 200
        arena_json: dict[str, Any] = arena_resp.json()
        assert len(arena_json["leaderboard"]) == 6

        intel_resp = requests.get(f"http://127.0.0.1:{port}/api/intel", timeout=5.0)
        assert intel_resp.status_code == 200
        intel_json: dict[str, Any] = intel_resp.json()
        assert intel_json["exists"] is True
        assert isinstance(intel_json["macro"], dict)
        assert len(intel_json["symbols"]) > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
