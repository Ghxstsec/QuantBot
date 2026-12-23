"""Tests for plain-Spanish Calls panel, causal commodity signals, and strategy integration."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests

from quantbot.broker import LocalPaperBroker
from quantbot.calls_engine import (
    COMMODITY_SYMBOLS,
    compute_commodity_sector_tilts,
    evaluate_commodity_signals,
    load_cached_macro_panel_readonly,
)
from quantbot.config import StrategyConfig
from quantbot.macro import MacroSnapshot, evaluate_macro_regime
from quantbot.models import NonEquityInstrumentError, Order, Quote
from quantbot.strategies import MacroOrderflowGammaStrategy
from quantbot.web_panel import create_web_server


def _make_config(tmp_path: Path) -> StrategyConfig:
    cfg = StrategyConfig(
        initial_capital=100_000.0,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_trading.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )
    cfg.ensure_dirs()
    return cfg


def _build_macro_panel(
    n_days: int = 200,
    *,
    gold_vals: np.ndarray | None = None,
    copper_vals: np.ndarray | None = None,
    oil_vals: np.ndarray | None = None,
    dxy_vals: np.ndarray | None = None,
) -> dict[str, pd.Series]:
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    gold = gold_vals if gold_vals is not None else np.linspace(2400.0, 2500.0, n_days)
    copper = copper_vals if copper_vals is not None else np.linspace(4.10, 4.18, n_days)
    oil = oil_vals if oil_vals is not None else np.linspace(72.0, 73.0, n_days)
    dxy = dxy_vals if dxy_vals is not None else np.linspace(102.0, 102.5, n_days)
    return {
        "^VIX": pd.Series(np.full(n_days, 16.5), index=dates, name="^VIX"),
        "^VIX3M": pd.Series(np.full(n_days, 19.0), index=dates, name="^VIX3M"),
        "^TNX": pd.Series(np.full(n_days, 4.20), index=dates, name="^TNX"),
        "^IRX": pd.Series(np.full(n_days, 3.80), index=dates, name="^IRX"),
        "DX-Y.NYB": pd.Series(dxy, index=dates, name="DX-Y.NYB"),
        "GC=F": pd.Series(gold, index=dates, name="GC=F"),
        "HG=F": pd.Series(copper, index=dates, name="HG=F"),
        "CL=F": pd.Series(oil, index=dates, name="CL=F"),
    }


def _build_equity_df(n_days: int = 270, base_price: float = 100.0, drift: float = 0.0005, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-06-03", periods=n_days)
    rets = drift + rng.normal(0.0, 0.004, size=n_days)
    close = base_price * np.exp(np.cumsum(rets))
    open_px = close * 0.998
    high = np.maximum(open_px, close) * 1.008
    low = np.minimum(open_px, close) * 0.992
    volume = np.full(n_days, 2_000_000.0)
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


def _write_macro_cache_db(db_path: Path, macro_panel: dict[str, pd.Series]) -> None:
    conn = sqlite3.connect(db_path)
    try:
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
        rows = [
            (sym, pd.Timestamp(dt).strftime("%Y-%m-%d"), float(val), "2026-01-15T16:00:00+00:00")
            for sym, series in macro_panel.items()
            for dt, val in series.items()
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO macro_daily (symbol, date, close, updated_at) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def test_commodity_signals_and_tilts_zero_lookahead() -> None:
    n_days = 200
    gold_rally = np.concatenate([np.full(120, 2200.0), np.linspace(2200.0, 2650.0, 80)])
    copper_flat = np.full(n_days, 4.00)
    oil_rally = np.concatenate([np.full(120, 68.0), np.linspace(68.0, 84.0, 80)])
    dxy_flat = np.full(n_days, 102.0)

    panel = _build_macro_panel(
        n_days=n_days,
        gold_vals=gold_rally,
        copper_vals=copper_flat,
        oil_vals=oil_rally,
        dxy_vals=dxy_flat,
    )
    dates = panel["GC=F"].index
    t0 = dates[175]

    sigs_before = evaluate_commodity_signals(panel, t0)
    tilts_before = compute_commodity_sector_tilts(panel, t0)

    assert tuple(sigs_before.keys()) == COMMODITY_SYMBOLS
    expected_level_keys = {
        "support_20d",
        "support_63d",
        "sma_50",
        "sma_126",
        "resistance_20d",
        "resistance_126d",
    }
    for sym, sig in sigs_before.items():
        assert sig.tradable is False, f"{sym} must never be tradable"
        assert sig.available is True
        assert sig.date == t0.strftime("%Y-%m-%d")
        assert 1 <= len(sig.sparkline) <= 60
        assert set(sig.chart_levels.keys()) == expected_level_keys
        assert all(sig.chart_levels[k] is not None for k in expected_level_keys)
        assert len(sig.chart_lines) == 7
        prices = [ln["price"] for ln in sig.chart_lines]
        assert prices == sorted(prices, reverse=True)
        assert all(ln["kind"] in {"resistance", "spot", "fair", "support"} for ln in sig.chart_lines)
        assert sym in sig.copy_text_es and "SOLO LECTURA" in sig.copy_text_es
        mb = sig.math_breakdown
        assert set(mb.keys()) == {
            "decision_rule_es",
            "support_resistance_es",
            "levels_summary",
            "formulas",
            "strategy_impact_es",
            "caveat_es",
        }
        assert mb["decision_rule_es"] and mb["support_resistance_es"]
        assert mb["strategy_impact_es"] and mb["caveat_es"]
        assert len(mb["levels_summary"]) >= 6
        assert len(mb["formulas"]) >= 4
        assert "tradable=False" in mb["strategy_impact_es"]
        assert all(
            {"label_es", "kind", "price_str", "dist_str", "method_es"} <= set(lv.keys())
            for lv in mb["levels_summary"]
        )
        assert all(
            {"name_es", "formula", "calculation_es"} <= set(fm.keys())
            for fm in mb["formulas"]
        )

    # Gold rally + weak copper/gold triggers defensive/materials tilts; oil rally triggers Energy > 0
    assert tilts_before["Utilities & Materials"] > 0.0
    assert tilts_before["Healthcare"] > 0.0
    assert tilts_before["Consumer Staples"] > 0.0
    assert tilts_before["Consumer Discretionary"] < 0.0
    assert tilts_before["Energy"] > 0.0

    # Mutate all future rows (> t0) aggressively
    mutated: dict[str, pd.Series] = {}
    for sym, s in panel.items():
        sc = s.copy()
        sc.loc[sc.index > t0] = 0.01 if sym in ("GC=F", "CL=F") else 9999.0
        mutated[sym] = sc

    sigs_after = evaluate_commodity_signals(mutated, t0)
    tilts_after = compute_commodity_sector_tilts(mutated, t0)

    assert sigs_before == sigs_after
    assert tilts_before == tilts_after
    for sym in COMMODITY_SYMBOLS:
        assert sigs_before[sym].chart_levels == sigs_after[sym].chart_levels
        assert sigs_before[sym].chart_lines == sigs_after[sym].chart_lines
        assert sigs_before[sym].copy_text_es == sigs_after[sym].copy_text_es
        assert sigs_before[sym].math_breakdown == sigs_after[sym].math_breakdown

    # Empty / None macro_panel cleanly returns {}
    assert compute_commodity_sector_tilts(None, t0) == {}
    assert compute_commodity_sector_tilts({}, t0) == {}

    # Oil selloff triggers negative Energy tilt
    oil_drop = np.concatenate([np.full(120, 90.0), np.linspace(90.0, 65.0, 80)])
    drop_panel = _build_macro_panel(n_days=n_days, oil_vals=oil_drop)
    drop_tilts = compute_commodity_sector_tilts(drop_panel, dates[-1])
    assert drop_tilts["Energy"] < 0.0

    # Copper expansion triggers Industrials + Technology positive tilts
    cu_rally = np.concatenate([np.full(120, 3.8), np.linspace(3.8, 4.9, 80)])
    au_flat = np.full(n_days, 2300.0)
    cu_panel = _build_macro_panel(n_days=n_days, gold_vals=au_flat, copper_vals=cu_rally)
    cu_tilts = compute_commodity_sector_tilts(cu_panel, dates[-1])
    assert cu_tilts["Industrials"] > 0.0
    assert cu_tilts["Technology"] > 0.0


def test_macro_strategy_uses_commodity_tilts_causally_without_lookahead(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    strategy = MacroOrderflowGammaStrategy(cfg)

    base_df = _build_equity_df(n_days=270, base_price=100.0, drift=0.0006, seed=42)
    eq_panel = {
        "NEE": base_df.copy(),
        "XOM": base_df.copy(),
        "HD": base_df.copy(),
        "AAPL": base_df.copy(),
    }
    sector_map = {
        "NEE": "Utilities & Materials",
        "XOM": "Energy",
        "HD": "Consumer Discretionary",
        "AAPL": "Technology",
    }

    dates = base_df.index
    t0 = dates[258]

    # Build macro panel aligned to equity dates with gold & oil rallies
    n = len(dates)
    gold_vals = np.concatenate([np.full(n - 90, 2100.0), np.linspace(2100.0, 2600.0, 90)])
    oil_vals = np.concatenate([np.full(n - 90, 70.0), np.linspace(70.0, 88.0, 90)])
    copper_vals = np.full(n, 4.0)
    macro_panel = {
        "^VIX": pd.Series(np.full(n, 16.0), index=dates),
        "^VIX3M": pd.Series(np.full(n, 19.0), index=dates),
        "^TNX": pd.Series(np.full(n, 4.1), index=dates),
        "^IRX": pd.Series(np.full(n, 3.8), index=dates),
        "DX-Y.NYB": pd.Series(np.full(n, 102.0), index=dates),
        "GC=F": pd.Series(gold_vals, index=dates),
        "HG=F": pd.Series(copper_vals, index=dates),
        "CL=F": pd.Series(oil_vals, index=dates),
    }

    neutral_snap = MacroSnapshot(
        date=t0.strftime("%Y-%m-%d"),
        regime="EXPANSION_RISK_ON",
        vix=16.0,
        vix3m=19.0,
        vix_term_ratio=16.0 / 19.0,
        tnx_10y=4.1,
        irx_3m=3.8,
        yield_curve_10y_3m=0.3,
        tnx_change_63d_bps=0.0,
        dxy=102.0,
        dxy_trend_126d=0.0,
        gold=2500.0,
        copper=4.0,
        copper_gold_trend_126d=-0.05,
        wti_oil=85.0,
        macro_score=0.2,
        risk_budget_mult=1.0,
        sector_tilts={},
        summary_es="neutral",
    )

    # Reusing macro_snapshot must NEVER call quantbot.strategies.evaluate_macro_regime
    with patch("quantbot.strategies.evaluate_macro_regime", side_effect=AssertionError("must not recompute")):
        port_no_macro = strategy.compute_signals(t0, eq_panel, sector_map, macro_snapshot=neutral_snap)
        port_with_comm = strategy.compute_signals(
            t0, eq_panel, sector_map, macro_panel=macro_panel, macro_snapshot=neutral_snap
        )

    score_no_macro = {s.symbol: s.composite_score for s in port_no_macro.signals}
    score_with_comm = {s.symbol: s.composite_score for s in port_with_comm.signals}
    assert score_with_comm["NEE"] > score_no_macro["NEE"]
    assert score_with_comm["XOM"] > score_no_macro["XOM"]
    assert score_with_comm["HD"] < score_no_macro["HD"]

    # Mutate future rows beyond t0 in both equity and macro panels -> identical output
    eq_mutated = {sym: df.copy() for sym, df in eq_panel.items()}
    for df in eq_mutated.values():
        df.loc[df.index > t0, ["open", "high", "low", "close"]] *= 4.0
    macro_mutated = {}
    for sym, s in macro_panel.items():
        sc = s.copy()
        sc.loc[sc.index > t0] = 0.05 if sym == "GC=F" else 9999.0
        macro_mutated[sym] = sc

    with patch("quantbot.strategies.evaluate_macro_regime", side_effect=AssertionError("must not recompute")):
        port_after = strategy.compute_signals(
            t0, eq_mutated, sector_map, macro_panel=macro_mutated, macro_snapshot=neutral_snap
        )
    assert port_with_comm == port_after

    # ETF / gold ETF still strictly rejected
    for forbidden in ("SPY", "GLD"):
        with pytest.raises(NonEquityInstrumentError):
            strategy.compute_signals(t0, {forbidden: base_df}, {forbidden: "ETF"})


def test_calls_endpoints_readonly_auth_offline_and_xss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    secret = "calls_secret_tok_777"
    xss_payload = "<script>alert('xss')</script>"
    attr_payload = '" onmouseover="evil()'

    # Populate cached macro_daily DB
    macro_panel = _build_macro_panel(
        n_days=160,
        gold_vals=np.concatenate([np.full(80, 2150.0), np.linspace(2150.0, 2550.0, 80)]),
        copper_vals=np.full(160, 4.0),
        oil_vals=np.concatenate([np.full(80, 70.0), np.linspace(70.0, 85.0, 80)]),
        dxy_vals=np.full(160, 102.0),
    )
    _write_macro_cache_db(cfg.cache_db_path, macro_panel)
    loaded = load_cached_macro_panel_readonly(cfg.cache_db_path)
    assert {"GC=F", "HG=F", "CL=F", "DX-Y.NYB"} <= set(loaded.keys())

    # Populate paper DB with AAPL holding and an XSS news alert on NVDA
    broker = LocalPaperBroker(cfg)
    broker.submit_order(
        Order(
            client_order_id="calls-buy-aapl",
            symbol="AAPL",
            side="BUY",
            quantity=10.0,
            order_type="MARKET",
            ref_price=220.0,
            reason="rebalance",
            created_at="2026-01-15T15:00:00+00:00",
        ),
        instrument_type="EQUITY",
    )
    broker.mark_to_market(
        {"AAPL": Quote(symbol="AAPL", price=225.0, timestamp="2026-01-15T16:00:00+00:00", instrument_type="EQUITY")}
    )
    with sqlite3.connect(cfg.paper_db_path) as conn:
        conn.execute(
            "INSERT INTO news_alerts (timestamp, symbol, score, red_flag, headline) VALUES (?, ?, ?, ?, ?)",
            ("2026-01-15T16:01:00+00:00", "NVDA", -0.8, 1, f"Alert {xss_payload} {attr_payload}"),
        )
        conn.commit()

    # Populate quant_intel.json including XSS payloads
    macro_snap = evaluate_macro_regime(macro_panel, macro_panel["GC=F"].index[-1])
    intel_payload = {
        "generated_at": "2026-01-15T16:05:00+00:00",
        "macro": {
            "date": macro_snap.date,
            "regime": macro_snap.regime,
            "vix": macro_snap.vix,
            "vix3m": macro_snap.vix3m,
            "vix_term_ratio": macro_snap.vix_term_ratio,
            "tnx_10y": macro_snap.tnx_10y,
            "irx_3m": macro_snap.irx_3m,
            "yield_curve_10y_3m": macro_snap.yield_curve_10y_3m,
            "tnx_change_63d_bps": macro_snap.tnx_change_63d_bps,
            "dxy": macro_snap.dxy,
            "dxy_trend_126d": macro_snap.dxy_trend_126d,
            "gold": macro_snap.gold,
            "copper": macro_snap.copper,
            "copper_gold_trend_126d": macro_snap.copper_gold_trend_126d,
            "wti_oil": macro_snap.wti_oil,
            "macro_score": macro_snap.macro_score,
            "risk_budget_mult": macro_snap.risk_budget_mult,
            "sector_tilts": macro_snap.sector_tilts,
            "summary_es": f"Macro {xss_payload}",
        },
        "symbols": {
            "AAPL": {
                "spot": 225.0,
                "combined_signal": "BREAKOUT",
                "combined_score": 0.42,
                "orderflow": {
                    "ofi_20": 0.14,
                    "ofi_63": 0.09,
                    "vpin_20": 0.31,
                    "rvol_5_60": 1.42,
                    "orderflow_label": "ACUMULACION_FUERTE",
                    "orderflow_score": 0.28,
                    "absorption_detected": True,
                    "vwap_5d": 221.5,
                    "dist_to_vwap_pct": 0.0158,
                    "intraday_cvd_ratio": 0.12,
                },
                "structure": {
                    "nearest_support": 212.0,
                    "nearest_resistance": 248.0,
                    "pivot_pp": 223.0,
                    "s1": 211.0,
                    "s2": 202.0,
                    "r1": 247.0,
                    "r2": 258.0,
                    "cam_h3": 235.5,
                    "cam_l3": 214.5,
                    "vpoc": 220.0,
                    "val": 214.0,
                    "vah": 236.0,
                    "dist_to_support_atr": 1.25,
                    "dist_to_resistance_atr": 2.20,
                    "confluence_support": 3,
                    "confluence_resistance": 2,
                    "risk_reward_ratio": 1.85,
                    "structure_signal": "BREAKOUT",
                    "structure_score": 0.45,
                },
                "gamma": {
                    "source": "live_options",
                    "gamma_regime": "POSITIVE_GAMMA",
                    "net_gex_usd": 145_500_000.0,
                    "call_wall": 250.0,
                    "put_wall": 210.0,
                    "gamma_flip": 218.0,
                    "call_put_oi_ratio": 1.35,
                    "expirations_used": 3,
                },
            },
            "NVDA": {
                "spot": 130.0,
                "combined_signal": "NEUTRAL",
                "combined_score": -0.05,
                "orderflow": {
                    "ofi_20": -0.08,
                    "ofi_63": -0.04,
                    "vpin_20": 0.41,
                    "rvol_5_60": 1.15,
                    "orderflow_label": "DISTRIBUCION",
                    "orderflow_score": -0.11,
                    "absorption_detected": False,
                },
                "structure": {
                    "nearest_support": 122.0,
                    "nearest_resistance": 136.0,
                    "pivot_pp": 129.0,
                    "s1": 121.0,
                    "r1": 137.0,
                    "vpoc": 128.5,
                    "risk_reward_ratio": 0.75,
                    "structure_signal": "NEAR_RESISTANCE",
                    "structure_score": -0.22,
                },
                "gamma": {"source": "unavailable"},
            },
            xss_payload: {
                "spot": 50.0,
                "sector": f"Sector {attr_payload}",
                "combined_signal": "NEUTRAL",
                "combined_score": 0.0,
                "orderflow": {},
                "structure": {},
                "gamma": {"source": "unavailable"},
            },
        },
        "radar_order": ["AAPL", "NVDA", xss_payload],
    }
    (cfg.reports_dir / "quant_intel.json").write_text(json.dumps(intel_payload), encoding="utf-8")

    # Block any external HTTP calls
    real_request = requests.Session.request

    def _guard_requests(self: requests.Session, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        if not str(url).startswith("http://127.0.0.1:"):
            raise AssertionError(f"Unexpected external HTTP call from /calls: {url}")
        return real_request(self, method, url, *args, **kwargs)

    def _forbid_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected urlopen call: {args}")

    monkeypatch.setattr(requests.Session, "request", _guard_requests)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    server = create_web_server(cfg, host="127.0.0.1", port=0, token=secret)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"

        # Auth checks
        for path in ("/calls", "/api/calls"):
            assert requests.get(f"{base_url}{path}", timeout=5.0).status_code == 401
            assert requests.get(f"{base_url}{path}?token=wrong", timeout=5.0).status_code == 401
            assert requests.post(f"{base_url}{path}", json={}, timeout=5.0).status_code == 405
            assert requests.delete(f"{base_url}{path}", timeout=5.0).status_code == 405

        r_html = requests.get(f"{base_url}/calls?token={secret}", timeout=5.0)
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers.get("Content-Type", "")
        html_text = r_html.text

        # Navigation links & rename across /, /learn, and /calls
        r_root = requests.get(f"{base_url}/?token={secret}", timeout=5.0)
        r_learn = requests.get(f"{base_url}/learn?token={secret}", timeout=5.0)
        assert r_root.status_code == 200 and 'href="/calls"' in r_root.text
        assert r_learn.status_code == 200 and 'href="/calls"' in r_learn.text
        assert ">Calls</a>" in r_root.text
        assert ">Calls</a>" in r_learn.text
        assert ">Calls</a>" in html_text
        assert "calls en cristiano" not in r_root.text.lower()
        assert "calls en cristiano" not in r_learn.text.lower()
        assert "calls en cristiano" not in html_text.lower()
        assert "en cristiano" not in html_text.lower()
        assert "<title>QuantBot · Calls</title>" in html_text
        assert 'href="/"' in html_text
        assert 'href="/learn"' in html_text

        # Zero secrets, zero private paths, offline LAN-safe
        assert secret not in html_text
        assert str(tmp_path) not in html_text
        low = html_text.lower()
        assert "https://" not in low
        assert "<script src=" not in low
        assert '<link rel="stylesheet" href="http' not in low
        assert "onclick=" not in low
        assert 'id="calls-radar-table"' in html_text
        assert 'id="chart-plan-panel"' in html_text
        assert 'id="calls-chart-data"' in html_text
        assert 'id="plan-math-details"' in html_text
        assert 'id="plan-math-body"' in html_text
        assert html_text.count('<details class="math-details">') == 7  # 4 commodities + 3 stocks
        assert 'execCommand("copy")' in html_text

        # XSS escaping (HTML + embedded JSON data block)
        assert xss_payload not in html_text
        assert attr_payload not in html_text
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_text
        assert "&quot; onmouseover=&quot;evil()" in html_text
        json_match = re.search(
            r'<script\s+id="calls-chart-data"\s+type="application/json">(.*?)</script>',
            html_text,
            flags=re.S | re.I,
        )
        assert json_match is not None
        raw_json_block = json_match.group(1)
        assert "<script" not in raw_json_block.lower()
        assert "</script" not in raw_json_block.lower()
        chart_payload = json.loads(raw_json_block)
        assert chart_payload["default_key"] == "stock:0"
        assert len(chart_payload["items"]) >= 7
        expected_mb_keys = {
            "decision_rule_es",
            "support_resistance_es",
            "levels_summary",
            "formulas",
            "strategy_impact_es",
            "caveat_es",
        }
        for plan_item in chart_payload["items"].values():
            assert expected_mb_keys <= set(plan_item["math_breakdown"].keys())

        # API JSON check with Bearer auth
        r_api = requests.get(
            f"{base_url}/api/calls",
            headers={"Authorization": f"Bearer {secret}"},
            timeout=5.0,
        )
        assert r_api.status_code == 200
        api_text = r_api.text
        assert secret not in api_text
        assert str(tmp_path) not in api_text
        data = r_api.json()
        assert len(data["commodities"]) == 4
        assert all(c["tradable"] is False for c in data["commodities"])
        for comm in data["commodities"]:
            assert {
                "support_20d",
                "support_63d",
                "sma_50",
                "sma_126",
                "resistance_20d",
                "resistance_126d",
            } <= set(comm["chart_levels"].keys())
            assert len(comm["chart_lines"]) == 7
            assert comm["copy_text_es"]
            mb = comm["math_breakdown"]
            assert expected_mb_keys <= set(mb.keys())
            assert len(mb["levels_summary"]) >= 6
            assert len(mb["formulas"]) >= 4
            assert mb["decision_rule_es"] and mb["support_resistance_es"]
        assert data["active_commodity_sector_tilts"]["Energy"] > 0.0
        aapl = next(c for c in data["stock_calls"] if c["symbol"] == "AAPL")
        nvda = next(c for c in data["stock_calls"] if c["symbol"] == "NVDA")
        assert aapl["in_paper_portfolio"] is True
        assert aapl["verdict_code"] == "BUY_SETUP"
        assert aapl["levels"]["vpoc"] == 220.0
        assert aapl["levels"]["pivot_pp"] == 223.0
        assert aapl["levels"]["s1"] == 211.0
        assert aapl["levels"]["r1"] == 247.0
        assert aapl["levels"]["vwap_5d"] == 221.5
        assert aapl["flow_plain_es"] == "Entrando fuerte · Absorción"
        assert aapl["gamma_plain_es"] == "Calma (amortigua)"
        assert len(aapl["chart_lines"]) >= 9
        aapl_prices = [ln["price"] for ln in aapl["chart_lines"]]
        assert aapl_prices == sorted(aapl_prices, reverse=True)
        assert "VPOC" in aapl["copy_text_es"] and "S1" in aapl["copy_text_es"] and "R1" in aapl["copy_text_es"]
        assert nvda["news_red_flag"] is True
        assert nvda["verdict_code"] == "AVOID"
        assert nvda["flow_plain_es"] == "Saliendo"
        assert nvda["gamma_plain_es"] == "Sin opciones hoy"
        assert nvda["copy_text_es"]

        for stk in data["stock_calls"]:
            mb = stk["math_breakdown"]
            assert expected_mb_keys <= set(mb.keys())
            assert mb["decision_rule_es"] and mb["support_resistance_es"]
            assert mb["strategy_impact_es"] and mb["caveat_es"]
            assert len(mb["formulas"]) >= 5
        aapl_mb = aapl["math_breakdown"]
        aapl_mb_txt = json.dumps(aapl_mb, ensure_ascii=False)
        assert "145.50M USD" in aapl_mb_txt
        assert "0.45·structure_score" in aapl_mb_txt
        assert "BUY_SETUP" in aapl_mb["decision_rule_es"]
        nvda_mb = nvda["math_breakdown"]
        nvda_mb_txt = json.dumps(nvda_mb, ensure_ascii=False)
        assert "source=unavailable" in nvda_mb_txt
        assert "55%" in nvda_mb_txt and "45%" in nvda_mb_txt
        assert "ALERTA ROJA RSS ACTIVA" in nvda_mb["strategy_impact_es"]

        # Validate inline JS syntax for all non-JSON scripts if node is available
        node_bin = shutil.which("node")
        if node_bin:
            scripts = [
                body
                for attrs, body in re.findall(r"<script(\s[^>]*)?>(.*?)</script>", html_text, flags=re.S | re.I)
                if "application/json" not in (attrs or "").lower()
            ]
            assert len(scripts) >= 1
            for idx, js_src in enumerate(scripts):
                js_file = tmp_path / f"calls_{idx}.js"
                js_file.write_text(js_src, encoding="utf-8")
                proc = subprocess.run(
                    [node_bin, "--check", str(js_file)],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                assert proc.returncode == 0, f"JS syntax error in /calls script {idx}: {proc.stderr}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_calls_graceful_empty_state(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    assert not cfg.cache_db_path.exists()
    assert not cfg.paper_db_path.exists()
    assert not (cfg.reports_dir / "quant_intel.json").exists()

    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        r_html = requests.get(f"{base_url}/calls", timeout=5.0)
        r_api = requests.get(f"{base_url}/api/calls", timeout=5.0)
        assert r_html.status_code == 200
        assert r_api.status_code == 200
        data = r_api.json()
        assert data["market_climate"]["available"] is False
        assert data["stock_calls"] == []
        assert len(data["commodities"]) == 4
        assert all(
            c["available"] is False
            and c["tradable"] is False
            and all(v is None for v in c["chart_levels"].values())
            and c["chart_lines"] == []
            and c["copy_text_es"] == ""
            and set(c["math_breakdown"].keys()) == {
                "decision_rule_es",
                "support_resistance_es",
                "levels_summary",
                "formulas",
                "strategy_impact_es",
                "caveat_es",
            }
            and c["math_breakdown"]["levels_summary"] == []
            and c["math_breakdown"]["formulas"] == []
            and "UNAVAILABLE" in c["math_breakdown"]["decision_rule_es"]
            for c in data["commodities"]
        )
        assert "https://" not in r_html.text.lower()
        assert "calls en cristiano" not in r_html.text.lower()
        assert "en cristiano" not in r_html.text.lower()
        assert r_html.text.count('<details class="math-details">') == 4
        assert 'id="plan-math-details"' in r_html.text
        # Must NOT create any SQLite DB files
        assert not cfg.cache_db_path.exists()
        assert not cfg.paper_db_path.exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
