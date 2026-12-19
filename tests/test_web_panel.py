"""Tests for QuantBot read-only LAN HTTP web panel."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import requests

from quantbot.broker import LocalPaperBroker
from quantbot.config import StrategyConfig
from quantbot.models import Order, Quote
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


def _populate_test_state(cfg: StrategyConfig) -> None:
    broker = LocalPaperBroker(cfg)
    broker.submit_order(
        Order(
            client_order_id="web-buy-aapl-1",
            symbol="AAPL",
            side="BUY",
            quantity=30.0,
            order_type="MARKET",
            ref_price=220.0,
            reason="rebalance",
            created_at="2026-01-15T15:00:00+00:00",
        ),
        instrument_type="EQUITY",
    )
    broker.submit_order(
        Order(
            client_order_id="web-buy-nvda-1",
            symbol="NVDA",
            side="BUY",
            quantity=40.0,
            order_type="MARKET",
            ref_price=135.0,
            reason="rebalance",
            created_at="2026-01-15T15:01:00+00:00",
        ),
        instrument_type="EQUITY",
    )
    broker.mark_to_market(
        {
            "AAPL": Quote(symbol="AAPL", price=225.0, timestamp="2026-01-15T16:00:00+00:00", instrument_type="EQUITY"),
            "NVDA": Quote(symbol="NVDA", price=140.0, timestamp="2026-01-15T16:00:00+00:00", instrument_type="EQUITY"),
        }
    )

    # Create > 200 points to verify curve downsampling in /api/overview
    n_pts = 260
    dates = [f"2025-01-{(i % 28) + 1:02d}" for i in range(n_pts)]
    base_eq = [round(100_000.0 + i * 250.0, 2) for i in range(n_pts)]
    bench_eq = [round(100_000.0 + i * 150.0, 2) for i in range(n_pts)]
    dd = [round(-0.001 * (i % 15), 6) for i in range(n_pts)]

    backtest_payload = {
        "generated_at": "2026-01-15T16:05:00+00:00",
        "metrics": {
            "base": {
                "name": "Hybrid Alpha Base",
                "start_date": "2018-01-02",
                "end_date": "2026-01-15",
                "cagr": 0.162,
                "total_return": 2.31,
                "ann_vol": 0.175,
                "sharpe": 1.18,
                "sortino": 1.65,
                "max_drawdown": -0.194,
                "calmar": 0.84,
                "annual_turnover": 1.4,
                "total_trades": 210,
                "win_rate": 0.57,
                "profit_factor": 1.45,
                "annual_returns": {"2024": 0.24, "2025": 0.19},
            },
            "benchmark_sp500": {
                "name": "S&P 500",
                "start_date": "2018-01-02",
                "end_date": "2026-01-15",
                "cagr": 0.118,
                "total_return": 1.44,
                "ann_vol": 0.185,
                "sharpe": 0.72,
                "sortino": 1.01,
                "max_drawdown": -0.339,
                "calmar": 0.35,
                "annual_turnover": 0.0,
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "annual_returns": {"2024": 0.23, "2025": 0.14},
            },
        },
        "curves": {
            "base": {"dates": dates, "equity": base_eq, "drawdown": dd},
            "benchmark_sp500": {"dates": dates, "equity": bench_eq, "drawdown": dd},
        },
    }
    (cfg.reports_dir / "backtest_metrics.json").write_text(
        json.dumps(backtest_payload), encoding="utf-8"
    )


def test_web_panel_endpoints_and_readonly(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _populate_test_state(cfg)

    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        resp_html = requests.get(f"{base_url}/", timeout=5.0)
        assert resp_html.status_code == 200
        assert "text/html" in resp_html.headers.get("Content-Type", "")
        assert "QuantBot" in resp_html.text
        assert "/api/overview" in resp_html.text

        resp_health = requests.get(f"{base_url}/api/health", timeout=5.0)
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["paper_db_exists"] is True
        assert health["backtest_exists"] is True
        assert health["server_ram_mb"] > 0

        resp_ov = requests.get(f"{base_url}/api/overview", timeout=5.0)
        assert resp_ov.status_code == 200
        ov = resp_ov.json()
        symbols = {pos["symbol"] for pos in ov["positions"]}
        assert {"AAPL", "NVDA"} <= symbols
        assert ov["account"]["equity"] > 0
        assert ov["system"]["ram_total_mb"] > 0
        assert ov["backtest"]["metrics"]["base"]["cagr"] == 0.162
        assert len(ov["backtest"]["curves"]["base"]["dates"]) <= 200
        assert len(ov["fills"]) == 2
        assert len(ov["equity_history"]) == 1

        resp_post = requests.post(f"{base_url}/api/overview", json={}, timeout=5.0)
        assert resp_post.status_code == 405

        resp_del = requests.delete(f"{base_url}/api/overview", timeout=5.0)
        assert resp_del.status_code == 405
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_web_panel_token_authentication(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="secret123")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        resp_unauth = requests.get(f"{base_url}/api/overview", timeout=5.0)
        assert resp_unauth.status_code == 401

        resp_bad = requests.get(f"{base_url}/api/overview?token=wrong", timeout=5.0)
        assert resp_bad.status_code == 401

        resp_query = requests.get(f"{base_url}/api/overview?token=secret123", timeout=5.0)
        assert resp_query.status_code == 200
        assert resp_query.json()["paper_db_exists"] is False

        resp_bearer = requests.get(
            f"{base_url}/api/overview",
            headers={"Authorization": "Bearer secret123"},
            timeout=5.0,
        )
        assert resp_bearer.status_code == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_navigation_and_readonly_methods(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _populate_test_state(cfg)
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        root = requests.get(f"{base_url}/", timeout=5.0)
        assert root.status_code == 200
        assert 'href="/learn"' in root.text

        learn = requests.get(f"{base_url}/learn", timeout=5.0)
        assert learn.status_code == 200
        assert "text/html" in learn.headers.get("Content-Type", "")
        assert "Laboratorio Quant" in learn.text
        assert 'href="/"' in learn.text
        # Offline LAN-safe: zero external CDN script/link tags
        assert "<script src=" not in learn.text.lower()
        assert '<link rel="stylesheet" href="http' not in learn.text.lower()
        assert "https://" not in learn.text.lower()

        api = requests.get(f"{base_url}/api/learn", timeout=5.0)
        assert api.status_code == 200
        assert "application/json" in api.headers.get("Content-Type", "")

        for path in ("/learn", "/api/learn"):
            assert requests.post(f"{base_url}{path}", json={}, timeout=5.0).status_code == 405
            assert requests.delete(f"{base_url}{path}", timeout=5.0).status_code == 405
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_authorization_and_no_secret_or_private_path_leak(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _populate_test_state(cfg)
    secret = "secret_learn_tok_987"
    server = create_web_server(cfg, host="127.0.0.1", port=0, token=secret)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        for path in ("/learn", "/api/learn"):
            assert requests.get(f"{base_url}{path}", timeout=5.0).status_code == 401
            assert requests.get(f"{base_url}{path}?token=wrong", timeout=5.0).status_code == 401

        r_html = requests.get(f"{base_url}/learn?token={secret}", timeout=5.0)
        assert r_html.status_code == 200
        assert secret not in r_html.text
        assert str(tmp_path) not in r_html.text

        r_api = requests.get(
            f"{base_url}/api/learn",
            headers={"Authorization": f"Bearer {secret}"},
            timeout=5.0,
        )
        assert r_api.status_code == 200
        assert secret not in r_api.text
        assert str(tmp_path) not in r_api.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_html_escaping_against_xss(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    xss_payload = "<script>alert('xss')</script>"
    attr_payload = '" onmouseover="evil()'
    (cfg.reports_dir / "arena_metrics.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "run_id": f"run-{xss_payload}",
                "metrics": {
                    "hybrid_alpha": {
                        "name": f"Estrategia {attr_payload}",
                        "cagr": None,
                        "total_trades": 0,
                        "null_reasons": {"cagr": xss_payload},
                    }
                },
                "curves": {},
            }
        ),
        encoding="utf-8",
    )
    (cfg.reports_dir / "decision_traces.json").write_text(
        json.dumps(
            [
                {
                    "trace_id": "t1",
                    "strategy_id": "hybrid_alpha",
                    "date": "2025-01-02",
                    "symbol": xss_payload,
                    "inputs_available": {"note": xss_payload},
                }
            ]
        ),
        encoding="utf-8",
    )
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        resp = requests.get(f"http://127.0.0.1:{server.server_address[1]}/learn", timeout=5.0)
        assert resp.status_code == 200
        assert xss_payload not in resp.text
        assert attr_payload not in resp.text
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in resp.text
        assert "&quot; onmouseover=&quot;evil()" in resp.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_missing_artifacts_and_no_intel_substitution(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    # Write quant_intel.json only — must NOT be substituted for decision_traces!
    (cfg.reports_dir / "quant_intel.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-01-10T16:00:00+00:00",
                "macro": {"regime": "EXPANSION_RISK_ON"},
                "symbols": {"AAPL": {"combined_signal": "BREAKOUT"}},
                "radar_order": ["AAPL"],
            }
        ),
        encoding="utf-8",
    )
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        api = requests.get(f"{base_url}/api/learn", timeout=5.0).json()
        codes = {w["code"] for w in api["compare"]["warnings"]}
        assert "missing_arena_metrics" in codes
        assert "missing_backtest_metrics" in codes
        assert api["decision_trace"]["available"] is False
        assert api["decision_trace"]["status"] == "no_consta"
        assert api["decision_trace"]["quant_intel_present_but_not_substituted"] is True
        assert api["decision_trace"]["traces"] == []

        page = requests.get(f"{base_url}/learn", timeout=5.0)
        assert page.status_code == 200
        assert "no_consta" in page.text
        assert "NO se sustituye por trazas históricas" in page.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_incompatible_schema_version_and_null_curve_points(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    (cfg.reports_dir / "arena_metrics.json").write_text(
        json.dumps(
            {
                "schema_version": "9.9-future",
                "run_id": "run-incompatible",
                "metrics": {
                    "s1": {
                        "name": "Serie Con Huecos",
                        "cagr": 0.12,
                        "sharpe": None,
                        "null_reasons": {"sharpe": "zero_return_volatility"},
                    },
                    "s2": {"name": "Serie Referencia", "cagr": 0.10, "sharpe": 0.5},
                },
                "curves": {
                    "s1": {
                        "dates": ["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"],
                        "equity": [3000.0, 3050.0, None, 3100.0, 3150.0],
                    },
                    "s2": {
                        "dates": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"],
                        "equity": [3000.0, 3010.0, 3020.0, 3030.0, 3040.0, 3050.0, 3060.0],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        api = requests.get(f"{base_url}/api/learn", timeout=5.0).json()
        codes = {w["code"] for w in api["compare"]["warnings"]}
        assert "schema_incompatible" in codes

        s1 = next(s for s in api["compare"]["aligned_curves"]["series"] if s["key"] == "s1")
        # Leading dates before 2025-01-03 and internal null must stay None (NO backfill, NO ffill)
        assert s1["values"][:2] == [None, None]
        assert s1["values"][4] is None
        assert s1["null_count"] == 3

        page = requests.get(f"{base_url}/learn", timeout=5.0)
        assert page.status_code == 200
        assert "schema_incompatible" in page.text
        # s1 has two disjoint segments around the None gap -> 2 <polyline> elements inside data-series="s1"
        s1_block = page.text.split('data-series="s1">')[1].split("</g>")[0]
        assert s1_block.count("<polyline ") == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_learn_catalog_tags_examples_and_formula_drift_detection() -> None:
    import ast
    from quantbot.learn_catalog import (
        CATALOG_METRICS_SPEC_DIGEST,
        DATA_ORIGIN_TAGS,
        EXPERIMENT_TAGS,
        FORMULA_STATUS_TAGS,
        compute_metrics_spec_digest,
        get_learn_catalog,
    )

    catalog = get_learn_catalog()
    assert catalog["formula_spec_in_sync"] is True
    assert catalog["metrics_spec_digest"] == CATALOG_METRICS_SPEC_DIGEST
    # Mutating spec must change digest so drift is detected
    assert compute_metrics_spec_digest({"changed": True}) != CATALOG_METRICS_SPEC_DIGEST

    repo_root = Path(__file__).resolve().parents[1]
    for section_name in ("lessons", "metrics", "signals"):
        items = catalog[section_name]
        assert len(items) > 0
        seen_ids = set()
        for item in items:
            assert item["id"] not in seen_ids
            seen_ids.add(item["id"])
            tags = item["tags"]
            assert tags["data_origin"] in DATA_ORIGIN_TAGS
            assert tags["experiment_context"] in EXPERIMENT_TAGS
            assert tags["formula_status"] in FORMULA_STATUS_TAGS

            rel_path, sym_name = [part.strip() for part in item["code_ref"].split("::")]
            src_file = repo_root / rel_path
            assert src_file.is_file(), f"Missing code_ref file: {rel_path}"
            tree = ast.parse(src_file.read_text(encoding="utf-8"))
            defined = {
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            assert sym_name in defined, f"Symbol {sym_name} missing in {rel_path}"

    ex = catalog["worked_examples"]
    nav_out = ex["example.nav_drawdown"]["outputs"]
    assert abs(nav_out["total_return"] - (-0.10)) < 1e-12
    assert abs(nav_out["max_drawdown"] - (-0.25)) < 1e-12

    fric_out = ex["example.friction_20bps"]["outputs"]
    assert fric_out["buy_slippage_usd"] == 2.0
    assert fric_out["sell_slippage_usd"] == 2.0
    assert fric_out["round_trip_slippage_usd"] == 4.0

    tl_in = ex["example.causal_timeline_21d"]["inputs"]
    tl_out = ex["example.causal_timeline_21d"]["outputs"]
    assert tl_in["stop_signal_date"] < tl_in["stop_execution_exit_date"]
    assert "exit_date" in tl_in["clock_start_event"]
    assert tl_out["day_20_matured"] is False
    assert tl_out["day_21_matured"] is True
    assert tl_out["category_at_day_21"] == "STOP_LOSS_WHIPSAW"


def test_learn_decision_trace_active_when_captured_and_zero_external_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    cfg = _make_config(tmp_path)
    (cfg.reports_dir / "decision_traces.json").write_text(
        json.dumps(
            [
                {
                    "trace_id": "dt-001",
                    "run_id": "arena-synth-1",
                    "strategy_id": "hybrid_alpha",
                    "date": "2025-02-03",
                    "symbol": "AAPL",
                    "inputs_available": {"ret_12_1": 0.24, "vol_63": 0.22},
                    "score_and_rank": {"composite_score": 0.62, "rank": 2},
                    "filters": {"above_sma100": True, "red_flag": False},
                    "weights": {"target_weight": 0.14},
                    "order": {"side": "BUY", "qty": 2.1, "signal_date": "2025-02-03"},
                    "fill_or_omission": {"status": "FILLED", "execution_date": "2025-02-04", "fill_price": 200.1},
                }
            ]
        ),
        encoding="utf-8",
    )

    real_request = requests.Session.request

    def _guard_requests(self: requests.Session, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        if not str(url).startswith("http://127.0.0.1:"):
            raise AssertionError(f"Unexpected external HTTP call from web panel: {url}")
        return real_request(self, method, url, *args, **kwargs)

    def _forbid_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected urlopen call: {args}")

    monkeypatch.setattr(requests.Session, "request", _guard_requests)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        api = requests.get(f"{base_url}/api/learn", timeout=5.0).json()
        assert api["decision_trace"]["available"] is True
        assert api["decision_trace"]["source_artifact"] == "decision_traces.json"
        tr = api["decision_trace"]["traces"][0]
        assert tr["symbol"] == "AAPL"
        assert tr["fill_or_omission"]["execution_date"] == "2025-02-04"

        page = requests.get(f"{base_url}/learn", timeout=5.0)
        assert page.status_code == 200
        assert "hybrid_alpha · AAPL · 2025-02-03" in page.text
        assert "2025-02-04" in page.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_dashboard_offline_lan_safe_and_structure(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess

    cfg = _make_config(tmp_path)
    _populate_test_state(cfg)
    server = create_web_server(cfg, host="127.0.0.1", port=0, token="")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        resp = requests.get(f"{base_url}/", timeout=5.0)
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("Content-Type", "")
        html = resp.text
        html_low = html.lower()
        assert "<script src=" not in html_low
        assert '<link rel="stylesheet" href="http' not in html_low
        assert "https://" not in html_low

        for dom_id in (
            "link-learn",
            "kpi-equity",
            "arena-chart",
            "intel-gex-chart",
            "chart-equity",
            "chart-drawdown",
            "chart-annual",
            "tbl-positions",
            "tbl-arena-leaderboard",
            "hw-ram-bar",
            "alloc-bar-invested",
        ):
            assert f'id="{dom_id}"' in html, f"Missing DOM id {dom_id}"

        node_bin = shutil.which("node")
        if node_bin:
            scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S | re.I)
            assert len(scripts) >= 1
            for idx, js_src in enumerate(scripts):
                js_file = tmp_path / f"dash_{idx}.js"
                js_file.write_text(js_src, encoding="utf-8")
                proc = subprocess.run(
                    [node_bin, "--check", str(js_file)],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                assert proc.returncode == 0, f"JS syntax error in dashboard script {idx}: {proc.stderr}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
