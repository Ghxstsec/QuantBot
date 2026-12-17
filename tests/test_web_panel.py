"""Tests for QuantBot read-only LAN HTTP web panel."""

from __future__ import annotations

import json
import threading
from pathlib import Path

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
