"""Tests for LocalPaperBroker SQLite WAL, idempotency, persistence, and PaperTradingDaemon."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.broker import LocalPaperBroker
from quantbot.config import UNIVERSE_STOCKS, StrategyConfig
from quantbot.daemon import PaperTradingDaemon
from quantbot.models import NewsItem, NewsRiskSummary, Order, Quote, UniverseStock


def _make_config(tmp_path: Path) -> StrategyConfig:
    return StrategyConfig(
        initial_capital=100_000.0,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "market_cache.db",
        paper_db_path=tmp_path / "data" / "paper_trading.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )


def test_local_paper_broker_wal_and_idempotency(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    broker = LocalPaperBroker(config)

    with sqlite3.connect(config.paper_db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    order = Order(
        client_order_id="idem-buy-aapl-1",
        symbol="AAPL",
        side="BUY",
        quantity=50.0,
        order_type="MARKET",
        ref_price=200.0,
        reason="unit_test",
        created_at="2025-01-10T15:00:00+00:00",
    )
    fill1 = broker.submit_order(order, daily_vol_bps=150.0, instrument_type="EQUITY")
    snap1 = broker.get_snapshot()
    pos1 = broker.get_positions()

    # Resubmit exact same client_order_id -> identical Fill, no double position or double cash deduction
    fill2 = broker.submit_order(order, daily_vol_bps=150.0, instrument_type="EQUITY")
    snap2 = broker.get_snapshot()
    pos2 = broker.get_positions()

    assert fill2 == fill1
    assert snap2.cash == snap1.cash
    assert pos2["AAPL"].quantity == pos1["AAPL"].quantity == 50.0
    assert len(broker.get_recent_fills(limit=10)) == 1


def test_local_paper_broker_persistence_and_recovery(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    broker = LocalPaperBroker(config)

    buy_order = Order(
        client_order_id="persist-buy-1",
        symbol="MSFT",
        side="BUY",
        quantity=40.0,
        order_type="MARKET",
        ref_price=400.0,
        reason="buy_test",
        created_at="2025-01-10T15:00:00+00:00",
    )
    sell_order = Order(
        client_order_id="persist-sell-1",
        symbol="MSFT",
        side="SELL",
        quantity=15.0,
        order_type="MARKET",
        ref_price=410.0,
        reason="sell_test",
        created_at="2025-01-10T16:00:00+00:00",
    )
    broker.submit_order(buy_order)
    broker.submit_order(sell_order)

    expected_snap = broker.get_snapshot()
    expected_positions = broker.get_positions()
    expected_fills = broker.get_recent_fills(limit=10)

    # Re-instantiate fresh broker pointing to the same SQLite DB
    recovered = LocalPaperBroker(config)
    assert recovered.get_snapshot().cash == expected_snap.cash
    assert recovered.get_positions() == expected_positions
    assert recovered.get_recent_fills(limit=10) == expected_fills


class _MockDataProvider:
    def __init__(self, panel: dict[str, pd.DataFrame]) -> None:
        self._panel = panel

    def fetch_universe_panel(
        self,
        stocks: list[UniverseStock] | tuple[UniverseStock, ...] = UNIVERSE_STOCKS,
        range_str: str = "10y",
        max_workers: int = 4,
        force_refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        return self._panel

    def fetch_live_quotes(self, symbols: list[str]) -> dict[str, Quote]:
        now_iso = datetime.now(timezone.utc).isoformat()
        quotes: dict[str, Quote] = {}
        for sym in symbols:
            df = self._panel.get(sym)
            if df is not None and not df.empty:
                quotes[sym] = Quote(
                    symbol=sym,
                    price=float(df["close"].iloc[-1]),
                    timestamp=now_iso,
                    instrument_type="EQUITY",
                    volume=float(df["volume"].iloc[-1]),
                )
        return quotes


class _MockNewsAnalyzer:
    def __init__(self, red_flag_symbol: str) -> None:
        self._red_flag_symbol = red_flag_symbol

    def fetch_batch_news_risk(self, symbols: list[str]) -> dict[str, NewsRiskSummary]:
        results: dict[str, NewsRiskSummary] = {}
        for sym in symbols:
            if sym == self._red_flag_symbol:
                results[sym] = NewsRiskSummary(
                    symbol=sym,
                    score=-0.8,
                    red_flag=True,
                    headline_count=1,
                    alerts=[
                        NewsItem(
                            symbol=sym,
                            title="Company faces SEC investigation and accounting restatement",
                            published="",
                            link="",
                            sentiment=-1.0,
                            red_flag=True,
                            matched_terms=["sec investigation", "accounting restatement"],
                        )
                    ],
                )
            else:
                results[sym] = NewsRiskSummary(
                    symbol=sym,
                    score=0.25,
                    red_flag=False,
                    headline_count=1,
                    alerts=[],
                )
        return results


def _build_daemon_panel(n_stocks: int = 40, n_days: int = 340) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    panel: dict[str, pd.DataFrame] = {}

    for idx, stock in enumerate(UNIVERSE_STOCKS[:n_stocks]):
        # Give index 0 (AAPL) the strongest uptrend so it is guaranteed top-ranked
        slope = 0.0022 if idx == 0 else 0.0006 + (idx % 10) * 0.0001
        noise = rng.normal(0.0, 0.008, size=n_days)
        close = 100.0 * np.exp(np.cumsum(slope + noise))
        open_px = close * 0.999
        high = close * 1.008
        low = close * 0.992
        panel[stock.symbol] = pd.DataFrame(
            {
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "raw_close": close,
                "volume": np.full(n_days, 1_500_000.0),
            },
            index=dates,
        )
    return panel


def test_paper_trading_daemon_cycles_and_red_flag_block(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    panel = _build_daemon_panel(n_stocks=40, n_days=340)
    red_flag_sym = UNIVERSE_STOCKS[0].symbol

    broker = LocalPaperBroker(config)
    daemon = PaperTradingDaemon(
        config=config,
        broker=broker,
        provider=_MockDataProvider(panel),  # type: ignore[arg-type]
        news_analyzer=_MockNewsAnalyzer(red_flag_sym),  # type: ignore[arg-type]
    )

    cycle1 = daemon.run_once(force_rebalance=True)
    assert cycle1["rebalanced"] is True
    assert cycle1["orders_executed"] > 0
    assert red_flag_sym in cycle1["news_red_flags"]
    assert red_flag_sym not in broker.get_positions()
    assert len(broker.get_recent_alerts(limit=10)) >= 1

    with sqlite3.connect(config.paper_db_path) as conn:
        hb_rows = conn.execute("SELECT status, note FROM heartbeats").fetchall()
    assert len(hb_rows) == 1
    assert hb_rows[0][0] == "OK"

    # Second non-forced cycle on same day must not rebalance prematurely
    cycle2 = daemon.run_once(force_rebalance=False)
    assert cycle2["rebalanced"] is False
    assert cycle2["orders_executed"] == 0

    with sqlite3.connect(config.paper_db_path) as conn:
        hb_count = conn.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0]
    assert hb_count == 2
