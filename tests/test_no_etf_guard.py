"""Tests enforcing the zero-ETF / individual-equity-only guard across modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from quantbot.broker import LocalPaperBroker
from quantbot.config import StrategyConfig, assert_tradable_equity
from quantbot.data_provider import YahooDataProvider
from quantbot.models import NonEquityInstrumentError, Order
from quantbot.strategy import HybridEquityAlphaStrategy


def _make_ohlcv(n_days: int = 260) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    close = np.linspace(100.0, 140.0, n_days)
    return pd.DataFrame(
        {
            "open": close * 0.998,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "raw_close": close,
            "volume": np.full(n_days, 1_500_000.0),
        },
        index=dates,
    )


@pytest.mark.parametrize(
    ("symbol", "instrument_type"),
    [
        ("SPY", None),
        ("QQQ", None),
        ("VOO", None),
        ("^GSPC", None),
        ("", None),
        ("   ", None),
        ("AAPL", "ETF"),
        ("MSFT", "INDEX"),
        ("NVDA", "MUTUALFUND"),
    ],
)
def test_assert_tradable_equity_rejects_non_equities(
    symbol: str,
    instrument_type: str | None,
) -> None:
    with pytest.raises(NonEquityInstrumentError):
        assert_tradable_equity(symbol, instrument_type)


def test_assert_tradable_equity_allows_equity() -> None:
    assert_tradable_equity("AAPL", "EQUITY")
    assert_tradable_equity(" aapl ", " equity ")


def test_yahoo_data_provider_rejects_etf_before_http_and_via_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = YahooDataProvider(cache_db_path=tmp_path / "cache.db", min_request_interval=0.0)

    def _forbid_http(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("HTTP request should not be executed for blocked ticker")

    monkeypatch.setattr(requests.Session, "get", _forbid_http)

    for blocked in ("SPY", "^GSPC", "QQQ"):
        with pytest.raises(NonEquityInstrumentError):
            provider.fetch_equity_history(blocked)

    class _MockResponse:
        status_code = 200
        headers: dict[str, str] = {}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict[str, Any]:
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {"instrumentType": "ETF"},
                            "timestamp": [1704205800],
                            "indicators": {
                                "quote": [
                                    {
                                        "open": [100.0],
                                        "high": [101.0],
                                        "low": [99.0],
                                        "close": [100.5],
                                        "volume": [100_000],
                                    }
                                ]
                            },
                        }
                    ],
                    "error": None,
                }
            }

    monkeypatch.setattr(requests.Session, "get", lambda *a, **kw: _MockResponse())

    with pytest.raises(NonEquityInstrumentError):
        provider.fetch_equity_history("FAKEETF", force_refresh=True)


def test_strategy_and_broker_reject_non_equity(tmp_path: Path) -> None:
    config = StrategyConfig(
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        cache_db_path=tmp_path / "data" / "cache.db",
        paper_db_path=tmp_path / "data" / "paper.db",
        log_path=tmp_path / "data" / "quantbot.log",
    )
    strategy = HybridEquityAlphaStrategy(config)
    df = _make_ohlcv()

    for bad_sym in ("SPY", "^GSPC"):
        with pytest.raises(NonEquityInstrumentError):
            strategy.compute_signals(
                as_of_date=df.index[-1],
                panel={bad_sym: df},
                sector_map={bad_sym: "Index"},
            )

    broker = LocalPaperBroker(config)
    for sym, inst in (("SPY", "EQUITY"), ("AAPL", "ETF"), ("^GSPC", "INDEX")):
        order = Order(
            client_order_id=f"test-{sym}-{inst}",
            symbol=sym,
            side="BUY",
            quantity=10.0,
            order_type="MARKET",
            ref_price=150.0,
            reason="guard_test",
            created_at="2025-01-10T15:00:00+00:00",
        )
        with pytest.raises(NonEquityInstrumentError):
            broker.submit_order(order, instrument_type=inst)
