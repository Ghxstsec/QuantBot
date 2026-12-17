"""Command-line interface for quantbot backtesting, paper trading, and reporting."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

from quantbot.broker import AlpacaPaperBroker, BrokerAdapter, LocalPaperBroker
from quantbot.config import SECTOR_MAP, StrategyConfig, assert_tradable_equity
from quantbot.daemon import PaperTradingDaemon, _call_fetch_universe_panel
from quantbot.report import generate_html_report


def _to_serializable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def _make_broker(broker_kind: str, config: StrategyConfig) -> BrokerAdapter:
    if broker_kind == "alpaca":
        return AlpacaPaperBroker(config=config)
    return LocalPaperBroker(config=config)


def _call_fetch_benchmark(provider: Any, refresh: bool = False) -> Any:
    fn = provider.fetch_benchmark_history
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "refresh" in params:
        kwargs["refresh"] = refresh
    elif "force_refresh" in params:
        kwargs["force_refresh"] = refresh
    return fn(**kwargs)


def _cmd_backtest(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.backtest import run_full_evaluation
    from quantbot.data_provider import YahooDataProvider

    config.ensure_dirs()
    provider = YahooDataProvider(config.cache_db_path)
    symbols = list(SECTOR_MAP.keys())
    panel = _call_fetch_universe_panel(provider, symbols, refresh=args.refresh)
    benchmark_df = _call_fetch_benchmark(provider, refresh=args.refresh)
    result = run_full_evaluation(panel, benchmark_df, SECTOR_MAP, config)

    metrics_path = config.reports_dir / "backtest_metrics.json"
    if not metrics_path.exists() and result is not None:
        metrics_path.write_text(
            json.dumps(_to_serializable(result), indent=2, default=str),
            encoding="utf-8",
        )
    html_path = generate_html_report(config, metrics_json_path=metrics_path)
    print(json.dumps({"metrics_json": str(metrics_path), "report_html": str(html_path), "result": _to_serializable(result)}, indent=2, default=str))
    return 0


def _cmd_run_once(args: argparse.Namespace, config: StrategyConfig) -> int:
    broker = _make_broker(args.broker, config)
    daemon = PaperTradingDaemon(config=config, broker=broker)
    summary = daemon.run_once(force_rebalance=args.force_rebalance)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_daemon(args: argparse.Namespace, config: StrategyConfig) -> int:
    broker = _make_broker(args.broker, config)
    daemon = PaperTradingDaemon(config=config, broker=broker)
    daemon.run_forever(poll_seconds=args.poll_seconds, max_cycles=args.cycles)
    return 0


def _cmd_status(_args: argparse.Namespace, config: StrategyConfig) -> int:
    broker = LocalPaperBroker(config)
    snap = broker.get_snapshot()
    positions = broker.get_positions()
    fills = broker.get_recent_fills(limit=10)
    alerts = broker.get_recent_alerts(limit=10)
    payload = {
        "snapshot": _to_serializable(snap),
        "last_rebalance_date": broker.get_last_rebalance_date(),
        "positions": _to_serializable(list(positions.values())),
        "recent_fills": _to_serializable(fills),
        "recent_alerts": alerts,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_report(_args: argparse.Namespace, config: StrategyConfig) -> int:
    out_path = generate_html_report(config)
    print(str(out_path))
    return 0


def _cmd_check_news(args: argparse.Namespace, _config: StrategyConfig) -> int:
    from quantbot.news_sentiment import YahooRSSNewsAnalyzer

    symbols = [s.strip().upper() for s in (args.symbols or list(SECTOR_MAP.keys())[:10])]
    for sym in symbols:
        assert_tradable_equity(sym, "EQUITY")
    analyzer = YahooRSSNewsAnalyzer()
    risks = analyzer.fetch_batch_news_risk(symbols)
    print(json.dumps(_to_serializable(risks), indent=2, default=str))
    return 0


def _cmd_web(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.web_panel import serve_web_panel

    serve_web_panel(config, host=args.host, port=args.port, token=args.token)
    return 0


def _make_common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--capital",
        type=float,
        default=argparse.SUPPRESS,
        help="Initial paper-trading capital in USD (default: QUANTBOT_INITIAL_CAPITAL or 3000)",
    )
    common.add_argument(
        "--top-k",
        type=int,
        default=argparse.SUPPRESS,
        help="Maximum target stocks in portfolio (default: QUANTBOT_TOP_K or 8)",
    )
    common.add_argument(
        "--data-dir",
        type=str,
        default=argparse.SUPPRESS,
        help="Directory for SQLite databases and logs (default: QUANTBOT_DATA_DIR or ./data)",
    )
    common.add_argument(
        "--reports-dir",
        type=str,
        default=argparse.SUPPRESS,
        help="Directory for HTML/JSON reports (default: QUANTBOT_REPORTS_DIR or ./reports)",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _make_common_parser()
    parser = argparse.ArgumentParser(
        prog="quantbot",
        parents=[common],
        description="QuantBot Hybrid Individual Equity Alpha & Paper Trading CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bt = sub.add_parser("backtest", parents=[common], help="Run full backtest, walk-forward, and stress tests")
    p_bt.add_argument("--refresh", action="store_true", help="Refresh cached market data")

    p_ro = sub.add_parser("run-once", parents=[common], help="Execute one live paper-trading monitoring/rebalance cycle")
    p_ro.add_argument("--force-rebalance", action="store_true", help="Force immediate rebalance")
    p_ro.add_argument("--broker", choices=("local", "alpaca"), default="local")

    p_dm = sub.add_parser("daemon", parents=[common], help="Run 24/7 autonomous paper-trading daemon")
    p_dm.add_argument("--poll-seconds", type=int, default=300, help="Polling interval while market open")
    p_dm.add_argument("--cycles", type=int, default=None, help="Optional maximum number of cycles")
    p_dm.add_argument("--broker", choices=("local", "alpaca"), default="local")

    sub.add_parser("status", parents=[common], help="Show local paper portfolio snapshot, positions, fills, and alerts")
    sub.add_parser("report", parents=[common], help="Generate self-contained HTML dashboard")

    p_news = sub.add_parser("check-news", parents=[common], help="Check Yahoo Finance RSS news risk for equities")
    p_news.add_argument("--symbols", nargs="+", default=None, help="Equity tickers to inspect")

    default_host = os.environ.get("QUANTBOT_HOST", "0.0.0.0")
    default_port = int(os.environ.get("QUANTBOT_PORT", "8501"))
    p_web = sub.add_parser("web", parents=[common], help="Run read-only LAN web monitoring panel")
    p_web.add_argument("--host", default=default_host, help=f"Bind host address (default: {default_host})")
    p_web.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port})")
    p_web.add_argument("--token", default=None, help="Optional auth token (or QUANTBOT_WEB_TOKEN env)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = StrategyConfig.from_env(
        initial_capital=getattr(args, "capital", None),
        top_k=getattr(args, "top_k", None),
        data_dir=getattr(args, "data_dir", None),
        reports_dir=getattr(args, "reports_dir", None),
    )

    handlers = {
        "backtest": _cmd_backtest,
        "run-once": _cmd_run_once,
        "daemon": _cmd_daemon,
        "status": _cmd_status,
        "report": _cmd_report,
        "check-news": _cmd_check_news,
        "web": _cmd_web,
    }
    return handlers[args.command](args, config)
