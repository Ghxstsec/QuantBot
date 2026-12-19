"""Command-line interface for quantbot backtesting, paper trading, and reporting."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
from typing import Any, Sequence

from quantbot.broker import AlpacaPaperBroker, BrokerAdapter, LocalPaperBroker
from quantbot.calendar_us import last_trading_day
from quantbot.config import SECTOR_MAP, StrategyConfig, assert_tradable_equity
from quantbot.daemon import PaperTradingDaemon, _call_fetch_universe_panel, _extract_symbol_df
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


def _cmd_arena_backtest(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.arena import run_arena_backtest
    from quantbot.data_provider import YahooDataProvider

    config.ensure_dirs()
    provider = YahooDataProvider(config.cache_db_path)
    symbols = list(SECTOR_MAP.keys())
    panel = _call_fetch_universe_panel(provider, symbols, refresh=args.refresh)
    benchmark_df = _call_fetch_benchmark(provider, refresh=args.refresh)
    result = run_arena_backtest(panel, benchmark_df, SECTOR_MAP, config)

    arena_metrics_path = config.reports_dir / "arena_metrics.json"
    if not arena_metrics_path.exists() and result is not None:
        arena_metrics_path.write_text(
            json.dumps(_to_serializable(result), indent=2, default=str),
            encoding="utf-8",
        )
    html_path = generate_html_report(config)
    ser = _to_serializable(result)
    summary_data = {k: v for k, v in ser.items() if k != "curves"} if isinstance(ser, dict) else ser
    print(
        json.dumps(
            {
                "arena_metrics_json": str(arena_metrics_path),
                "report_html": str(html_path),
                "summary": summary_data,
            },
            indent=2,
            default=str,
        )
    )
    return 0


def _cmd_arena_run(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.arena import ArenaDaemon

    daemon = ArenaDaemon(
        config,
        include_controls=args.include_ew_controls,
        run_id=args.run_id,
        run_mode=args.run_mode,
        macro_missing_policy=args.macro_missing_policy,
    )
    summary = daemon.run_once(force_rebalance=args.force_rebalance)
    print(json.dumps(_to_serializable(summary), indent=2, default=str))
    return 0


def _cmd_arena_daemon(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.arena import ArenaDaemon

    daemon = ArenaDaemon(
        config,
        include_controls=args.include_ew_controls,
        run_id=args.run_id,
        run_mode=args.run_mode,
        macro_missing_policy=args.macro_missing_policy,
    )
    daemon.run_forever(poll_seconds=args.poll_seconds, max_cycles=args.cycles)
    return 0


def _cmd_arena_status(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.arena import get_arena_live_status

    status = get_arena_live_status(
        config,
        include_controls=args.include_ew_controls,
        include_snapshots=args.snapshots,
        run_id=args.run_id,
    )
    print(json.dumps(_to_serializable(status), indent=2, default=str))
    return 0


def _resolve_intel_symbols(requested: list[str] | None, config: StrategyConfig) -> list[str]:
    """Resolve requested equities or up to 10 active/held universe stocks."""
    selected: list[str] = []
    if requested:
        for raw in requested:
            sym = raw.strip().upper()
            assert_tradable_equity(sym, "EQUITY")
            if sym not in selected:
                selected.append(sym)
        return selected

    try:
        broker = LocalPaperBroker(config)
        positions = broker.get_positions()
        held_sorted = sorted(
            positions.values(),
            key=lambda p: float(getattr(p, "market_value", 0.0) or 0.0),
            reverse=True,
        )
        for pos in held_sorted:
            sym = str(pos.symbol).strip().upper()
            assert_tradable_equity(sym, "EQUITY")
            if sym not in selected:
                selected.append(sym)
                if len(selected) >= 10:
                    return selected
    except Exception:
        pass

    for sym in SECTOR_MAP:
        norm = sym.strip().upper()
        assert_tradable_equity(norm, "EQUITY")
        if norm not in selected:
            selected.append(norm)
            if len(selected) >= 10:
                break
    return selected


def _cmd_quant_intel(args: argparse.Namespace, config: StrategyConfig) -> int:
    from quantbot.data_provider import YahooDataProvider
    from quantbot.macro import MacroDataProvider, evaluate_macro_regime
    from quantbot.microstructure import (
        OptionsGammaAnalyzer,
        build_quant_microstructure_snapshot,
    )

    config.ensure_dirs()
    symbols = _resolve_intel_symbols(args.symbols, config)

    provider = YahooDataProvider(config.cache_db_path)
    panel = _call_fetch_universe_panel(provider, symbols, refresh=args.refresh)

    symbol_dfs: dict[str, Any] = {}
    spot_map: dict[str, float] = {}
    latest_dates: list[str] = []
    for sym in symbols:
        df = _extract_symbol_df(panel, sym)
        if df is None or df.empty:
            continue
        df_sorted = df.sort_index()
        symbol_dfs[sym] = df_sorted
        if "close" in df_sorted.columns and not df_sorted["close"].dropna().empty:
            spot_map[sym] = float(df_sorted["close"].dropna().iloc[-1])
        idx_last = df_sorted.index[-1]
        latest_dates.append(str(idx_last)[:10])

    as_of_date = max(latest_dates) if latest_dates else str(last_trading_day())

    macro_provider = MacroDataProvider(config.cache_db_path)
    macro_panel = macro_provider.fetch_macro_panel(force_refresh=args.refresh)
    macro_snap = evaluate_macro_regime(macro_panel, as_of_date=as_of_date)

    gamma_map: dict[str, Any] = {}
    intraday_map: dict[str, Any] = {}
    active_syms = list(symbol_dfs.keys())
    if not args.no_options and active_syms:
        gamma_analyzer = OptionsGammaAnalyzer(config.cache_db_path)
        if args.refresh:
            for sym in active_syms:
                gamma_map[sym] = gamma_analyzer.fetch_gamma_profile(
                    sym, spot_hint=spot_map.get(sym), force_refresh=True
                )
        else:
            gamma_map = gamma_analyzer.fetch_batch_gamma(
                active_syms, spot_map=spot_map, max_workers=3
            )
        for sym in active_syms:
            intraday_map[sym] = gamma_analyzer.fetch_intraday_5m(sym)

    snapshots: dict[str, Any] = {}
    for sym in active_syms:
        snap = build_quant_microstructure_snapshot(
            sym,
            symbol_dfs[sym],
            intraday_5m_df=intraday_map.get(sym),
            gamma_profile=gamma_map.get(sym),
        )
        snapshots[sym] = snap

    radar_order = sorted(
        snapshots.keys(),
        key=lambda s: (snapshots[s].combined_score, snapshots[s].structure.risk_reward_ratio),
        reverse=True,
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    intel_payload = {
        "generated_at": generated_at,
        "macro": _to_serializable(macro_snap),
        "symbols": {sym: _to_serializable(snapshots[sym]) for sym in radar_order},
        "radar_order": radar_order,
    }

    intel_path = config.reports_dir / "quant_intel.json"
    intel_path.write_text(
        json.dumps(intel_payload, indent=2, default=str),
        encoding="utf-8",
    )

    summary_out = {
        "quant_intel_json": str(intel_path),
        "generated_at": generated_at,
        "macro": {
            "date": macro_snap.date,
            "regime": macro_snap.regime,
            "vix": round(macro_snap.vix, 2),
            "vix_term_ratio": round(macro_snap.vix_term_ratio, 3),
            "yield_curve_10y_3m": round(macro_snap.yield_curve_10y_3m, 2),
            "tnx_change_63d_bps": round(macro_snap.tnx_change_63d_bps, 1),
            "dxy": round(macro_snap.dxy, 2),
            "copper_gold_trend_126d": round(macro_snap.copper_gold_trend_126d, 4),
            "wti_oil": round(macro_snap.wti_oil, 2),
            "risk_budget_mult": round(macro_snap.risk_budget_mult, 2),
            "macro_score": round(macro_snap.macro_score, 3),
            "summary_es": macro_snap.summary_es,
        },
        "radar_order": radar_order,
        "symbols": {
            sym: {
                "spot": round(snapshots[sym].spot, 2),
                "combined_signal": snapshots[sym].combined_signal,
                "combined_score": round(snapshots[sym].combined_score, 3),
                "gamma": {
                    "source": snapshots[sym].gamma.source,
                    "net_gex_usd": round(snapshots[sym].gamma.net_gex_usd, 2),
                    "gamma_regime": snapshots[sym].gamma.gamma_regime,
                    "call_wall": snapshots[sym].gamma.call_wall,
                    "put_wall": snapshots[sym].gamma.put_wall,
                    "gamma_flip": snapshots[sym].gamma.gamma_flip,
                    "call_put_oi_ratio": round(snapshots[sym].gamma.call_put_oi_ratio, 3),
                },
                "orderflow": {
                    "ofi_20": round(snapshots[sym].orderflow.ofi_20, 4),
                    "ofi_63": round(snapshots[sym].orderflow.ofi_63, 4),
                    "vpin_20": round(snapshots[sym].orderflow.vpin_20, 4),
                    "rvol_5_60": round(snapshots[sym].orderflow.rvol_5_60, 3),
                    "absorption_detected": snapshots[sym].orderflow.absorption_detected,
                    "vwap_5d": snapshots[sym].orderflow.vwap_5d,
                    "dist_to_vwap_pct": snapshots[sym].orderflow.dist_to_vwap_pct,
                    "intraday_cvd_ratio": snapshots[sym].orderflow.intraday_cvd_ratio,
                    "label": snapshots[sym].orderflow.orderflow_label,
                },
                "structure": {
                    "pivot_pp": round(snapshots[sym].structure.pivot_pp, 2),
                    "r1": round(snapshots[sym].structure.r1, 2),
                    "r2": round(snapshots[sym].structure.r2, 2),
                    "s1": round(snapshots[sym].structure.s1, 2),
                    "s2": round(snapshots[sym].structure.s2, 2),
                    "cam_h3": round(snapshots[sym].structure.cam_h3, 2),
                    "cam_l3": round(snapshots[sym].structure.cam_l3, 2),
                    "vpoc": round(snapshots[sym].structure.vpoc, 2),
                    "vah": round(snapshots[sym].structure.vah, 2),
                    "val": round(snapshots[sym].structure.val, 2),
                    "nearest_support": round(snapshots[sym].structure.nearest_support, 2),
                    "nearest_resistance": round(snapshots[sym].structure.nearest_resistance, 2),
                    "risk_reward_ratio": round(snapshots[sym].structure.risk_reward_ratio, 2),
                    "structure_signal": snapshots[sym].structure.structure_signal,
                },
            }
            for sym in radar_order
        },
    }
    print(json.dumps(summary_out, indent=2, ensure_ascii=False, default=str))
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

    p_abt = sub.add_parser("arena-backtest", parents=[common], help="Run 5-strategy arena backtest and regenerate HTML report")
    p_abt.add_argument("--refresh", action="store_true", help="Refresh cached market data")

    p_aro = sub.add_parser("arena-run", parents=[common], help="Execute one live paper-trading cycle across arena strategies")
    p_aro.add_argument("--force-rebalance", action="store_true", help="Force immediate rebalance across arena strategies")
    p_aro.add_argument("--include-ew-controls", action="store_true", help="Opt-in Controls A (EW unscaled) and B (EW macro-scaled)")
    p_aro.add_argument("--run-id", type=str, default=None, help="Explicit run identifier isolating pilot/formal audit snapshots")
    p_aro.add_argument("--run-mode", choices=("pilot", "formal"), default="pilot", help="Snapshot mode label: pilot or formal")
    p_aro.add_argument(
        "--macro-missing-policy",
        choices=("neutral_fallback", "skip_rebalance"),
        default="neutral_fallback",
        help="Explicit policy when all macro series are missing",
    )

    p_adm = sub.add_parser("arena-daemon", parents=[common], help="Run 24/7 autonomous arena paper-trading daemon")
    p_adm.add_argument("--poll-seconds", type=int, default=300, help="Polling interval while market open")
    p_adm.add_argument("--cycles", type=int, default=None, help="Optional maximum number of cycles")
    p_adm.add_argument("--include-ew-controls", action="store_true", help="Opt-in Controls A (EW unscaled) and B (EW macro-scaled)")
    p_adm.add_argument("--run-id", type=str, default=None, help="Explicit run identifier isolating pilot/formal audit snapshots")
    p_adm.add_argument("--run-mode", choices=("pilot", "formal"), default="pilot", help="Snapshot mode label: pilot or formal")
    p_adm.add_argument(
        "--macro-missing-policy",
        choices=("neutral_fallback", "skip_rebalance"),
        default="neutral_fallback",
        help="Explicit policy when all macro series are missing",
    )

    p_ast = sub.add_parser("arena-status", parents=[common], help="Show live paper-trading status for arena strategies")
    p_ast.add_argument("--include-ew-controls", action="store_true", help="Include Controls A and B")
    p_ast.add_argument("--snapshots", action="store_true", help="Include daily_audit_snapshots records per portfolio")
    p_ast.add_argument("--run-id", type=str, default=None, help="Filter snapshots by run_id")
    p_ast.add_argument("--run-mode", choices=("pilot", "formal"), default="pilot", help="Accepted for symmetry with arena-run/arena-daemon")
    p_ast.add_argument(
        "--macro-missing-policy",
        choices=("neutral_fallback", "skip_rebalance"),
        default="neutral_fallback",
        help="Accepted for symmetry with arena-run/arena-daemon",
    )

    p_qi = sub.add_parser(
        "quant-intel",
        parents=[common],
        help="Compute macro regime, BSM options gamma (GEX), orderflow, and structural levels",
    )
    p_qi.add_argument("--symbols", nargs="+", default=None, help="Equity tickers to inspect (default: top 10 active/held)")
    p_qi.add_argument("--no-options", action="store_true", help="Skip live options chain and intraday 5m API requests")
    p_qi.add_argument("--refresh", action="store_true", help="Refresh cached market, macro, and options data")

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
        "arena-backtest": _cmd_arena_backtest,
        "arena-run": _cmd_arena_run,
        "arena-daemon": _cmd_arena_daemon,
        "arena-status": _cmd_arena_status,
        "quant-intel": _cmd_quant_intel,
    }
    return handlers[args.command](args, config)
