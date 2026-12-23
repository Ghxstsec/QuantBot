"""Read-only LAN HTTP web panel for monitoring QuantBot paper trading, backtests, and telemetry."""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import platform
import signal
import socket
import sqlite3
import subprocess
import threading
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from quantbot.broker import get_process_ram_mb
from quantbot.calendar_us import is_market_open, ny_now
from quantbot.calls_engine import build_plain_calls_payload, render_calls_html
from quantbot.config import TARGET_HURDLE_CAGR, UNIVERSE_STOCKS, StrategyConfig
from quantbot.learn_catalog import build_learn_payload, render_learn_html

logger = logging.getLogger("quantbot.web_panel")

DEFAULT_CPU_MODEL = platform.processor() or platform.machine() or "Generic CPU"
MAX_CURVE_POINTS = 200


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    _, _, value = line.partition(":")
                    cleaned = value.strip()
                    if cleaned:
                        return cleaned
    except OSError:
        pass
    return DEFAULT_CPU_MODEL


def _read_meminfo_mb() -> dict[str, float]:
    values_kb: dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.strip().split()
                if parts:
                    try:
                        values_kb[key] = float(parts[0])
                    except ValueError:
                        continue
    except OSError:
        pass

    ram_total = values_kb.get("MemTotal", 0.0) / 1024.0
    ram_avail = values_kb.get("MemAvailable", values_kb.get("MemFree", 0.0)) / 1024.0
    ram_used = max(0.0, ram_total - ram_avail)
    swap_total = values_kb.get("SwapTotal", 0.0) / 1024.0
    swap_free = values_kb.get("SwapFree", 0.0) / 1024.0
    swap_used = max(0.0, swap_total - swap_free)
    return {
        "ram_total_mb": round(ram_total, 1),
        "ram_available_mb": round(ram_avail, 1),
        "ram_used_mb": round(ram_used, 1),
        "swap_total_mb": round(swap_total, 1),
        "swap_used_mb": round(swap_used, 1),
    }


def _read_temperatures_c() -> tuple[list[float], float | None, float | None]:
    temps: list[float] = []
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.exists():
        for temp_file in sorted(thermal_root.glob("thermal_zone*/temp")):
            try:
                raw = temp_file.read_text(encoding="utf-8").strip()
                val = float(raw)
                temp_c = val / 1000.0 if val > 1000.0 else val
                if -40.0 <= temp_c <= 150.0:
                    temps.append(round(temp_c, 1))
            except (OSError, ValueError):
                continue
    if not temps:
        return [], None, None
    return temps, min(temps), max(temps)


def _read_host_ips() -> list[str]:
    """Collect active non-loopback IPv4 addresses via `ip` with socket fallback."""
    prioritized: list[tuple[int, str]] = []
    seen: set[str] = set()
    try:
        proc = subprocess.run(
            ["ip", "-4", "-brief", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                iface, state = parts[0], parts[1].upper()
                if iface == "lo" or state == "DOWN":
                    continue
                for token in parts[2:]:
                    ip_only = token.split("/", 1)[0].strip()
                    if not ip_only or ip_only.startswith("127."):
                        continue
                    if ip_only in seen:
                        continue
                    seen.add(ip_only)
                    if state == "UP":
                        prio = 0
                    elif iface.startswith("tailscale"):
                        prio = 1
                    else:
                        prio = 2
                    prioritized.append((prio, ip_only))
    except (OSError, subprocess.SubprocessError):
        pass

    if prioritized:
        prioritized.sort(key=lambda item: item[0])
        return [ip for _, ip in prioritized]

    # Socket fallback when `ip` command is unavailable
    fallback_ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("1.1.1.1", 80))
            local_ip = sock.getsockname()[0]
            if local_ip and not local_ip.startswith("127."):
                fallback_ips.append(local_ip)
    except OSError:
        pass

    if not fallback_ips:
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                addr = str(info[4][0])
                if addr and not addr.startswith("127.") and addr not in fallback_ips:
                    fallback_ips.append(addr)
        except OSError:
            pass
    return fallback_ips


def collect_system_telemetry() -> dict[str, Any]:
    """Collect read-only Linux host CPU, memory, thermal, IP, and process telemetry."""
    try:
        load_1m, load_5m, load_15m = os.getloadavg()
    except (OSError, AttributeError):
        load_1m, load_5m, load_15m = 0.0, 0.0, 0.0

    mem = _read_meminfo_mb()
    temps, temp_min, temp_max = _read_temperatures_c()

    return {
        "cpu_model": _read_cpu_model(),
        "load_1m": round(load_1m, 2),
        "load_5m": round(load_5m, 2),
        "load_15m": round(load_15m, 2),
        **mem,
        "temp_min_c": temp_min,
        "temp_max_c": temp_max,
        "temperatures_c": temps,
        "host_ips": _read_host_ips(),
        "process_ram_mb": round(get_process_ram_mb(), 2),
    }


def _downsample_curve(curve: dict[str, Any], max_points: int = MAX_CURVE_POINTS) -> dict[str, Any]:
    dates = list(curve.get("dates") or [])
    equity = list(curve.get("equity") or [])
    drawdown = list(curve.get("drawdown") or [])
    n = len(dates)
    if n <= max_points or n == 0:
        return {
            "dates": dates,
            "equity": equity[:n],
            "drawdown": drawdown[:n],
        }

    step = (n - 1) / float(max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)})
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    return {
        "dates": [dates[i] for i in idxs],
        "equity": [equity[i] for i in idxs if i < len(equity)],
        "drawdown": [drawdown[i] for i in idxs if i < len(drawdown)],
    }


def _read_backtest_metrics(reports_dir: Path) -> tuple[bool, dict[str, Any]]:
    metrics_path = reports_dir / "backtest_metrics.json"
    empty_payload: dict[str, Any] = {
        "exists": False,
        "schema_version": None,
        "run_id": None,
        "generated_at": None,
        "git_commit": None,
        "date_range": {},
        "effective_config": {},
        "data_sources": {},
        "coverage_status": {},
        "formulas": {},
        "metrics": {},
        "curves": {},
        "learning_summary": {},
    }
    if not metrics_path.is_file():
        return False, empty_payload

    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, empty_payload

    if not isinstance(raw, dict):
        return False, empty_payload

    raw_curves = raw.get("curves", {}) if isinstance(raw.get("curves"), dict) else {}
    downsampled_curves = {
        str(k): _downsample_curve(v)
        for k, v in raw_curves.items()
        if isinstance(v, dict)
    }
    raw_learning = raw.get("learning_summary", {})
    return True, {
        "exists": True,
        "schema_version": raw.get("schema_version") or "1.0-legacy",
        "run_id": raw.get("run_id"),
        "generated_at": raw.get("generated_at"),
        "git_commit": raw.get("git_commit"),
        "date_range": raw.get("date_range") if isinstance(raw.get("date_range"), dict) else {},
        "effective_config": raw.get("effective_config") if isinstance(raw.get("effective_config"), dict) else {},
        "data_sources": raw.get("data_sources") if isinstance(raw.get("data_sources"), dict) else {},
        "coverage_status": raw.get("coverage_status") if isinstance(raw.get("coverage_status"), dict) else {},
        "formulas": raw.get("formulas") if isinstance(raw.get("formulas"), dict) else {},
        "metrics": raw.get("metrics", {}),
        "curves": downsampled_curves,
        "learning_summary": raw_learning if isinstance(raw_learning, dict) else {},
    }


def _read_paper_db(db_path: Path, config: StrategyConfig) -> dict[str, Any]:
    initial_capital = float(config.initial_capital)
    default_account = {
        "cash": initial_capital,
        "peak_equity": initial_capital,
        "equity": initial_capital,
        "positions_value": 0.0,
        "paper_return_pct": 0.0,
        "gross_exposure": 0.0,
        "drawdown_pct": 0.0,
        "positions_count": 0,
        "initial_capital": initial_capital,
        "last_rebalance_date": None,
        "updated_at": None,
    }
    empty_state = {
        "paper_db_exists": False,
        "account": default_account,
        "positions": [],
        "fills": [],
        "news_alerts": [],
        "heartbeats": [],
        "equity_history": [],
        "learner_state": None,
        "postmortems": [],
        "learning_events": [],
    }

    if not db_path.is_file():
        return empty_state

    uri = f"file:{db_path.resolve()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row

        def _query(sql: str) -> list[sqlite3.Row]:
            try:
                return conn.execute(sql).fetchall()
            except sqlite3.OperationalError:
                return []

        acct_rows = _query(
            "SELECT cash, peak_equity, last_rebalance_date, updated_at FROM account_state WHERE id = 1"
        )
        if acct_rows:
            acct = acct_rows[0]
            cash = _safe_float(acct["cash"], initial_capital)
            db_peak = _safe_float(acct["peak_equity"], initial_capital)
            last_reb = acct["last_rebalance_date"]
            updated_at = acct["updated_at"]
        else:
            cash = initial_capital
            db_peak = initial_capital
            last_reb = None
            updated_at = None

        learner_rows = _query(
            "SELECT state_json, updated_at FROM learner_state WHERE id = 1"
        )
        learner_state_dict: dict[str, Any] | None = None
        if learner_rows:
            try:
                parsed_ls = json.loads(str(learner_rows[0]["state_json"]))
                if isinstance(parsed_ls, dict):
                    learner_state_dict = parsed_ls
                    learner_state_dict.setdefault("updated_at", learner_rows[0]["updated_at"])
            except (TypeError, json.JSONDecodeError):
                learner_state_dict = None

        eff_stop_pct = (
            _safe_float(learner_state_dict.get("dynamic_stop_pct"), float(config.stop_loss_min_pct))
            if learner_state_dict is not None
            else float(config.stop_loss_min_pct)
        )

        pos_rows = _query(
            """
            SELECT symbol, sector, quantity, avg_cost, peak_price, last_price, entry_date
            FROM positions
            WHERE quantity > 0
            ORDER BY symbol ASC
            """
        )
        positions: list[dict[str, Any]] = []
        positions_value = 0.0
        for row in pos_rows:
            qty = _safe_float(row["quantity"])
            avg_cost = _safe_float(row["avg_cost"])
            peak_price = _safe_float(row["peak_price"])
            last_price = _safe_float(row["last_price"])
            market_value = qty * last_price
            positions_value += market_value
            unrealized_pnl = (last_price - avg_cost) * qty
            unrealized_pnl_pct = (last_price / avg_cost - 1.0) if avg_cost > 0.0 else 0.0
            stop_floor_est = peak_price * (1.0 - eff_stop_pct)
            dist_to_stop_pct = (
                (last_price - stop_floor_est) / last_price if last_price > 0.0 else 0.0
            )
            positions.append(
                {
                    "symbol": str(row["symbol"]),
                    "sector": str(row["sector"]),
                    "quantity": round(qty, 6),
                    "avg_cost": round(avg_cost, 4),
                    "peak_price": round(peak_price, 4),
                    "last_price": round(last_price, 4),
                    "entry_date": str(row["entry_date"]),
                    "market_value": round(market_value, 2),
                    "weight_pct": 0.0,
                    "unrealized_pnl": round(unrealized_pnl, 2),
                    "unrealized_pnl_pct": round(unrealized_pnl_pct, 6),
                    "stop_floor_est": round(stop_floor_est, 4),
                    "dist_to_stop_pct": round(dist_to_stop_pct, 6),
                }
            )

        equity = cash + positions_value
        peak_equity = max(db_peak, equity)
        paper_return_pct = (equity / initial_capital - 1.0) if initial_capital > 0.0 else 0.0
        gross_exposure = (positions_value / equity) if equity > 0.0 else 0.0
        drawdown_pct = (equity / peak_equity - 1.0) if peak_equity > 0.0 else 0.0

        for pos in positions:
            pos["weight_pct"] = round((pos["market_value"] / equity) if equity > 0.0 else 0.0, 6)
        positions.sort(key=lambda item: item["market_value"], reverse=True)

        fills = [
            {
                "id": int(r["id"]),
                "client_order_id": str(r["client_order_id"]),
                "symbol": str(r["symbol"]),
                "side": str(r["side"]),
                "quantity": round(_safe_float(r["quantity"]), 6),
                "fill_price": round(_safe_float(r["fill_price"]), 4),
                "slippage_bps": round(_safe_float(r["slippage_bps"]), 2),
                "fee": round(_safe_float(r["fee"]), 4),
                "filled_at": str(r["filled_at"]),
            }
            for r in _query(
                """
                SELECT id, client_order_id, symbol, side, quantity, fill_price, slippage_bps, fee, filled_at
                FROM fills
                ORDER BY id DESC
                LIMIT 30
                """
            )
        ]

        news_alerts = [
            {
                "id": int(r["id"]),
                "timestamp": str(r["timestamp"]),
                "symbol": str(r["symbol"]),
                "score": round(_safe_float(r["score"]), 3),
                "red_flag": bool(r["red_flag"]),
                "headline": str(r["headline"]),
            }
            for r in _query(
                """
                SELECT id, timestamp, symbol, score, red_flag, headline
                FROM news_alerts
                ORDER BY id DESC
                LIMIT 20
                """
            )
        ]

        heartbeats = [
            {
                "timestamp": str(r["timestamp"]),
                "market_open": bool(r["market_open"]),
                "ram_mb": round(_safe_float(r["ram_mb"]), 2),
                "status": str(r["status"]),
                "note": str(r["note"]),
            }
            for r in _query(
                """
                SELECT timestamp, market_open, ram_mb, status, note
                FROM heartbeats
                ORDER BY timestamp DESC
                LIMIT 10
                """
            )
        ]

        equity_history = [
            {
                "timestamp": str(r["timestamp"]),
                "cash": round(_safe_float(r["cash"]), 2),
                "equity": round(_safe_float(r["equity"]), 2),
                "gross_exposure": round(_safe_float(r["gross_exposure"]), 6),
                "positions_count": int(r["positions_count"]),
                "drawdown_pct": round(_safe_float(r["drawdown_pct"]), 6),
                "ram_mb": round(_safe_float(r["ram_mb"]), 2),
            }
            for r in _query(
                """
                SELECT timestamp, cash, equity, gross_exposure, positions_count, drawdown_pct, ram_mb
                FROM equity_history
                ORDER BY timestamp ASC
                """
            )
        ]

        postmortems = [
            {
                "id": int(r["id"]),
                "trade_id": str(r["trade_id"]),
                "symbol": str(r["symbol"]),
                "exit_date": str(r["exit_date"]),
                "exit_reason": str(r["exit_reason"]),
                "pnl": round(_safe_float(r["pnl"]), 2),
                "return_pct": round(_safe_float(r["return_pct"]), 6),
                "post_21d_return": (
                    round(_safe_float(r["post_21d_return"]), 6)
                    if r["post_21d_return"] is not None
                    else None
                ),
                "category": str(r["category"]),
                "lesson": str(r["lesson"]),
                "evaluated_at": str(r["evaluated_at"]),
            }
            for r in _query(
                """
                SELECT id, trade_id, symbol, exit_date, exit_reason, pnl, return_pct,
                       post_21d_return, category, lesson, evaluated_at
                FROM trade_postmortems
                ORDER BY evaluated_at DESC, id DESC
                LIMIT 20
                """
            )
        ]

        learning_events = [
            {
                "id": int(r["id"]),
                "timestamp": str(r["timestamp"]),
                "event_type": str(r["event_type"]),
                "summary": str(r["summary"]),
                "details_json": str(r["details_json"]),
            }
            for r in _query(
                """
                SELECT id, timestamp, event_type, summary, details_json
                FROM learning_events
                ORDER BY id DESC
                LIMIT 20
                """
            )
        ]

        return {
            "paper_db_exists": True,
            "account": {
                "cash": round(cash, 2),
                "peak_equity": round(peak_equity, 2),
                "equity": round(equity, 2),
                "positions_value": round(positions_value, 2),
                "paper_return_pct": round(paper_return_pct, 6),
                "gross_exposure": round(gross_exposure, 6),
                "drawdown_pct": round(drawdown_pct, 6),
                "positions_count": len(positions),
                "initial_capital": round(initial_capital, 2),
                "last_rebalance_date": last_reb,
                "updated_at": updated_at,
            },
            "positions": positions,
            "fills": fills,
            "news_alerts": news_alerts,
            "heartbeats": heartbeats,
            "equity_history": equity_history,
            "learner_state": learner_state_dict,
            "postmortems": postmortems,
            "learning_events": learning_events,
        }
    except sqlite3.Error:
        return empty_state
    finally:
        if conn is not None:
            conn.close()


def _serialize_strategy_profile(sid: str, profile: Any) -> dict[str, Any]:
    if is_dataclass(profile):
        data = asdict(profile)
    elif isinstance(profile, dict):
        data = dict(profile)
    else:
        data = {
            "strategy_id": getattr(profile, "strategy_id", sid),
            "name": getattr(profile, "name", sid),
            "short_name": getattr(profile, "short_name", sid),
            "badge": getattr(profile, "badge", ""),
            "description": getattr(profile, "description", ""),
            "top_k": getattr(profile, "top_k", 8),
            "rebalance_days": getattr(profile, "rebalance_days", 21),
            "stop_loss_pct": getattr(profile, "stop_loss_pct", 0.25),
            "use_stop_loss": getattr(profile, "use_stop_loss", True),
            "use_learner": getattr(profile, "use_learner", False),
            "color": getattr(profile, "color", "#38bdf8"),
        }
    data.setdefault("strategy_id", sid)
    return data


def _read_arena_data(config: StrategyConfig) -> dict[str, Any]:
    """Read-only aggregator for multi-strategy Quant Arena backtest JSON and SQLite DBs."""
    try:
        from quantbot.strategies import STRATEGY_PROFILES, strategy_db_path
    except ImportError:
        STRATEGY_PROFILES = {}
        strategy_db_path = None

    arena_path = config.reports_dir / "arena_metrics.json"
    raw: dict[str, Any] = {}
    metrics_loaded = False
    if arena_path.is_file():
        try:
            parsed = json.loads(arena_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw = parsed
                metrics_loaded = True
        except (OSError, json.JSONDecodeError):
            raw = {}

    raw_curves = raw.get("curves", {}) if isinstance(raw.get("curves"), dict) else {}
    downsampled_curves: dict[str, Any] = {}
    shared_dates = raw_curves.get("dates") if isinstance(raw_curves.get("dates"), list) else None
    for k, v in raw_curves.items():
        if k == "dates":
            continue
        if isinstance(v, dict):
            downsampled_curves[str(k)] = _downsample_curve(v, max_points=MAX_CURVE_POINTS)
        elif isinstance(v, list) and shared_dates:
            downsampled_curves[str(k)] = _downsample_curve(
                {"dates": shared_dates, "equity": v, "drawdown": []},
                max_points=MAX_CURVE_POINTS,
            )

    raw_metrics = raw.get("metrics") or raw.get("strategies") or {}
    if not isinstance(raw_metrics, dict):
        raw_metrics = {}

    raw_profiles = raw.get("profiles") if isinstance(raw.get("profiles"), dict) else {}
    profiles_source: dict[str, Any] = dict(STRATEGY_PROFILES) if STRATEGY_PROFILES else {}
    for sid, prof in raw_profiles.items():
        if str(sid) not in profiles_source:
            profiles_source[str(sid)] = prof
    for sid in raw_metrics:
        sid_str = str(sid)
        if sid_str not in profiles_source and sid_str not in (
            "benchmark_sp500",
            "sp500",
            "benchmark",
            "hurdle_10pct",
            "hurdle",
        ):
            profiles_source[sid_str] = {"strategy_id": sid_str, "name": raw_metrics[sid].get("name", sid_str)}
    serialized_profiles: dict[str, dict[str, Any]] = {
        str(sid): _serialize_strategy_profile(str(sid), prof)
        for sid, prof in profiles_source.items()
    }

    initial_capital = _safe_float(raw.get("initial_capital"), float(config.initial_capital))
    leaderboard: list[dict[str, Any]] = []
    any_db_exists = False

    for sid, prof_dict in serialized_profiles.items():
        if strategy_db_path is not None and sid in STRATEGY_PROFILES:
            db_path = strategy_db_path(config, sid)
            paper = _read_paper_db(db_path, config)
        else:
            paper = _read_paper_db(config.data_dir / "__unregistered_strategy__.db", config)
        if paper["paper_db_exists"]:
            any_db_exists = True
        acct = paper["account"]
        bt = raw_metrics.get(sid) if isinstance(raw_metrics.get(sid), dict) else {}
        ann_raw = bt.get("annual_returns") if isinstance(bt.get("annual_returns"), dict) else {}
        ann = {str(yr): round(_safe_float(val), 6) for yr, val in ann_raw.items()}

        leaderboard.append(
            {
                **prof_dict,
                "paper_db_exists": bool(paper["paper_db_exists"]),
                "account": acct,
                "equity": acct["equity"],
                "cash": acct["cash"],
                "paper_return_pct": acct["paper_return_pct"],
                "gross_exposure": acct["gross_exposure"],
                "drawdown_pct": acct["drawdown_pct"],
                "positions_count": acct["positions_count"],
                "last_rebalance_date": acct["last_rebalance_date"],
                "updated_at": acct["updated_at"],
                "cagr": bt.get("cagr"),
                "total_return": bt.get("total_return"),
                "ann_vol": bt.get("ann_vol"),
                "sharpe": bt.get("sharpe"),
                "sortino": bt.get("sortino"),
                "max_drawdown": bt.get("max_drawdown"),
                "calmar": bt.get("calmar"),
                "win_rate": bt.get("win_rate"),
                "profit_factor": bt.get("profit_factor"),
                "total_trades": bt.get("total_trades"),
                "total_orders": bt.get("total_orders"),
                "total_fills": bt.get("total_fills"),
                "closed_trades": bt.get("closed_trades"),
                "metric_status": bt.get("metric_status"),
                "null_reasons": bt.get("null_reasons") if isinstance(bt.get("null_reasons"), dict) else {},
                "ret_2022": ann.get("2022"),
                "ret_2024": ann.get("2024"),
                "annual_returns": ann,
                "positions": paper["positions"],
                "recent_fills": paper["fills"],
            }
        )

    return {
        "arena_exists": bool(metrics_loaded or any_db_exists),
        "schema_version": (raw.get("schema_version") or "1.0-legacy") if metrics_loaded else None,
        "run_id": raw.get("run_id"),
        "generated_at": raw.get("generated_at"),
        "git_commit": raw.get("git_commit"),
        "date_range": raw.get("date_range") if isinstance(raw.get("date_range"), dict) else {},
        "effective_config": raw.get("effective_config") if isinstance(raw.get("effective_config"), dict) else {},
        "data_sources": raw.get("data_sources") if isinstance(raw.get("data_sources"), dict) else {},
        "coverage_status": raw.get("coverage_status") if isinstance(raw.get("coverage_status"), dict) else {},
        "formulas": raw.get("formulas") if isinstance(raw.get("formulas"), dict) else {},
        "initial_capital": round(initial_capital, 2),
        "profiles": serialized_profiles,
        "leaderboard": leaderboard,
        "metrics": raw_metrics,
        "walk_forward": raw.get("walk_forward", {}) if isinstance(raw.get("walk_forward"), dict) else {},
        "stress_20bps": raw.get("stress_20bps", {}) if isinstance(raw.get("stress_20bps"), dict) else {},
        "curves": downsampled_curves,
    }


def _read_quant_intel(config: StrategyConfig) -> dict[str, Any]:
    """Read-only loader for reports/quant_intel.json with safe fallback."""
    empty_intel: dict[str, Any] = {
        "exists": False,
        "macro": None,
        "symbols": {},
        "radar_order": [],
    }
    intel_path = config.reports_dir / "quant_intel.json"
    if not intel_path.is_file():
        return empty_intel
    try:
        raw = json.loads(intel_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_intel
    if not isinstance(raw, dict):
        return empty_intel

    symbols = raw.get("symbols")
    if not isinstance(symbols, dict):
        symbols = {}
    raw_order = raw.get("radar_order")
    if isinstance(raw_order, list):
        radar_order = [str(s) for s in raw_order if str(s) in symbols]
        for sym in symbols:
            if sym not in radar_order:
                radar_order.append(sym)
    else:
        radar_order = list(symbols.keys())

    return {
        "exists": True,
        "generated_at": raw.get("generated_at"),
        "macro": raw.get("macro") if isinstance(raw.get("macro"), dict) else None,
        "symbols": symbols,
        "radar_order": radar_order,
    }


def build_overview_payload(config: StrategyConfig, start_monotonic: float) -> dict[str, Any]:
    """Assemble full read-only dashboard JSON payload from SQLite, backtest JSON, and host telemetry."""
    paper = _read_paper_db(config.paper_db_path, config)
    backtest_exists, backtest = _read_backtest_metrics(config.reports_dir)
    telemetry = collect_system_telemetry()
    telemetry["uptime_seconds"] = round(max(0.0, time.monotonic() - start_monotonic), 1)

    prior_weights = [float(w) for w in config.prior_factor_weights]
    live_ls = paper.get("learner_state")
    bt_ls = backtest.get("learning_summary") if isinstance(backtest.get("learning_summary"), dict) else {}

    if isinstance(live_ls, dict) and live_ls:
        raw_fw = live_ls.get("factor_weights", prior_weights)
        factor_weights = [round(_safe_float(x), 4) for x in raw_fw] if len(raw_fw) == 4 else list(prior_weights)
        dynamic_stop_pct = round(
            _safe_float(live_ls.get("dynamic_stop_pct"), float(config.stop_loss_min_pct)),
            4,
        )
        whipsaw_count = int(live_ls.get("whipsaw_count", 0) or 0)
        true_save_count = int(live_ls.get("true_save_count", 0) or 0)
        total_postmortems = int(live_ls.get("total_postmortems", 0) or 0)
        symbol_loss_streaks = live_ls.get("symbol_loss_streaks") or {}
        learning_source = "live_db"
        last_learn_date = live_ls.get("last_learn_date")
        learning_updated_at = live_ls.get("updated_at")
    elif bt_ls:
        raw_fw = bt_ls.get("factor_weights") or bt_ls.get("final_factor_weights") or prior_weights
        factor_weights = [round(_safe_float(x), 4) for x in raw_fw] if len(raw_fw) == 4 else list(prior_weights)
        dynamic_stop_pct = round(
            _safe_float(
                bt_ls.get("dynamic_stop_pct") or bt_ls.get("final_dynamic_stop_pct"),
                float(config.stop_loss_min_pct),
            ),
            4,
        )
        whipsaw_count = int(bt_ls.get("whipsaw_count", 0) or 0)
        true_save_count = int(bt_ls.get("true_save_count", 0) or 0)
        total_postmortems = int(bt_ls.get("total_postmortems", 0) or 0)
        symbol_loss_streaks = bt_ls.get("symbol_loss_streaks") or {}
        learning_source = "backtest"
        last_learn_date = bt_ls.get("last_learn_date")
        learning_updated_at = backtest.get("generated_at")
    else:
        factor_weights = list(prior_weights)
        dynamic_stop_pct = float(config.stop_loss_min_pct)
        whipsaw_count = 0
        true_save_count = 0
        total_postmortems = 0
        symbol_loss_streaks = {}
        learning_source = "prior"
        last_learn_date = None
        learning_updated_at = None

    postmortems = paper.get("postmortems") or bt_ls.get("recent_postmortems") or bt_ls.get("postmortems") or []
    events = paper.get("learning_events") or bt_ls.get("recent_events") or bt_ls.get("events") or []

    learning_payload = {
        "source": learning_source,
        "factor_weights": factor_weights,
        "prior_weights": prior_weights,
        "dynamic_stop_pct": dynamic_stop_pct,
        "whipsaw_count": whipsaw_count,
        "true_save_count": true_save_count,
        "total_postmortems": total_postmortems,
        "symbol_loss_streaks": symbol_loss_streaks,
        "postmortems": postmortems,
        "events": events,
        "last_learn_date": last_learn_date,
        "updated_at": learning_updated_at,
    }

    return {
        "generated_at": _utc_now_iso(),
        "paper_db_exists": paper["paper_db_exists"],
        "backtest_exists": backtest_exists,
        "account": paper["account"],
        "positions": paper["positions"],
        "fills": paper["fills"],
        "news_alerts": paper["news_alerts"],
        "heartbeats": paper["heartbeats"],
        "equity_history": paper["equity_history"],
        "backtest": backtest,
        "arena": _read_arena_data(config),
        "intel": _read_quant_intel(config),
        "learning": learning_payload,
        "market": {
            "nyse_open": is_market_open(),
            "ny_time": ny_now().isoformat(),
            "zero_etf_policy": True,
            "universe_count": len(UNIVERSE_STOCKS),
            "target_hurdle_cagr": TARGET_HURDLE_CAGR,
        },
        "system": telemetry,
    }


def build_health_payload(config: StrategyConfig, start_monotonic: float) -> dict[str, Any]:
    """Build lightweight health-check payload for LAN/uptime monitoring."""
    return {
        "status": "ok",
        "uptime_seconds": round(max(0.0, time.monotonic() - start_monotonic), 1),
        "nyse_open": is_market_open(),
        "server_ram_mb": round(get_process_ram_mb(), 2),
        "host_ips": _read_host_ips(),
        "paper_db_exists": config.paper_db_path.is_file(),
        "backtest_exists": (config.reports_dir / "backtest_metrics.json").is_file(),
    }


def _build_learn_response_payload(config: StrategyConfig) -> dict[str, Any]:
    """Build read-only /api/learn payload reusing existing artifact loaders (no network or backtest)."""
    _, backtest_data = _read_backtest_metrics(config.reports_dir)
    arena_data = _read_arena_data(config)
    intel_data = _read_quant_intel(config)
    return build_learn_payload(
        config,
        backtest_data=backtest_data,
        arena_data=arena_data,
        intel_data=intel_data,
    )


def _build_calls_response_payload(config: StrategyConfig) -> dict[str, Any]:
    """Build read-only /api/calls plain-Spanish payload from local artifacts and cache."""
    intel_data = _read_quant_intel(config)
    arena_data = _read_arena_data(config)
    paper_data = _read_paper_db(config.paper_db_path, config)
    return build_plain_calls_payload(
        config,
        intel_data=intel_data,
        arena_data=arena_data,
        paper_data=paper_data,
    )


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantBot · Panel LAN en Vivo</title>
  <style>
    :root {
      --bg: #090a0c;
      --surface: #111317;
      --surface-2: #171a20;
      --surface-3: #1e222a;
      --border: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(255, 255, 255, 0.15);
      --text: #f3f4f6;
      --text-2: #c5cbd6;
      --muted: #7c8596;
      --accent: #2dd4bf;
      --accent-2: #60a5fa;
      --green: #34d399;
      --red: #f87171;
      --amber: #fbbf24;
      --radius-lg: 14px;
      --radius-md: 10px;
      --radius-sm: 7px;
      --shadow-card: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 8px 28px rgba(0, 0, 0, 0.28);
      --mono: "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", system-ui, sans-serif;
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; color-scheme: dark; }
    body {
      margin: 0;
      padding: 0 0 36px 0;
      background:
        radial-gradient(1200px 520px at 78% -8%, rgba(45, 212, 191, 0.055), transparent 62%),
        radial-gradient(900px 420px at 14% 0%, rgba(96, 165, 250, 0.04), transparent 58%),
        var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.48;
      -webkit-font-smoothing: antialiased;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      background: rgba(9, 10, 12, 0.84);
      border-bottom: 1px solid var(--border);
    }
    .topbar-inner {
      max-width: 1480px;
      margin: 0 auto;
      padding: 10px 22px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand-row { display: flex; align-items: center; gap: 11px; flex-wrap: wrap; }
    .brand-mark {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      background: linear-gradient(135deg, rgba(45, 212, 191, 0.18), rgba(96, 165, 250, 0.1));
      border: 1px solid rgba(45, 212, 191, 0.35);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      color: var(--accent);
      flex-shrink: 0;
    }
    .brand-title {
      margin: 0;
      font-size: 1.08rem;
      font-weight: 700;
      letter-spacing: -0.025em;
      color: var(--text);
    }
    .jump-nav {
      display: flex;
      align-items: center;
      gap: 2px;
      padding: 3px;
      border-radius: 9px;
      background: rgba(23, 26, 32, 0.85);
      border: 1px solid var(--border);
      overflow-x: auto;
      max-width: 100%;
    }
    .jump-nav a {
      text-decoration: none;
      color: var(--muted);
      font-size: 0.76rem;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 6px;
      white-space: nowrap;
      transition: color 0.15s ease, background 0.15s ease;
    }
    .jump-nav a:hover { color: var(--text); background: var(--surface-3); }
    .container { max-width: 1480px; margin: 0 auto; padding: 14px 22px 0 22px; }
    section[id] { scroll-margin-top: 72px; }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .subline {
      color: var(--muted);
      font-size: 0.79rem;
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
      font-variant-numeric: tabular-nums lining-nums;
    }
    .badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.01em;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text-2);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .pill.open { border-color: rgba(52, 211, 153, 0.38); color: #6ee7b7; background: rgba(52, 211, 153, 0.1); }
    .pill.closed { border-color: rgba(251, 191, 36, 0.34); color: #fcd34d; background: rgba(251, 191, 36, 0.09); }
    .pill.policy { border-color: rgba(45, 212, 191, 0.32); color: #99f6e4; background: rgba(45, 212, 191, 0.09); }
    .pill.danger { border-color: rgba(248, 113, 113, 0.42); color: #fca5a5; background: rgba(248, 113, 113, 0.12); }
    .pill.ip { font-family: var(--mono); font-size: 0.70rem; color: var(--text-2); background: var(--surface); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; flex-shrink: 0; }
    .pill.open .dot { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.65); animation: livePulse 2s infinite; }
    @keyframes livePulse {
      0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.6); }
      70% { box-shadow: 0 0 0 6px rgba(52, 211, 153, 0); }
      100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }
    .controls { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }
    button {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface-2);
      color: var(--text-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 0.78rem;
      font-weight: 600;
      font-family: var(--sans);
      cursor: pointer;
      transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
    }
    button:hover { border-color: var(--border-strong); color: var(--text); background: var(--surface-3); }
    button.active {
      background: rgba(45, 212, 191, 0.13);
      border-color: rgba(45, 212, 191, 0.45);
      color: #99f6e4;
    }
    a.nav-link {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      text-decoration: none;
      background: rgba(45, 212, 191, 0.11);
      color: #99f6e4;
      border: 1px solid rgba(45, 212, 191, 0.38);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 0.78rem;
      font-weight: 600;
      transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
    }
    a.nav-link:hover { border-color: var(--accent); background: rgba(45, 212, 191, 0.18); color: #f0fdfa; }
    .hw-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      align-items: center;
      justify-content: space-between;
      padding: 9px 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      box-shadow: var(--shadow-card);
      font-size: 0.76rem;
      color: var(--muted);
      margin-bottom: 14px;
    }
    .hw-items { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
    .hw-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
    .hw-item strong {
      color: var(--text);
      font-family: var(--mono);
      font-weight: 600;
      font-variant-numeric: tabular-nums lining-nums;
    }
    .hw-ram-wrap { display: inline-flex; align-items: center; gap: 7px; }
    .hw-ram-track {
      width: 58px;
      height: 5px;
      border-radius: 999px;
      background: var(--surface-3);
      border: 1px solid var(--border);
      overflow: hidden;
      display: inline-block;
    }
    .hw-ram-fill {
      display: block;
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 0.35s ease;
    }
    .bento-hero {
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
      margin-bottom: 16px;
    }
    @media (min-width: 1080px) {
      .bento-hero { grid-template-columns: 1.45fr 2fr; align-items: stretch; }
    }
    .hero-card {
      background:
        radial-gradient(420px 200px at 0% 0%, rgba(45, 212, 191, 0.085), transparent 68%),
        var(--surface);
      border: 1px solid var(--border);
      border-left: 2px solid rgba(45, 212, 191, 0.72);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-card);
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
    }
    .hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
    .eyebrow {
      font-size: 0.67rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.085em;
      color: var(--muted);
      display: block;
      margin-bottom: 3px;
    }
    .eyebrow.accent { color: var(--accent); }
    .hero-eq {
      font-family: var(--mono);
      font-size: 2.15rem;
      font-weight: 700;
      letter-spacing: -0.03em;
      line-height: 1.08;
      color: var(--text);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .hero-ret-pill {
      display: inline-flex;
      align-items: center;
      padding: 5px 11px;
      border-radius: 999px;
      font-family: var(--mono);
      font-size: 0.9rem;
      font-weight: 700;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text-2);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .hero-ret-pill.pos { background: rgba(52, 211, 153, 0.12); border-color: rgba(52, 211, 153, 0.38); color: #6ee7b7; }
    .hero-ret-pill.neg { background: rgba(248, 113, 113, 0.12); border-color: rgba(248, 113, 113, 0.4); color: #fca5a5; }
    .hero-meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
      font-size: 0.78rem;
      color: var(--muted);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .alloc-block { display: flex; flex-direction: column; gap: 6px; }
    .alloc-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.75rem;
      color: var(--text-2);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .alloc-track {
      height: 8px;
      border-radius: 999px;
      background: var(--surface-3);
      border: 1px solid var(--border);
      overflow: hidden;
      display: flex;
    }
    .alloc-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 0.35s ease;
    }
    .kpi-bento-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 10px;
    }
    @media (min-width: 1080px) {
      .kpi-bento-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      box-shadow: var(--shadow-card);
      padding: 13px 15px;
      transition: border-color 0.15s ease;
    }
    .kpi:hover { border-color: var(--border-strong); }
    .kpi.bt-card { background: linear-gradient(180deg, rgba(96, 165, 250, 0.04) 0%, var(--surface) 60%); }
    .kpi-label {
      font-size: 0.72rem;
      color: var(--muted);
      font-weight: 500;
      margin-top: 2px;
    }
    .kpi-val {
      font-size: 1.32rem;
      font-weight: 700;
      font-family: var(--mono);
      letter-spacing: -0.02em;
      margin-top: 4px;
      color: var(--text);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .kpi-sub {
      font-size: 0.74rem;
      color: var(--muted);
      margin-top: 4px;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .warn { color: var(--amber); }
    .charts-grid { display: grid; grid-template-columns: 1fr; gap: 14px; margin-bottom: 14px; }
    @media (min-width: 1080px) {
      .charts-two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-card);
      padding: 16px 19px;
      margin-bottom: 14px;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }
    .card-title-group { display: flex; flex-direction: column; gap: 1px; }
    .card-title {
      margin: 0;
      font-size: 1.01rem;
      font-weight: 650;
      letter-spacing: -0.015em;
      color: var(--text);
    }
    .table-wrap { overflow-x: auto; border-radius: 9px; border: 1px solid var(--border); background: rgba(9, 10, 12, 0.35); }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums lining-nums; }
    th, td {
      padding: 8px 11px;
      text-align: left;
      border-bottom: 1px solid rgba(255, 255, 255, 0.055);
      white-space: nowrap;
    }
    tbody tr:last-child td { border-bottom: none; }
    tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
    th {
      color: var(--muted);
      font-size: 0.69rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      font-weight: 600;
      background: rgba(23, 26, 32, 0.72);
    }
    td.num, th.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums lining-nums; }
    td.wrap { white-space: normal; min-width: 220px; max-width: 520px; color: var(--text-2); }
    .row-click { cursor: pointer; transition: background 0.14s ease; }
    .row-click:hover { background: rgba(45, 212, 191, 0.06) !important; }
    .row-active { background: rgba(45, 212, 191, 0.11) !important; box-shadow: inset 2px 0 0 var(--accent); }
    .rank-tag {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 24px;
      padding: 1px 6px;
      border-radius: 5px;
      font-family: var(--mono);
      font-size: 0.70rem;
      font-weight: 700;
      color: var(--text-2);
      background: var(--surface-3);
      border: 1px solid var(--border);
    }
    .rank-tag.top { color: #99f6e4; border-color: rgba(45, 212, 191, 0.42); background: rgba(45, 212, 191, 0.12); }
    .sem-badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 7px;
      border-radius: 999px;
      font-family: var(--mono);
      font-size: 0.69rem;
      font-weight: 700;
      letter-spacing: 0.02em;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text-2);
    }
    .sem-badge.buy, .sem-badge.pos, .sem-badge.ok { color: #6ee7b7; border-color: rgba(52, 211, 153, 0.36); background: rgba(52, 211, 153, 0.1); }
    .sem-badge.sell, .sem-badge.neg, .sem-badge.danger { color: #fca5a5; border-color: rgba(248, 113, 113, 0.38); background: rgba(248, 113, 113, 0.11); }
    .weight-cell { display: inline-flex; align-items: center; justify-content: flex-end; gap: 7px; }
    .mini-w-track { width: 42px; height: 5px; border-radius: 999px; background: var(--surface-3); overflow: hidden; display: inline-block; }
    .mini-w-fill { display: block; height: 100%; border-radius: 999px; background: var(--accent); }
    .two-col { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 1120px) {
      .two-col { grid-template-columns: 1fr 1fr; }
    }
    .empty { color: var(--muted); font-size: 0.84rem; padding: 16px 12px; text-align: center; }
    .err-banner {
      display: none;
      padding: 10px 14px;
      border-radius: 9px;
      background: rgba(248, 113, 113, 0.12);
      border: 1px solid rgba(248, 113, 113, 0.42);
      color: #fecaca;
      margin-bottom: 12px;
      font-size: 0.84rem;
    }
    .chart-wrap { position: relative; width: 100%; }
    .chart-hit { cursor: crosshair; }
    .chart-tip {
      position: absolute;
      pointer-events: none;
      display: none;
      z-index: 20;
      min-width: 150px;
      max-width: 260px;
      padding: 8px 10px;
      border-radius: 9px;
      background: rgba(17, 19, 23, 0.94);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      border: 1px solid var(--border-strong);
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
      font-size: 0.74rem;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums lining-nums;
      color: var(--text);
    }
    .chart-tip-date { color: var(--muted); font-size: 0.69rem; margin-bottom: 5px; border-bottom: 1px solid var(--border); padding-bottom: 3px; }
    .chart-tip-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 1.5px 0; }
    .chart-tip-lbl { display: inline-flex; align-items: center; gap: 5px; color: var(--text-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .learn-grid { display: grid; grid-template-columns: 1fr; gap: 16px; }
    @media (min-width: 1024px) {
      .learn-grid { grid-template-columns: 1fr 1.4fr; }
    }
    .weight-item { margin-bottom: 12px; }
    .weight-head { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 5px; color: var(--text-2); }
    .weight-head .vals { font-family: var(--mono); font-size: 0.80rem; color: var(--text); font-variant-numeric: tabular-nums lining-nums; }
    .bar-track {
      position: relative;
      height: 8px;
      background: var(--surface-3);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      border-radius: 999px;
    }
    .bar-prior {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--amber);
      opacity: 0.95;
    }
    .learn-kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 9px;
      margin-bottom: 12px;
    }
    .mini-kpi {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 10px 12px;
    }
    .mini-kpi .lbl { font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.055em; }
    .mini-kpi .val { font-size: 1.1rem; font-weight: 700; font-family: var(--mono); margin-top: 3px; font-variant-numeric: tabular-nums lining-nums; }
    .chips-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 10px; }
    .chip-loss {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-family: var(--mono);
      background: rgba(248, 113, 113, 0.12);
      border: 1px solid rgba(248, 113, 113, 0.4);
      color: #fca5a5;
    }
    .arena-name { display: inline-flex; align-items: center; gap: 8px; }
    .arena-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
    .arena-badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.68rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text-2);
    }
    .arena-toggles { display: flex; flex-wrap: wrap; gap: 7px; margin: 12px 0 8px 0; }
    .arena-toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text-2);
      font-size: 0.75rem;
      cursor: pointer;
      user-select: none;
      transition: border-color 0.15s ease, color 0.15s ease;
    }
    .arena-toggle:hover { border-color: var(--border-strong); color: var(--text); }
    .arena-toggle input { margin: 0; accent-color: var(--accent); cursor: pointer; }
    .arena-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
    .arena-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0 10px 0; }
    .arena-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      justify-content: space-between;
      align-items: center;
      padding: 9px 13px;
      margin-bottom: 10px;
      border-radius: var(--radius-sm);
      background: var(--surface-2);
      border: 1px solid var(--border);
      font-size: 0.79rem;
      color: var(--muted);
    }
    .intel-select {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 0.80rem;
      font-weight: 600;
      font-family: var(--mono);
      cursor: pointer;
    }
    .intel-select:hover { border-color: var(--border-strong); }
    .intel-macro-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }
    .intel-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 13px 15px;
    }
    .intel-box h3 {
      margin: 0 0 8px 0;
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.065em;
      color: var(--accent);
    }
    .intel-num-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }
    .intel-kv {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.79rem;
      padding: 4px 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.055);
      font-variant-numeric: tabular-nums lining-nums;
    }
    .intel-kv:last-child { border-bottom: none; }
    .intel-kv .k { color: var(--muted); }
    .intel-kv .v { font-family: var(--mono); font-weight: 600; text-align: right; color: var(--text); }
    .intel-summary {
      background: rgba(23, 26, 32, 0.7);
      border: 1px solid var(--border);
      border-left: 2px solid var(--accent);
      border-radius: 7px;
      padding: 9px 13px;
      font-size: 0.80rem;
      color: var(--text-2);
      margin-bottom: 12px;
    }
    .intel-row-click { cursor: pointer; }
    .intel-row-click:hover { background: rgba(45, 212, 191, 0.06) !important; }
    .intel-row-active { background: rgba(45, 212, 191, 0.11) !important; box-shadow: inset 2px 0 0 var(--accent); }
    .seg-tabs {
      display: inline-flex;
      gap: 2px;
      padding: 3px;
      border-radius: 9px;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .seg-tabs button { border: none; background: transparent; padding: 5px 10px; border-radius: 6px; font-size: 0.76rem; }
    .seg-tabs button.active { background: rgba(45, 212, 191, 0.15); color: #99f6e4; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-row">
        <span class="brand-mark" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <path d="M2 12.5L5.8 8.4L8.7 10.6L14 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            <circle cx="14" cy="4" r="1.6" fill="currentColor"/>
          </svg>
        </span>
        <h1 class="brand-title">QuantBot</h1>
        <span id="market-pill" class="pill closed"><span class="dot"></span>NYSE —</span>
        <span class="pill policy">0% ETFs · 100% Acciones US</span>
      </div>
      <nav class="jump-nav" aria-label="Secciones del panel">
        <a href="#arena-section">Arena</a>
        <a href="#intel-section">Intel</a>
        <a href="#perf-section">Curvas</a>
        <a href="#positions-section">Posiciones</a>
        <a href="#learning-section">Learner</a>
        <a href="#backtest-section">Backtest</a>
      </nav>
      <div class="controls">
        <a id="link-calls" class="nav-link" href="/calls">Calls</a>
        <a id="link-learn" class="nav-link" href="/learn">Laboratorio Quant</a>
        <button id="btn-toggle" type="button">Pausar (15s)</button>
        <button id="btn-refresh" type="button">
          <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9M13.5 2.5v3h-3" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span>Actualizar</span>
        </button>
      </div>
    </div>
  </header>

  <div class="container">
    <div id="err-banner" class="err-banner"></div>

    <div class="meta-bar">
      <div class="subline">
        <span id="ny-time">Hora NY: —</span>
        <span>·</span>
        <span id="heartbeat-info">Último heartbeat: —</span>
        <span>·</span>
        <span id="last-sync">Actualizado: —</span>
      </div>
      <div class="badges" id="ip-badges"></div>
    </div>

    <div class="hw-strip">
      <div class="hw-items">
        <span class="hw-item">CPU <strong id="hw-cpu">—</strong></span>
        <span class="hw-item">Temp <strong id="hw-temp">—</strong></span>
        <span class="hw-item hw-ram-wrap">
          <span>RAM</span>
          <span class="hw-ram-track"><span id="hw-ram-bar" class="hw-ram-fill"></span></span>
          <strong id="hw-sys-ram">—</strong>
        </span>
        <span class="hw-item">Panel <strong id="hw-proc-ram">—</strong></span>
        <span class="hw-item">Load <strong id="hw-load">—</strong></span>
        <span class="hw-item">Uptime <strong id="hw-uptime">—</strong></span>
      </div>
      <div class="hw-item">Universo <strong id="hw-universe">55 acciones</strong></div>
    </div>

    <section class="bento-hero" id="kpi-grid">
      <div class="hero-card">
        <div class="hero-top">
          <div>
            <span class="eyebrow accent">Paper Live · Cuenta Principal</span>
            <div class="hero-eq" id="kpi-equity">—</div>
          </div>
          <div class="hero-ret-pill" id="kpi-return">—</div>
        </div>
        <div class="hero-meta-row">
          <span id="kpi-init-cap">—</span>
          <span>·</span>
          <span id="kpi-pos-count">—</span>
          <span>·</span>
          <span id="kpi-last-reb">—</span>
        </div>
        <div class="alloc-block">
          <div class="alloc-labels">
            <span>Exposición <strong id="kpi-exposure">—</strong> (<span id="kpi-pos-val">—</span>)</span>
            <span>Libre <strong id="kpi-cash">—</strong></span>
          </div>
          <div class="alloc-track">
            <div id="alloc-bar-invested" class="alloc-fill"></div>
          </div>
        </div>
      </div>

      <div class="kpi-bento-grid">
        <div class="kpi">
          <span class="eyebrow">Riesgo Live</span>
          <div class="kpi-label">Drawdown Actual</div>
          <div class="kpi-val" id="kpi-dd">—</div>
          <div class="kpi-sub" id="kpi-peak-eq">—</div>
        </div>
        <div class="kpi bt-card">
          <span class="eyebrow">Backtest Base</span>
          <div class="kpi-label">CAGR Histórico</div>
          <div class="kpi-val" id="kpi-bt-cagr">—</div>
          <div class="kpi-sub" id="kpi-bt-comp">vs S&amp;P 500 — · Obj 10%</div>
        </div>
        <div class="kpi bt-card">
          <span class="eyebrow">Backtest Base</span>
          <div class="kpi-label">Sharpe Convencional</div>
          <div class="kpi-val" id="kpi-bt-sharpe">—</div>
          <div class="kpi-sub" id="kpi-bt-calmar">—</div>
        </div>
        <div class="kpi bt-card">
          <span class="eyebrow">Backtest Base</span>
          <div class="kpi-label">Max Drawdown</div>
          <div class="kpi-val" id="kpi-bt-mdd">—</div>
          <div class="kpi-sub" id="kpi-bt-win">—</div>
        </div>
      </div>
    </section>

    <section class="card" id="arena-section">
      <div class="card-head">
        <div class="card-title-group">
          <span class="eyebrow">Arena Paper &amp; Backtest</span>
          <h2 class="card-title" id="arena-title">Quant Arena — 6 Estrategias Compitiendo ($3,000 c/u · 0% ETFs)</h2>
        </div>
        <span class="subline" id="arena-status">Sin datos arena todavía</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th><th>Estrategia</th><th class="num">Equity Paper $</th><th class="num">PnL Paper %</th>
              <th class="num">Pos.</th><th class="num">CAGR 10a</th><th class="num">Sharpe</th>
              <th class="num">MaxDD</th><th class="num">Calmar</th><th class="num">2022</th>
              <th class="num">2024</th><th class="num">Trades</th>
            </tr>
          </thead>
          <tbody id="tbl-arena-leaderboard"></tbody>
        </table>
      </div>
      <div class="arena-toggles" id="arena-toggles"></div>
      <div id="arena-chart"></div>
      <div class="arena-tabs" id="arena-tabs"></div>
      <div class="arena-meta" id="arena-inspector-meta">Selecciona una estrategia para inspeccionar su cartera paper</div>
      <div class="two-col">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Ticker</th><th>Sector</th><th class="num">Qty</th>
                <th class="num">Valor $</th><th class="num">Peso %</th><th class="num">PnL $</th>
              </tr>
            </thead>
            <tbody id="tbl-arena-positions"></tbody>
          </table>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Fecha</th><th>Ticker</th><th>Lado</th><th class="num">Qty</th>
                <th class="num">Precio</th><th class="num">Fee</th>
              </tr>
            </thead>
            <tbody id="tbl-arena-fills"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="card" id="intel-section">
      <div class="card-head">
        <div class="card-title-group">
          <span class="eyebrow">Estructura de Mercado</span>
          <h2 class="card-title">Inteligencia Quant: Macroeconomía, Gammas (GEX), Orderflow y Pivotes</h2>
        </div>
        <div class="controls">
          <span class="subline" id="intel-updated">Sin snapshot quant_intel.json todavía</span>
          <select id="intel-symbol-select" class="intel-select" aria-label="Seleccionar acción">
            <option value="">— Sin acciones —</option>
          </select>
        </div>
      </div>

      <div id="intel-macro-panel"></div>

      <div class="intel-box" style="margin-top:10px;">
        <div class="card-head" style="margin-bottom:8px;">
          <h3 style="margin:0;color:var(--text);font-size:0.88rem;letter-spacing:-0.01em;text-transform:none;" id="intel-sym-header">Panel Microestructura y Gammas (GEX)</h3>
          <span class="subline" id="intel-sym-badge">—</span>
        </div>
        <div id="intel-gex-chart"></div>
        <div id="intel-numeric-cards" class="intel-num-grid"></div>
        <div id="intel-sym-summary" class="intel-summary" style="margin-top:10px;margin-bottom:0;display:none;"></div>
      </div>

      <div style="margin-top:14px;">
        <div class="card-head" style="margin-bottom:8px;">
          <div class="card-title-group">
            <span class="eyebrow">Radar</span>
            <h3 style="margin:0;font-size:0.88rem;color:var(--text);">Multi-Acción (click en una fila para inspeccionar)</h3>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Ticker</th><th>Señal</th><th>Régimen Gamma</th>
                <th class="num">Call Wall</th><th class="num">Put Wall</th>
                <th class="num">VPOC</th><th class="num">Soporte</th>
                <th class="num">Resistencia</th><th class="num">OFI 20d</th><th class="num">R:R</th>
              </tr>
            </thead>
            <tbody id="tbl-intel-radar"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="charts-grid" id="perf-section">
      <div class="card">
        <div class="card-head">
          <div class="card-title-group">
            <span class="eyebrow">Rendimiento Histórico</span>
            <h2 class="card-title" id="eq-chart-title">Crecimiento de Capital (Backtest Base vs S&amp;P 500 vs Objetivo 10% vs Stress -2.5%)</h2>
          </div>
          <div class="seg-tabs">
            <button id="tab-bt" class="active" type="button">Backtest Base</button>
            <button id="tab-live" type="button">Curva Paper Live</button>
          </div>
        </div>
        <div id="chart-equity"></div>
      </div>

      <div class="charts-two">
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div class="card-title-group">
              <span class="eyebrow">Riesgo Relativo</span>
              <h2 class="card-title">Curva Drawdown (%) · Estrategia vs S&amp;P 500</h2>
            </div>
          </div>
          <div id="chart-drawdown"></div>
        </div>
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div class="card-title-group">
              <span class="eyebrow">Consistencia Anual</span>
              <h2 class="card-title">Rentabilidad Anual (2018–2026) · Estrategia vs S&amp;P 500 (+10%)</h2>
            </div>
          </div>
          <div id="chart-annual"></div>
        </div>
      </div>
    </section>

    <section class="card" id="positions-section">
      <div class="card-head">
        <div class="card-title-group">
          <span class="eyebrow">Cartera en Vivo</span>
          <h2 class="card-title">Posiciones Abiertas Paper Trading</h2>
        </div>
        <span class="subline" id="positions-summary">0 posiciones activas</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ticker</th><th>Sector</th><th class="num">Acciones</th>
              <th class="num">Entrada</th><th class="num">Actual</th>
              <th class="num">Valor $</th><th class="num">Peso %</th>
              <th class="num">PnL $</th><th class="num">PnL %</th>
              <th class="num">Máximo</th><th class="num">Stop Est. / Dist.</th>
            </tr>
          </thead>
          <tbody id="tbl-positions"></tbody>
        </table>
      </div>
    </section>

    <section class="card" id="learning-section">
      <div class="card-head">
        <div class="card-title-group">
          <span class="eyebrow">Motor Adaptativo</span>
          <h2 class="card-title">Aprendizaje IC y Automejora (Medio/Largo Plazo)</h2>
        </div>
        <span class="subline" id="learn-source">Fuente: —</span>
      </div>
      <div class="learn-grid">
        <div>
          <div id="learn-weights"></div>
          <div class="chips-row" id="learn-penalties"></div>
        </div>
        <div>
          <div class="learn-kpis">
            <div class="mini-kpi">
              <div class="lbl">Stop Dinámico</div>
              <div class="val" id="learn-stop">—</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Whipsaws vs Caídas Frenadas</div>
              <div class="val" id="learn-whipsaw">—</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Post-mortems</div>
              <div class="val" id="learn-total">—</div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Fecha</th><th>Símbolo</th><th>Categoría</th><th class="num">Post-21d</th><th>Lección</th>
                </tr>
              </thead>
              <tbody id="tbl-postmortems"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="card" id="backtest-section">
      <div class="card-head">
        <div class="card-title-group">
          <span class="eyebrow">Auditoría Histórica</span>
          <h2 class="card-title">Resultados Backtest, Subperiodos y Stress Tests</h2>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Escenario</th><th>Periodo</th><th class="num">CAGR</th>
              <th class="num">Ret. Total</th><th class="num">Vol. Anual</th>
              <th class="num">Sharpe</th><th class="num">Sortino</th>
              <th class="num">Max DD</th><th class="num">Calmar</th>
              <th class="num">Win Rate</th><th class="num">Trades</th>
            </tr>
          </thead>
          <tbody id="tbl-backtest"></tbody>
        </table>
      </div>
    </section>

    <div class="two-col">
      <section class="card">
        <div class="card-head">
          <div class="card-title-group">
            <span class="eyebrow">Ejecución y Fricción</span>
            <h2 class="card-title">Últimas Órdenes Ejecutadas (Fills)</h2>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Fecha</th><th>Ticker</th><th>Lado</th><th class="num">Acciones</th>
                <th class="num">Precio Fill</th><th class="num">Slippage</th><th class="num">Fee</th>
              </tr>
            </thead>
            <tbody id="tbl-fills"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <div class="card-title-group">
            <span class="eyebrow">Riesgo de Noticias</span>
            <h2 class="card-title">Alertas RSS de Noticias</h2>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Fecha</th><th>Ticker</th><th class="num">Score</th><th>Bandera</th><th>Titular</th>
              </tr>
            </thead>
            <tbody id="tbl-news"></tbody>
          </table>
        </div>
      </section>
    </div>
  </div>

  <script>
    (function () {
      const state = {
        paused: false,
        eqMode: "backtest",
        payload: null,
        timerId: null,
        arenaVisible: {},
        arenaActiveSid: null,
        intelSymbol: null
      };

      const tokenParam = new URLSearchParams(window.location.search).get("token") || "";
      function withToken(path) {
        if (!tokenParam) return path;
        const sep = path.includes("?") ? "&" : "?";
        return path + sep + "token=" + encodeURIComponent(tokenParam);
      }

      function esc(v) {
        return String(v == null ? "" : v)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function fmtUsd(v) {
        if (v == null || !isFinite(v)) return "—";
        return "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      }
      function fmtPct(v, dec) {
        if (v == null || !isFinite(v)) return "—";
        const d = dec == null ? 2 : dec;
        return (Number(v) * 100).toFixed(d) + "%";
      }
      function fmtNum(v, dec) {
        if (v == null || !isFinite(v)) return "—";
        return Number(v).toFixed(dec == null ? 2 : dec);
      }
      function clsSign(v) {
        if (v == null || !isFinite(v) || v === 0) return "";
        return v > 0 ? "pos" : "neg";
      }
      function fmtUptime(sec) {
        const s = Math.max(0, Math.floor(sec || 0));
        const h = Math.floor(s / 3600);
        const m = Math.floor((s % 3600) / 60);
        const rem = s % 60;
        if (h > 0) return h + "h " + m + "m";
        if (m > 0) return m + "m " + rem + "s";
        return rem + "s";
      }

      function polylinePoints(vals, x0, y0, w, h, ymin, ymax) {
        const n = vals.length;
        if (!n) return "";
        const span = ymax > ymin ? (ymax - ymin) : 1;
        const pts = [];
        for (let i = 0; i < n; i++) {
          const x = x0 + (w * i) / Math.max(1, n - 1);
          const y = y0 + h - ((vals[i] - ymin) / span) * h;
          pts.push(x.toFixed(1) + "," + y.toFixed(1));
        }
        return pts.join(" ");
      }

      function emptySvg(msg, h) {
        return '<svg viewBox="0 0 720 ' + h + '" style="width:100%;height:' + h + 'px;display:block">' +
          '<text x="360" y="' + (h / 2) + '" text-anchor="middle" fill="#7c8596" font-size="12.5" font-family="system-ui,sans-serif">' + esc(msg) + '</text></svg>';
      }

      function attachLineTooltip(host, meta) {
        const hit = host.querySelector(".chart-hit");
        const tip = host.querySelector(".chart-tip");
        const xhair = host.querySelector(".chart-xhair");
        const svg = host.querySelector("svg");
        if (!hit || !tip || !xhair || !svg || !meta || !meta.dates || !meta.dates.length) return;

        hit.addEventListener("mousemove", function (ev) {
          const rect = svg.getBoundingClientRect();
          if (!rect.width) return;
          const svgX = ((ev.clientX - rect.left) / rect.width) * meta.w;
          const n = meta.dates.length;
          const rawIdx = n === 1 ? 0 : Math.round(((svgX - meta.pl) / Math.max(1, meta.pw)) * (n - 1));
          const idx = Math.max(0, Math.min(n - 1, rawIdx));
          const cx = meta.pl + (meta.pw * idx) / Math.max(1, n - 1);
          xhair.setAttribute("x1", cx.toFixed(1));
          xhair.setAttribute("x2", cx.toFixed(1));
          xhair.setAttribute("opacity", "1");

          const rows = meta.series.map(function (s) {
            const val = s.vals && idx < s.vals.length ? s.vals[idx] : null;
            const formatted = meta.fmt(val);
            return '<div class="chart-tip-row">' +
              '<span class="chart-tip-lbl"><span class="arena-dot" style="background:' + esc(s.color) + ';width:7px;height:7px"></span>' + esc(s.label) + '</span>' +
              '<strong>' + esc(formatted) + '</strong></div>';
          }).join("");
          tip.innerHTML = '<div class="chart-tip-date">' + esc(String(meta.dates[idx]).slice(0, 16)) + '</div>' + rows;
          tip.style.display = "block";

          const pxLeft = ev.clientX - rect.left;
          const tipW = tip.offsetWidth || 170;
          const placeLeft = pxLeft + 16 + tipW > rect.width ? (pxLeft - tipW - 14) : (pxLeft + 14);
          tip.style.left = Math.max(4, placeLeft) + "px";
          tip.style.top = "10px";
        });
        hit.addEventListener("mouseleave", function () {
          xhair.setAttribute("opacity", "0");
          tip.style.display = "none";
        });
      }

      function fmtCap(v) {
        const n = Number(v);
        if (!isFinite(n) || n <= 0) return "$3,000";
        return "$" + Math.round(n).toLocaleString("en-US");
      }

      function renderEquityChart(data) {
        const host = document.getElementById("chart-equity");
        const titleEl = document.getElementById("eq-chart-title");
        const acct = data.account || {};
        const capStr = fmtCap(acct.initial_capital);
        document.getElementById("tab-bt").textContent = "Backtest " + capStr;

        if (state.eqMode === "live") {
          titleEl.textContent = "Curva Paper Trading Live (Equity History)";
          const hist = data.equity_history || [];
          if (!hist.length) {
            host.innerHTML = emptySvg("Sin puntos en equity_history todavía (ejecuta daemon o run-once)", 256);
            return;
          }
          const dates = hist.map(p => String(p.timestamp).slice(0, 16).replace("T", " "));
          const eq = hist.map(p => Number(p.equity));
          drawLineSvg(host, dates, [{ label: "Equity Paper ($)", vals: eq, color: "#2dd4bf", dash: "" }], true);
          return;
        }

        titleEl.textContent = "Crecimiento de " + capStr + " (Backtest Base vs S&P 500 vs Objetivo 10% vs Stress -2.5%)";
        const curves = (data.backtest && data.backtest.curves) || {};
        const base = curves.base || {};
        const dates = base.dates || [];
        if (!dates.length || !(base.equity || []).length) {
          host.innerHTML = emptySvg("Ejecuta backtest para generar curvas históricas de " + capStr, 256);
          return;
        }
        const series = [
          { label: "Estrategia Base", vals: base.equity || [], color: "#2dd4bf", dash: "" },
          { label: "S&P 500", vals: (curves.benchmark_sp500 && curves.benchmark_sp500.equity) || [], color: "#8c96a6", dash: "" },
          { label: "Objetivo 10%", vals: (curves.hurdle_10pct && curves.hurdle_10pct.equity) || [], color: "#fbbf24", dash: "5,4" },
          { label: "Stress -2.5%", vals: (curves.stress_survivorship && curves.stress_survivorship.equity) || [], color: "#a78bfa", dash: "4,4" }
        ].filter(s => s.vals.length > 0);
        drawLineSvg(host, dates, series, false);
      }

      function drawLineSvg(host, dates, series, isLive) {
        const w = 780, h = 260, pl = 66, pr = 18, pt = 30, pb = 32;
        const pw = w - pl - pr, ph = h - pt - pb;
        const all = [];
        series.forEach(s => s.vals.forEach(v => { if (isFinite(v)) all.push(v); }));
        if (!all.length) { host.innerHTML = emptySvg("Sin datos numéricos", h); return; }
        let ymin = Math.min.apply(null, all) * 0.96;
        let ymax = Math.max.apply(null, all) * 1.04;
        if (ymax <= ymin) ymax = ymin + 1000;

        let out = ['<div class="chart-wrap"><svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        out.push('<defs><linearGradient id="grad-eq-primary" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="' + esc(series[0].color) + '" stop-opacity="0.22"/><stop offset="100%" stop-color="' + esc(series[0].color) + '" stop-opacity="0.01"/></linearGradient></defs>');
        for (let step = 0; step < 5; step++) {
          const frac = step / 4;
          const yv = ymin + (ymax - ymin) * frac;
          const yp = pt + ph - frac * ph;
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="rgba(255,255,255,0.06)"/>');
          const lbl = ymax < 20000
            ? ("$" + Math.round(yv).toLocaleString("en-US"))
            : (isLive ? ("$" + (yv / 1000).toFixed(1) + "k") : ("$" + Math.round(yv / 1000) + "k"));
          out.push('<text x="' + (pl - 9) + '" y="' + (yp + 3.5).toFixed(1) + '" text-anchor="end" fill="#7c8596" font-size="10" font-family="monospace">' + lbl + '</text>');
        }
        const n = dates.length;
        if (n >= 1) {
          const idxs = n === 1 ? [0] : [0, Math.floor(n / 2), n - 1];
          idxs.forEach((idx, k) => {
            const anchor = k === 0 ? "start" : (k === idxs.length - 1 ? "end" : "middle");
            const xp = pl + (pw * idx) / Math.max(1, n - 1);
            out.push('<text x="' + xp.toFixed(1) + '" y="' + (h - 9) + '" text-anchor="' + anchor + '" fill="#7c8596" font-size="10" font-family="monospace">' + esc(dates[idx].slice(0, 16)) + '</text>');
          });
        }
        if (series.length) {
          const pVals = series[0].vals.slice(0, Math.min(n, series[0].vals.length));
          const pPts = polylinePoints(pVals, pl, pt, pw, ph, ymin, ymax);
          if (pPts && pVals.length >= 2) {
            const lastX = (pl + (pw * (pVals.length - 1)) / Math.max(1, n - 1)).toFixed(1);
            const baseY = (pt + ph).toFixed(1);
            out.push('<polygon fill="url(#grad-eq-primary)" points="' + pl + ',' + baseY + ' ' + pPts + ' ' + lastX + ',' + baseY + '"/>');
          }
        }
        series.forEach((s, sIdx) => {
          const len = Math.min(n, s.vals.length);
          const valsSlice = s.vals.slice(0, len);
          const pts = polylinePoints(valsSlice, pl, pt, pw, ph, ymin, ymax);
          if (pts) {
            const dAttr = s.dash ? ' stroke-dasharray="' + s.dash + '"' : "";
            out.push('<polyline fill="none" stroke="' + esc(s.color) + '" stroke-width="' + (sIdx === 0 ? "2.3" : "1.7") + '" stroke-linecap="round" stroke-linejoin="round"' + dAttr + ' points="' + pts + '"/>');
            if (sIdx === 0 && len >= 1) {
              const lastVal = valsSlice[len - 1];
              if (isFinite(lastVal)) {
                const span = ymax > ymin ? (ymax - ymin) : 1;
                const ex = pl + (pw * (len - 1)) / Math.max(1, n - 1);
                const ey = pt + ph - ((lastVal - ymin) / span) * ph;
                out.push('<circle cx="' + ex.toFixed(1) + '" cy="' + ey.toFixed(1) + '" r="3.4" fill="' + esc(s.color) + '" stroke="#090a0c" stroke-width="1.5"/>');
              }
            }
          }
        });
        out.push('<line class="chart-xhair" x1="' + pl + '" y1="' + pt + '" x2="' + pl + '" y2="' + (pt + ph) + '" stroke="rgba(255,255,255,0.28)" stroke-dasharray="3,3" opacity="0"/>');
        let lx = pl;
        series.forEach(s => {
          out.push('<rect x="' + lx + '" y="10" width="12" height="3" rx="1.5" fill="' + esc(s.color) + '"/>');
          out.push('<text x="' + (lx + 16) + '" y="14.5" fill="#c5cbd6" font-size="10.5">' + esc(s.label) + '</text>');
          lx += Math.max(115, s.label.length * 6.5 + 34);
        });
        out.push('<rect class="chart-hit" x="' + pl + '" y="' + pt + '" width="' + pw + '" height="' + ph + '" fill="transparent"/>');
        out.push('</svg><div class="chart-tip"></div></div>');
        host.innerHTML = out.join("");
        attachLineTooltip(host, { w: w, pl: pl, pw: pw, dates: dates, series: series, fmt: fmtUsd });
      }

      function renderDrawdownChart(data) {
        const host = document.getElementById("chart-drawdown");
        const curves = (data.backtest && data.backtest.curves) || {};
        const base = curves.base || {};
        const bench = curves.benchmark_sp500 || {};
        const dates = base.dates || [];
        const sdd = base.drawdown || [];
        const bdd = bench.drawdown || [];
        if (!dates.length || !sdd.length) {
          host.innerHTML = emptySvg("Sin serie de drawdown disponible", 224);
          return;
        }
        const w = 680, h = 224, pl = 52, pr = 16, pt = 28, pb = 30;
        const pw = w - pl - pr, ph = h - pt - pb;
        const minLen = bdd.length ? Math.min(dates.length, sdd.length, bdd.length) : Math.min(dates.length, sdd.length);
        const sSlice = sdd.slice(0, minLen);
        const bSlice = bdd.slice(0, minLen);
        const ymin = Math.min(-0.05, Math.min.apply(null, sSlice.concat(bSlice))) * 1.1;
        const ymax = 0.0;

        let out = ['<div class="chart-wrap"><svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        out.push('<defs><linearGradient id="grad-dd-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f87171" stop-opacity="0.04"/><stop offset="100%" stop-color="#f87171" stop-opacity="0.28"/></linearGradient></defs>');
        for (let step = 0; step < 4; step++) {
          const frac = step / 3;
          const yv = ymin + (ymax - ymin) * frac;
          const yp = pt + ph - frac * ph;
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="rgba(255,255,255,0.06)"/>');
          out.push('<text x="' + (pl - 8) + '" y="' + (yp + 3.5).toFixed(1) + '" text-anchor="end" fill="#7c8596" font-size="10" font-family="monospace">' + (yv * 100).toFixed(0) + '%</text>');
        }
        [0, Math.floor(minLen / 2), minLen - 1].forEach((idx, k) => {
          const anchor = k === 0 ? "start" : (k === 2 ? "end" : "middle");
          const xp = pl + (pw * idx) / Math.max(1, minLen - 1);
          out.push('<text x="' + xp.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="' + anchor + '" fill="#7c8596" font-size="10" font-family="monospace">' + esc(dates[idx].slice(0, 10)) + '</text>');
        });
        if (bSlice.length) {
          out.push('<polyline fill="none" stroke="#8c96a6" stroke-width="1.5" stroke-dasharray="4,3" stroke-linecap="round" stroke-linejoin="round" points="' + polylinePoints(bSlice, pl, pt, pw, ph, ymin, ymax) + '"/>');
        }
        const sPts = polylinePoints(sSlice, pl, pt, pw, ph, ymin, ymax);
        out.push('<polygon fill="url(#grad-dd-fill)" points="' + pl + ',' + pt + ' ' + sPts + ' ' + (pl + pw).toFixed(1) + ',' + pt + '"/>');
        out.push('<polyline fill="none" stroke="#f87171" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="' + sPts + '"/>');
        out.push('<line class="chart-xhair" x1="' + pl + '" y1="' + pt + '" x2="' + pl + '" y2="' + (pt + ph) + '" stroke="rgba(255,255,255,0.28)" stroke-dasharray="3,3" opacity="0"/>');
        out.push('<rect x="' + pl + '" y="9" width="12" height="3" rx="1.5" fill="#f87171"/><text x="' + (pl + 16) + '" y="13.5" fill="#c5cbd6" font-size="10.5">Estrategia DD</text>');
        if (bSlice.length) {
          out.push('<rect x="' + (pl + 118) + '" y="9" width="12" height="3" rx="1.5" fill="#8c96a6"/><text x="' + (pl + 134) + '" y="13.5" fill="#c5cbd6" font-size="10.5">S&amp;P 500 DD</text>');
        }
        out.push('<rect class="chart-hit" x="' + pl + '" y="' + pt + '" width="' + pw + '" height="' + ph + '" fill="transparent"/>');
        out.push('</svg><div class="chart-tip"></div></div>');
        host.innerHTML = out.join("");
        const tipSeries = [{ label: "Estrategia DD", vals: sSlice, color: "#f87171" }];
        if (bSlice.length) tipSeries.push({ label: "S&P 500 DD", vals: bSlice, color: "#8c96a6" });
        attachLineTooltip(host, { w: w, pl: pl, pw: pw, dates: dates.slice(0, minLen), series: tipSeries, fmt: v => fmtPct(v, 2) });
      }

      function renderAnnualChart(data) {
        const host = document.getElementById("chart-annual");
        const metrics = (data.backtest && data.backtest.metrics) || {};
        const sAnn = (metrics.base && metrics.base.annual_returns) || {};
        const bAnn = (metrics.benchmark_sp500 && metrics.benchmark_sp500.annual_returns) || {};
        const years = Array.from(new Set(Object.keys(sAnn).concat(Object.keys(bAnn)))).sort();
        if (!years.length) {
          host.innerHTML = emptySvg("Sin retornos anuales 2018–2026 disponibles", 224);
          return;
        }
        const vals = years.map(y => Number(sAnn[y] || 0)).concat(years.map(y => Number(bAnn[y] || 0))).concat([0.10, -0.10]);
        let ymin = Math.min.apply(null, vals) * 1.15;
        let ymax = Math.max.apply(null, vals) * 1.15;
        if (ymin > -0.05) ymin = -0.05;
        if (ymax < 0.15) ymax = 0.15;
        const span = ymax - ymin;

        const w = 680, h = 224, pl = 52, pr = 36, pt = 28, pb = 30;
        const pw = w - pl - pr, ph = h - pt - pb;
        const yPx = v => pt + ph - ((v - ymin) / span) * ph;

        let out = ['<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        [-0.20, 0.0, 0.10, 0.20, 0.40].forEach(tick => {
          if (tick >= ymin && tick <= ymax) {
            const yp = yPx(tick);
            out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="rgba(255,255,255,0.06)"/>');
            out.push('<text x="' + (pl - 8) + '" y="' + (yp + 3.5).toFixed(1) + '" text-anchor="end" fill="#7c8596" font-size="10" font-family="monospace">' + Math.round(tick * 100) + '%</text>');
          }
        });
        out.push('<line x1="' + pl + '" y1="' + yPx(0).toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yPx(0).toFixed(1) + '" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>');
        const y10 = yPx(0.10);
        out.push('<line x1="' + pl + '" y1="' + y10.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + y10.toFixed(1) + '" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="5,4"/>');
        out.push('<rect x="' + (w - pr + 3) + '" y="' + (y10 - 8).toFixed(1) + '" width="29" height="15" rx="4" fill="rgba(251,191,36,0.16)" stroke="rgba(251,191,36,0.4)"/>');
        out.push('<text x="' + (w - pr + 17.5).toFixed(1) + '" y="' + (y10 + 3).toFixed(1) + '" text-anchor="middle" fill="#fcd34d" font-size="9" font-family="monospace" font-weight="700">10%</text>');

        const gw = pw / Math.max(1, years.length);
        const bw = Math.min(20, gw * 0.34);
        years.forEach((yr, i) => {
          const cx = pl + (i + 0.5) * gw;
          [{ off: -bw - 1.5, val: Number(sAnn[yr] || 0), col: "#2dd4bf", lbl: "Estrategia" }, { off: 1.5, val: Number(bAnn[yr] || 0), col: "#64748b", lbl: "S&P 500" }].forEach(b => {
            const ty = yPx(Math.max(0, b.val));
            const by = yPx(Math.min(0, b.val));
            out.push('<rect x="' + (cx + b.off).toFixed(1) + '" y="' + ty.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, by - ty).toFixed(1) + '" rx="2.5" fill="' + b.col + '" fill-opacity="0.9"><title>' + esc(yr) + ' · ' + esc(b.lbl) + ': ' + esc(fmtPct(b.val, 2)) + '</title></rect>');
          });
          out.push('<text x="' + cx.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="middle" fill="#7c8596" font-size="10" font-family="monospace">' + esc(yr) + '</text>');
        });
        out.push('<rect x="' + pl + '" y="9" width="10" height="8" rx="2" fill="#2dd4bf"/><text x="' + (pl + 14) + '" y="16" fill="#c5cbd6" font-size="10.5">Estrategia</text>');
        out.push('<rect x="' + (pl + 88) + '" y="9" width="10" height="8" rx="2" fill="#64748b"/><text x="' + (pl + 102) + '" y="16" fill="#c5cbd6" font-size="10.5">S&amp;P 500</text>');
        out.push('<line x1="' + (pl + 168) + '" y1="13" x2="' + (pl + 186) + '" y2="13" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="4,3"/><text x="' + (pl + 191) + '" y="16" fill="#c5cbd6" font-size="10.5">Objetivo 10%</text>');
        out.push("</svg>");
        host.innerHTML = out.join("");
      }

      function renderTables(data) {
        const posBody = document.getElementById("tbl-positions");
        const positions = data.positions || [];
        document.getElementById("positions-summary").textContent = positions.length + " posiciones activas";
        if (!positions.length) {
          posBody.innerHTML = '<tr><td colspan="11" class="empty">Sin posiciones abiertas en paper_trading.db</td></tr>';
        } else {
          posBody.innerHTML = positions.map(p => {
            const c = clsSign(p.unrealized_pnl);
            const wPct = Math.max(0, Math.min(100, Number(p.weight_pct || 0) * 100));
            return '<tr>' +
              '<td><strong>' + esc(p.symbol) + '</strong></td>' +
              '<td>' + esc(p.sector) + '</td>' +
              '<td class="num">' + fmtNum(p.quantity, 4) + '</td>' +
              '<td class="num">' + fmtUsd(p.avg_cost) + '</td>' +
              '<td class="num">' + fmtUsd(p.last_price) + '</td>' +
              '<td class="num">' + fmtUsd(p.market_value) + '</td>' +
              '<td class="num"><span class="weight-cell"><span class="mini-w-track"><span class="mini-w-fill" style="width:' + wPct.toFixed(1) + '%"></span></span>' + fmtPct(p.weight_pct, 1) + '</span></td>' +
              '<td class="num ' + c + '">' + fmtUsd(p.unrealized_pnl) + '</td>' +
              '<td class="num ' + c + '">' + fmtPct(p.unrealized_pnl_pct, 2) + '</td>' +
              '<td class="num">' + fmtUsd(p.peak_price) + '</td>' +
              '<td class="num">' + fmtUsd(p.stop_floor_est) + ' <span style="color:var(--muted)">(' + fmtPct(p.dist_to_stop_pct, 1) + ')</span></td>' +
              '</tr>';
          }).join("");
        }

        const btBody = document.getElementById("tbl-backtest");
        const metrics = (data.backtest && data.backtest.metrics) || {};
        const orderKeys = ["base", "static_no_learning", "wf_2018_2021", "wf_2022_2026", "stress_slippage", "stress_survivorship", "equal_weight_stocks", "benchmark_sp500", "hurdle_10pct"];
        const keys = orderKeys.filter(k => metrics[k]).concat(Object.keys(metrics).filter(k => orderKeys.indexOf(k) === -1));
        if (!keys.length) {
          btBody.innerHTML = '<tr><td colspan="11" class="empty">Sin backtest_metrics.json en reports/</td></tr>';
        } else {
          btBody.innerHTML = keys.map(k => {
            const m = metrics[k];
            return '<tr>' +
              '<td><strong>' + esc(m.name || k) + '</strong></td>' +
              '<td>' + esc((m.start_date || "") + " → " + (m.end_date || "")) + '</td>' +
              '<td class="num ' + clsSign(m.cagr) + '">' + fmtPct(m.cagr, 2) + '</td>' +
              '<td class="num ' + clsSign(m.total_return) + '">' + fmtPct(m.total_return, 2) + '</td>' +
              '<td class="num">' + fmtPct(m.ann_vol, 2) + '</td>' +
              '<td class="num">' + fmtNum(m.sharpe, 2) + '</td>' +
              '<td class="num">' + fmtNum(m.sortino, 2) + '</td>' +
              '<td class="num neg">' + fmtPct(m.max_drawdown, 2) + '</td>' +
              '<td class="num">' + fmtNum(m.calmar, 2) + '</td>' +
              '<td class="num">' + fmtPct(m.win_rate, 1) + '</td>' +
              '<td class="num">' + (m.total_trades == null ? "—" : esc(m.total_trades)) + '</td>' +
              '</tr>';
          }).join("");
        }

        const fillsBody = document.getElementById("tbl-fills");
        const fills = data.fills || [];
        if (!fills.length) {
          fillsBody.innerHTML = '<tr><td colspan="7" class="empty">Sin órdenes ejecutadas todavía</td></tr>';
        } else {
          fillsBody.innerHTML = fills.map(f => {
            const sideCls = f.side === "BUY" ? "buy" : "sell";
            return '<tr>' +
              '<td>' + esc(String(f.filled_at).slice(0, 19).replace("T", " ")) + '</td>' +
              '<td><strong>' + esc(f.symbol) + '</strong></td>' +
              '<td><span class="sem-badge ' + sideCls + '">' + esc(f.side) + '</span></td>' +
              '<td class="num">' + fmtNum(f.quantity, 4) + '</td>' +
              '<td class="num">' + fmtUsd(f.fill_price) + '</td>' +
              '<td class="num">' + fmtNum(f.slippage_bps, 1) + ' bps</td>' +
              '<td class="num">' + fmtUsd(f.fee) + '</td>' +
              '</tr>';
          }).join("");
        }

        const newsBody = document.getElementById("tbl-news");
        const news = data.news_alerts || [];
        if (!news.length) {
          newsBody.innerHTML = '<tr><td colspan="5" class="empty">Sin alertas RSS registradas</td></tr>';
        } else {
          newsBody.innerHTML = news.map(n => {
            const flag = n.red_flag ? '<span class="sem-badge danger">ROJA</span>' : '<span class="sem-badge ok">OK</span>';
            return '<tr>' +
              '<td>' + esc(String(n.timestamp).slice(0, 19).replace("T", " ")) + '</td>' +
              '<td><strong>' + esc(n.symbol) + '</strong></td>' +
              '<td class="num ' + clsSign(n.score) + '">' + fmtNum(n.score, 2) + '</td>' +
              '<td>' + flag + '</td>' +
              '<td class="wrap">' + esc(n.headline) + '</td>' +
              '</tr>';
          }).join("");
        }
      }

      function renderLearning(data) {
        const learn = data.learning || {};
        const weights = learn.factor_weights || [0.5, 0.3, 0.15, 0.05];
        const priors = learn.prior_weights || [0.5, 0.3, 0.15, 0.05];
        const labels = ["Momentum", "Tendencia", "Estabilidad", "Timing"];
        const srcMap = { live_db: "SQLite Live", backtest: "Resumen Backtest", prior: "Prior Inicial" };
        document.getElementById("learn-source").textContent = "Fuente: " + (srcMap[learn.source] || learn.source || "—");

        document.getElementById("learn-weights").innerHTML = labels.map((lbl, idx) => {
          const cur = Math.max(0, Math.min(1, Number(weights[idx] || 0))) * 100;
          const pri = Math.max(0, Math.min(1, Number(priors[idx] || 0))) * 100;
          return '<div class="weight-item">' +
            '<div class="weight-head"><span><strong>' + esc(lbl) + '</strong></span>' +
            '<span class="vals">' + cur.toFixed(1) + '% <span style="color:var(--muted)">(prior ' + pri.toFixed(0) + '%)</span></span></div>' +
            '<div class="bar-track">' +
            '<div class="bar-fill" style="width:' + cur.toFixed(1) + '%"></div>' +
            '<div class="bar-prior" style="left:' + pri.toFixed(1) + '%" title="Prior ' + pri.toFixed(0) + '%"></div>' +
            '</div></div>';
        }).join("");

        document.getElementById("learn-stop").textContent = fmtPct(learn.dynamic_stop_pct, 1);
        const whips = Number(learn.whipsaw_count || 0);
        const saves = Number(learn.true_save_count || 0);
        document.getElementById("learn-whipsaw").textContent = whips + " vs " + saves;
        document.getElementById("learn-total").textContent = String(Number(learn.total_postmortems || 0));

        const streaks = learn.symbol_loss_streaks || {};
        const penChips = [];
        Object.keys(streaks).sort().forEach(sym => {
          const entry = streaks[sym];
          const count = Array.isArray(entry) ? Number(entry[0] || 0) : Number(entry || 0);
          const dt = Array.isArray(entry) && entry[1] ? String(entry[1]).slice(0, 10) : "";
          if (count >= 2) {
            penChips.push('<span class="chip-loss">' + esc(sym) + ' · ' + count + ' pérdidas' + (dt ? (' (' + esc(dt) + ')') : '') + '</span>');
          }
        });
        document.getElementById("learn-penalties").innerHTML =
          '<span style="font-size:0.8rem;color:var(--muted)">Tickers penalizados por rachas recientes:</span> ' +
          (penChips.length ? penChips.join("") : '<span style="font-size:0.8rem;color:var(--muted)">Ninguno activo</span>');

        const pmBody = document.getElementById("tbl-postmortems");
        const pms = learn.postmortems || [];
        if (!pms.length) {
          pmBody.innerHTML = '<tr><td colspan="5" class="empty">Sin lecciones ni post-mortems registrados todavía</td></tr>';
        } else {
          pmBody.innerHTML = pms.slice(0, 10).map(pm => {
            const p21 = pm.post_21d_return;
            const p21Txt = p21 == null ? "Pendiente" : fmtPct(p21, 1);
            const p21Cls = p21 == null ? "" : clsSign(p21);
            return '<tr>' +
              '<td>' + esc(String(pm.exit_date || "").slice(0, 10)) + '</td>' +
              '<td><strong>' + esc(pm.symbol) + '</strong></td>' +
              '<td>' + esc(pm.category) + '</td>' +
              '<td class="num ' + p21Cls + '">' + p21Txt + '</td>' +
              '<td class="wrap">' + esc(pm.lesson) + '</td>' +
              '</tr>';
          }).join("");
        }
      }

      function deriveHurdleValues(dates, initialCap) {
        if (!dates || !dates.length) return [];
        const d0 = Date.parse(String(dates[0]).slice(0, 10));
        return dates.map((d, idx) => {
          const dt = Date.parse(String(d).slice(0, 10));
          const yrs = (isFinite(d0) && isFinite(dt)) ? Math.max(0, (dt - d0) / (365.25 * 86400000)) : (idx / 252);
          return initialCap * Math.pow(1.10, yrs);
        });
      }

      function getArenaSeriesList(arena) {
        const curves = (arena && arena.curves) || {};
        const board = (arena && arena.leaderboard) || [];
        const cap = Number((arena && arena.initial_capital) || 3000) || 3000;
        const series = [];
        let refDates = [];

        board.forEach(item => {
          const c = curves[item.strategy_id];
          if (c && Array.isArray(c.equity) && c.equity.length) {
            if (!refDates.length && Array.isArray(c.dates)) refDates = c.dates;
            series.push({
              key: item.strategy_id,
              label: item.short_name || item.name || item.strategy_id,
              dates: c.dates || refDates,
              vals: c.equity.map(Number),
              color: item.color || "#38bdf8",
              dash: ""
            });
          }
        });

        const sp = curves.benchmark_sp500 || curves.sp500 || curves.benchmark;
        if (sp && Array.isArray(sp.equity) && sp.equity.length) {
          if (!refDates.length && Array.isArray(sp.dates)) refDates = sp.dates;
          series.push({
            key: "benchmark_sp500",
            label: "S&P 500",
            dates: sp.dates || refDates,
            vals: sp.equity.map(Number),
            color: "#94a3b8",
            dash: "3,3"
          });
        }

        const hurdle = curves.hurdle_10pct || curves.hurdle;
        if (hurdle && Array.isArray(hurdle.equity) && hurdle.equity.length) {
          series.push({
            key: "hurdle_10pct",
            label: "Objetivo 10%",
            dates: hurdle.dates || refDates,
            vals: hurdle.equity.map(Number),
            color: "#f59e0b",
            dash: "5,4"
          });
        } else if (refDates.length) {
          series.push({
            key: "hurdle_10pct",
            label: "Objetivo 10%",
            dates: refDates,
            vals: deriveHurdleValues(refDates, cap),
            color: "#f59e0b",
            dash: "5,4"
          });
        }
        return { refDates, series };
      }

      function renderArenaChart(arena) {
        const togglesEl = document.getElementById("arena-toggles");
        const chartEl = document.getElementById("arena-chart");
        const { refDates, series } = getArenaSeriesList(arena);

        if (!series.length || !refDates.length) {
          togglesEl.innerHTML = "";
          chartEl.innerHTML = emptySvg("Ejecuta `quantbot arena-backtest` para comparar las estrategias vs S&P 500", 240);
          return;
        }

        series.forEach(s => {
          if (!(s.key in state.arenaVisible)) state.arenaVisible[s.key] = true;
        });

        togglesEl.innerHTML = series.map(s => {
          const checked = state.arenaVisible[s.key] ? " checked" : "";
          return '<label class="arena-toggle">' +
            '<input type="checkbox" data-arena-series="' + esc(s.key) + '"' + checked + '/>' +
            '<span class="arena-swatch" style="background:' + esc(s.color) + '"></span>' +
            '<span>' + esc(s.label) + '</span></label>';
        }).join("");

        togglesEl.querySelectorAll("input[data-arena-series]").forEach(cb => {
          cb.addEventListener("change", function () {
            state.arenaVisible[this.getAttribute("data-arena-series")] = this.checked;
            renderArenaChart(arena);
          });
        });

        const active = series.filter(s => state.arenaVisible[s.key]);
        if (!active.length) {
          chartEl.innerHTML = emptySvg("Activa al menos una serie en los checkboxes superiores", 240);
          return;
        }

        const w = 780, h = 256, pl = 66, pr = 18, pt = 34, pb = 32;
        const pw = w - pl - pr, ph = h - pt - pb;
        const all = [];
        active.forEach(s => s.vals.forEach(v => { if (isFinite(v)) all.push(v); }));
        if (!all.length) { chartEl.innerHTML = emptySvg("Sin puntos válidos", h); return; }

        let ymin = Math.min.apply(null, all) * 0.96;
        let ymax = Math.max.apply(null, all) * 1.04;
        if (ymax <= ymin) ymax = ymin + 1000;

        const out = ['<div class="chart-wrap"><svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        for (let step = 0; step < 5; step++) {
          const frac = step / 4;
          const yv = ymin + (ymax - ymin) * frac;
          const yp = pt + ph - frac * ph;
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="rgba(255,255,255,0.06)"/>');
          const lbl = ymax < 20000 ? ("$" + Math.round(yv).toLocaleString("en-US")) : ("$" + Math.round(yv / 1000) + "k");
          out.push('<text x="' + (pl - 9) + '" y="' + (yp + 3.5).toFixed(1) + '" text-anchor="end" fill="#7c8596" font-size="10" font-family="monospace">' + lbl + '</text>');
        }
        const n = refDates.length;
        [0, Math.floor(n / 2), n - 1].forEach((idx, k) => {
          const anchor = k === 0 ? "start" : (k === 2 ? "end" : "middle");
          const xp = pl + (pw * idx) / Math.max(1, n - 1);
          out.push('<text x="' + xp.toFixed(1) + '" y="' + (h - 9) + '" text-anchor="' + anchor + '" fill="#7c8596" font-size="10" font-family="monospace">' + esc(String(refDates[idx]).slice(0, 10)) + '</text>');
        });
        active.forEach(s => {
          const len = Math.min(n, s.vals.length);
          const pts = polylinePoints(s.vals.slice(0, len), pl, pt, pw, ph, ymin, ymax);
          if (pts) {
            const dAttr = s.dash ? ' stroke-dasharray="' + s.dash + '"' : "";
            out.push('<polyline fill="none" stroke="' + esc(s.color) + '" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"' + dAttr + ' points="' + pts + '"/>');
          }
        });
        out.push('<line class="chart-xhair" x1="' + pl + '" y1="' + pt + '" x2="' + pl + '" y2="' + (pt + ph) + '" stroke="rgba(255,255,255,0.28)" stroke-dasharray="3,3" opacity="0"/>');
        let lx = pl, ly = 12;
        active.forEach(s => {
          const itemW = Math.max(94, s.label.length * 6.4 + 26);
          if (lx + itemW > w - pr) { lx = pl; ly += 14; }
          out.push('<rect x="' + lx + '" y="' + (ly - 4) + '" width="11" height="3" rx="1.5" fill="' + esc(s.color) + '"/>');
          out.push('<text x="' + (lx + 15) + '" y="' + ly + '" fill="#c5cbd6" font-size="10">' + esc(s.label) + '</text>');
          lx += itemW;
        });
        out.push('<rect class="chart-hit" x="' + pl + '" y="' + pt + '" width="' + pw + '" height="' + ph + '" fill="transparent"/>');
        out.push('</svg><div class="chart-tip"></div></div>');
        chartEl.innerHTML = out.join("");
        attachLineTooltip(chartEl, { w: w, pl: pl, pw: pw, dates: refDates, series: active, fmt: fmtUsd });
      }

      function renderArenaInspector(arena) {
        const tabsEl = document.getElementById("arena-tabs");
        const metaEl = document.getElementById("arena-inspector-meta");
        const posBody = document.getElementById("tbl-arena-positions");
        const fillsBody = document.getElementById("tbl-arena-fills");
        const board = (arena && arena.leaderboard) || [];

        if (!board.length) {
          tabsEl.innerHTML = "";
          metaEl.textContent = "Sin estrategias configuradas todavía.";
          posBody.innerHTML = '<tr><td colspan="6" class="empty">Sin posiciones</td></tr>';
          fillsBody.innerHTML = '<tr><td colspan="6" class="empty">Sin fills</td></tr>';
          return;
        }

        if (!state.arenaActiveSid || !board.some(b => b.strategy_id === state.arenaActiveSid)) {
          const pref = board.find(b => b.strategy_id === "hybrid_alpha");
          state.arenaActiveSid = pref ? pref.strategy_id : board[0].strategy_id;
        }

        tabsEl.innerHTML = board.map(b => {
          const isAct = b.strategy_id === state.arenaActiveSid;
          return '<button type="button" class="' + (isAct ? "active" : "") + '" data-arena-tab="' + esc(b.strategy_id) + '">' +
            '<span class="arena-dot" style="background:' + esc(b.color || "#38bdf8") + ';margin-right:6px;vertical-align:middle"></span>' +
            esc(b.short_name || b.name || b.strategy_id) + '</button>';
        }).join("");

        tabsEl.querySelectorAll("button[data-arena-tab]").forEach(btn => {
          btn.addEventListener("click", function () {
            state.arenaActiveSid = this.getAttribute("data-arena-tab");
            renderArenaInspector(arena);
          });
        });

        const cur = board.find(b => b.strategy_id === state.arenaActiveSid) || board[0];
        metaEl.innerHTML =
          '<span><strong style="color:var(--text)">' + esc(cur.name) + '</strong> · ' + esc(cur.description || "") + '</span>' +
          '<span style="font-family:var(--mono)">Cash: ' + fmtUsd(cur.cash) + ' · Exp: ' + fmtPct(cur.gross_exposure, 1) +
          ' · Reb: ' + esc(cur.last_rebalance_date || "—") + '</span>';

        const positions = cur.positions || [];
        if (!positions.length) {
          posBody.innerHTML = '<tr><td colspan="6" class="empty">Sin posiciones abiertas para ' + esc(cur.short_name || cur.strategy_id) + '</td></tr>';
        } else {
          posBody.innerHTML = positions.map(p => {
            const c = clsSign(p.unrealized_pnl);
            return '<tr>' +
              '<td><strong>' + esc(p.symbol) + '</strong></td>' +
              '<td>' + esc(p.sector) + '</td>' +
              '<td class="num">' + fmtNum(p.quantity, 4) + '</td>' +
              '<td class="num">' + fmtUsd(p.market_value) + '</td>' +
              '<td class="num">' + fmtPct(p.weight_pct, 1) + '</td>' +
              '<td class="num ' + c + '">' + fmtUsd(p.unrealized_pnl) + '</td>' +
              '</tr>';
          }).join("");
        }

        const fills = (cur.recent_fills || []).slice(0, 12);
        if (!fills.length) {
          fillsBody.innerHTML = '<tr><td colspan="6" class="empty">Sin fills recientes para ' + esc(cur.short_name || cur.strategy_id) + '</td></tr>';
        } else {
          fillsBody.innerHTML = fills.map(f => {
            const sideCls = f.side === "BUY" ? "buy" : "sell";
            return '<tr>' +
              '<td>' + esc(String(f.filled_at).slice(0, 16).replace("T", " ")) + '</td>' +
              '<td><strong>' + esc(f.symbol) + '</strong></td>' +
              '<td><span class="sem-badge ' + sideCls + '">' + esc(f.side) + '</span></td>' +
              '<td class="num">' + fmtNum(f.quantity, 4) + '</td>' +
              '<td class="num">' + fmtUsd(f.fill_price) + '</td>' +
              '<td class="num">' + fmtUsd(f.fee) + '</td>' +
              '</tr>';
          }).join("");
        }
      }

      function renderArena(data) {
        const arena = data.arena || {};
        const capStr = fmtCap(arena.initial_capital || (data.account && data.account.initial_capital));
        const board = arena.leaderboard || [];
        const nStrat = Math.max(board.length, 6);
        document.getElementById("arena-title").textContent =
          "Quant Arena — " + nStrat + " Estrategias Compitiendo (" + capStr + " c/u · 0% ETFs)";
        document.getElementById("arena-status").textContent = arena.generated_at
          ? ("Backtest Arena: " + String(arena.generated_at).slice(0, 19).replace("T", " "))
          : (arena.arena_exists ? "Paper Arena activo" : "Esperando arena-backtest / arena-run");

        if (!state.arenaActiveSid || !board.some(b => b.strategy_id === state.arenaActiveSid)) {
          const pref = board.find(b => b.strategy_id === "hybrid_alpha");
          state.arenaActiveSid = pref ? pref.strategy_id : (board[0] ? board[0].strategy_id : null);
        }

        const lbBody = document.getElementById("tbl-arena-leaderboard");
        if (!board.length) {
          lbBody.innerHTML = '<tr><td colspan="12" class="empty">Ejecuta arena-backtest o arena-run para poblar el leaderboard</td></tr>';
        } else {
          lbBody.innerHTML = board.map((row, idx) => {
            const retCls = clsSign(row.paper_return_pct);
            const cagrCls = clsSign(row.cagr);
            const r22Cls = clsSign(row.ret_2022);
            const r24Cls = clsSign(row.ret_2024);
            const isAct = row.strategy_id === state.arenaActiveSid;
            const rankCls = idx === 0 ? "rank-tag top" : "rank-tag";
            const badgeHtml = row.badge ? (' <span class="arena-badge">' + esc(row.badge) + '</span>') : "";
            return '<tr class="row-click' + (isAct ? " row-active" : "") + '" data-arena-row="' + esc(row.strategy_id) + '">' +
              '<td><span class="' + rankCls + '">#' + (idx + 1) + '</span></td>' +
              '<td><span class="arena-name"><span class="arena-dot" style="background:' + esc(row.color || "#2dd4bf") + '"></span><strong>' +
              esc(row.name || row.strategy_id) + '</strong>' + badgeHtml + '</span></td>' +
              '<td class="num">' + fmtUsd(row.equity) + '</td>' +
              '<td class="num ' + retCls + '">' + fmtPct(row.paper_return_pct, 2) + '</td>' +
              '<td class="num">' + esc(row.positions_count != null ? row.positions_count : 0) + '</td>' +
              '<td class="num ' + cagrCls + '">' + fmtPct(row.cagr, 2) + '</td>' +
              '<td class="num">' + fmtNum(row.sharpe, 2) + '</td>' +
              '<td class="num neg">' + fmtPct(row.max_drawdown, 2) + '</td>' +
              '<td class="num">' + fmtNum(row.calmar, 2) + '</td>' +
              '<td class="num ' + r22Cls + '">' + fmtPct(row.ret_2022, 1) + '</td>' +
              '<td class="num ' + r24Cls + '">' + fmtPct(row.ret_2024, 1) + '</td>' +
              '<td class="num">' + (row.total_trades != null ? esc(row.total_trades) : "—") + '</td>' +
              '</tr>';
          }).join("");

          lbBody.querySelectorAll("tr[data-arena-row]").forEach(tr => {
            tr.addEventListener("click", function () {
              state.arenaActiveSid = this.getAttribute("data-arena-row");
              renderArena(data);
            });
          });
        }

        renderArenaChart(arena);
        renderArenaInspector(arena);
      }

      function fmtCompactUsd(v) {
        if (v == null || !isFinite(v)) return "—";
        const n = Number(v);
        const abs = Math.abs(n);
        if (abs >= 1e9) return (n < 0 ? "-$" : "$") + (abs / 1e9).toFixed(2) + "B";
        if (abs >= 1e6) return (n < 0 ? "-$" : "$") + (abs / 1e6).toFixed(2) + "M";
        if (abs >= 1e3) return (n < 0 ? "-$" : "$") + (abs / 1e3).toFixed(1) + "k";
        return (n < 0 ? "-$" : "$") + abs.toFixed(0);
      }

      function regimePillHtml(regime) {
        const r = String(regime || "N/D");
        let cls = "policy";
        if (r === "EXPANSION_RISK_ON") cls = "open";
        else if (r === "CRISIS_RISK_OFF") cls = "danger";
        else if (r === "RATE_SHOCK" || r === "LATE_CYCLE_CAUTION") cls = "closed";
        return '<span class="pill ' + cls + '"><span class="dot"></span>' + esc(r) + '</span>';
      }

      function renderGexSvg(snap) {
        const gamma = (snap && snap.gamma) || {};
        const strikes = gamma.top_strikes || [];
        if (gamma.source === "unavailable" || !strikes.length) {
          return emptySvg(
            "Gammas GEX no disponibles para " + esc((snap && snap.symbol) || "") +
            " (source=" + esc(gamma.source || "unavailable") + "; ejecuta quantbot quant-intel sin --no-options)",
            220
          );
        }

        const w = 780, h = 270, pl = 66, pr = 22, pt = 38, pb = 38;
        const pw = w - pl - pr, ph = h - pt - pb;
        const spot = Number(snap.spot || gamma.spot || 0);

        const xVals = strikes.map(s => Number(s.strike)).filter(v => isFinite(v) && v > 0);
        [spot, gamma.call_wall, gamma.put_wall, gamma.gamma_flip].forEach(v => {
          if (v != null && isFinite(Number(v)) && Number(v) > 0) xVals.push(Number(v));
        });
        if (!xVals.length) return emptySvg("Sin strikes válidos para graficar GEX", 220);

        let xMin = Math.min.apply(null, xVals);
        let xMax = Math.max.apply(null, xVals);
        const rawSpan = Math.max(1, xMax - xMin);
        xMin -= rawSpan * 0.05;
        xMax += rawSpan * 0.05;
        const xSpan = Math.max(1e-6, xMax - xMin);
        const xPx = v => pl + ((v - xMin) / xSpan) * pw;

        const sortedStrikes = strikes.map(s => Number(s.strike)).sort((a, b) => a - b);
        let minStep = rawSpan / Math.max(8, sortedStrikes.length);
        for (let i = 1; i < sortedStrikes.length; i++) {
          const d = sortedStrikes[i] - sortedStrikes[i - 1];
          if (d > 0 && d < minStep) minStep = d;
        }
        const bw = Math.max(6, Math.min(26, (minStep / xSpan) * pw * 0.65));

        let yAbsMax = 1;
        strikes.forEach(s => {
          const cg = Math.abs(Number(s.call_gex_usd || 0));
          const pg = Math.abs(Number(s.put_gex_usd || 0));
          if (cg > yAbsMax) yAbsMax = cg;
          if (pg > yAbsMax) yAbsMax = pg;
        });
        yAbsMax *= 1.15;
        const yMin = -yAbsMax, yMax = yAbsMax;
        const yPx = v => pt + ph - ((v - yMin) / (yMax - yMin)) * ph;
        const yZero = yPx(0);

        const out = ['<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        out.push('<defs><linearGradient id="grad-gex-call" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#34d399" stop-opacity="0.95"/><stop offset="100%" stop-color="#34d399" stop-opacity="0.45"/></linearGradient><linearGradient id="grad-gex-put" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f87171" stop-opacity="0.45"/><stop offset="100%" stop-color="#f87171" stop-opacity="0.95"/></linearGradient></defs>');
        [-1, -0.5, 0, 0.5, 1].forEach(frac => {
          const yv = yAbsMax * frac;
          const yp = yPx(yv);
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="' + (frac === 0 ? "rgba(255,255,255,0.28)" : "rgba(255,255,255,0.06)") + '"' + (frac === 0 ? ' stroke-width="1.2"' : '') + '/>');
          const lbl = frac === 0 ? "$0" : fmtCompactUsd(yv);
          out.push('<text x="' + (pl - 9) + '" y="' + (yp + 3.5).toFixed(1) + '" text-anchor="end" fill="#7c8596" font-size="10" font-family="monospace">' + esc(lbl) + '</text>');
        });

        const labelStep = Math.max(1, Math.ceil(strikes.length / 9));
        strikes.forEach((b, idx) => {
          const k = Number(b.strike);
          const cx = xPx(k);
          const callG = Math.max(0, Number(b.call_gex_usd || 0));
          const putG = -Math.abs(Number(b.put_gex_usd || 0));
          if (callG > 0) {
            const topY = yPx(callG);
            out.push('<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + topY.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, yZero - topY).toFixed(1) + '" rx="2.5" fill="url(#grad-gex-call)"><title>Strike $' + k.toFixed(0) + ' · Call GEX: ' + esc(fmtCompactUsd(callG)) + '</title></rect>');
          }
          if (putG < 0) {
            const botY = yPx(putG);
            out.push('<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + yZero.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, botY - yZero).toFixed(1) + '" rx="2.5" fill="url(#grad-gex-put)"><title>Strike $' + k.toFixed(0) + ' · Put GEX: ' + esc(fmtCompactUsd(putG)) + '</title></rect>');
          }
          if (idx % labelStep === 0 || idx === strikes.length - 1) {
            out.push('<text x="' + cx.toFixed(1) + '" y="' + (h - 10) + '" text-anchor="middle" fill="#7c8596" font-size="10" font-family="monospace">$' + k.toFixed(0) + '</text>');
          }
        });

        const markers = [
          { val: spot, lbl: "Spot $" + spot.toFixed(1), col: "#2dd4bf", bg: "rgba(45,212,191,0.16)", dash: "", yOff: 15 },
          { val: gamma.call_wall, lbl: "CW $" + Number(gamma.call_wall || 0).toFixed(1), col: "#34d399", bg: "rgba(52,211,153,0.15)", dash: "4,3", yOff: 28 },
          { val: gamma.put_wall, lbl: "PW $" + Number(gamma.put_wall || 0).toFixed(1), col: "#f87171", bg: "rgba(248,113,113,0.15)", dash: "4,3", yOff: 28 },
          { val: gamma.gamma_flip, lbl: "Flip $" + Number(gamma.gamma_flip || 0).toFixed(1), col: "#fbbf24", bg: "rgba(251,191,36,0.16)", dash: "2,2", yOff: 41 }
        ];
        markers.forEach(m => {
          if (m.val == null || !isFinite(Number(m.val)) || Number(m.val) <= 0) return;
          const mx = xPx(Number(m.val));
          const dAttr = m.dash ? ' stroke-dasharray="' + m.dash + '"' : "";
          out.push('<line x1="' + mx.toFixed(1) + '" y1="' + pt + '" x2="' + mx.toFixed(1) + '" y2="' + (pt + ph) + '" stroke="' + m.col + '" stroke-width="1.6"' + dAttr + '/>');
          const pillW = Math.max(54, m.lbl.length * 5.8 + 10);
          let rx = mx - pillW / 2;
          if (rx + pillW > w - pr) rx = w - pr - pillW;
          if (rx < pl) rx = pl;
          out.push('<rect x="' + rx.toFixed(1) + '" y="' + (m.yOff - 9).toFixed(1) + '" width="' + pillW.toFixed(1) + '" height="13" rx="4" fill="' + m.bg + '" stroke="' + m.col + '" stroke-opacity="0.5"/>');
          out.push('<text x="' + (rx + pillW / 2).toFixed(1) + '" y="' + (m.yOff + 0.5).toFixed(1) + '" text-anchor="middle" fill="' + m.col + '" font-size="8.8" font-weight="700" font-family="monospace">' + esc(m.lbl) + '</text>');
        });

        out.push('<rect x="' + pl + '" y="4" width="10" height="8" rx="2" fill="#34d399"/><text x="' + (pl + 14) + '" y="11.5" fill="#c5cbd6" font-size="10">Call GEX (+)</text>');
        out.push('<rect x="' + (pl + 98) + '" y="4" width="10" height="8" rx="2" fill="#f87171"/><text x="' + (pl + 112) + '" y="11.5" fill="#c5cbd6" font-size="10">Put GEX (-)</text>');
        out.push('</svg>');
        return out.join("");
      }

      function kvRow(k, v, cls) {
        return '<div class="intel-kv"><span class="k">' + esc(k) + '</span><span class="v ' + (cls || "") + '">' + esc(v) + '</span></div>';
      }

      function renderIntelSelectedSymbol(intel) {
        const syms = (intel && intel.symbols) || {};
        const order = (intel && intel.radar_order) || Object.keys(syms);
        const sym = state.intelSymbol && syms[state.intelSymbol] ? state.intelSymbol : order[0];
        const hdr = document.getElementById("intel-sym-header");
        const badge = document.getElementById("intel-sym-badge");
        const chartEl = document.getElementById("intel-gex-chart");
        const numEl = document.getElementById("intel-numeric-cards");
        const sumEl = document.getElementById("intel-sym-summary");

        if (!sym || !syms[sym]) {
          hdr.textContent = "Panel Microestructura y Gammas (GEX)";
          badge.textContent = "Sin datos";
          chartEl.innerHTML = emptySvg("Ejecuta `quantbot quant-intel` para generar microestructura y GEX", 190);
          numEl.innerHTML = "";
          sumEl.style.display = "none";
          return;
        }

        const snap = syms[sym];
        const g = snap.gamma || {};
        const o = snap.orderflow || {};
        const st = snap.structure || {};

        hdr.textContent = sym + " · Spot " + fmtUsd(snap.spot) + " (" + (snap.date || "—") + ")";
        badge.innerHTML = 'Señal: <strong style="color:var(--accent)">' + esc(snap.combined_signal || "—") +
          '</strong> · Score: <strong class="' + clsSign(snap.combined_score) + '">' + fmtNum(snap.combined_score, 2) + '</strong>';

        chartEl.innerHTML = renderGexSvg(snap);

        const gRegimeLabel = g.gamma_regime === "NEGATIVE_GAMMA" ? "NEGATIVE" : "POSITIVE";
        const gRegimeCls = g.gamma_regime === "NEGATIVE_GAMMA" ? "neg" : "pos";
        const gCard = '<div class="intel-box"><h3>Gammas (Black-Scholes)</h3>' +
          kvRow("Net GEX ($)", g.source === "unavailable" ? "N/D" : fmtCompactUsd(g.net_gex_usd), clsSign(g.net_gex_usd)) +
          kvRow("Régimen Gamma", g.source === "unavailable" ? "N/D" : gRegimeLabel, g.source === "unavailable" ? "" : gRegimeCls) +
          kvRow("Call Wall", g.call_wall != null ? (fmtUsd(g.call_wall) + " (" + fmtPct(g.dist_to_call_wall_pct, 1) + ")") : "N/D") +
          kvRow("Put Wall", g.put_wall != null ? (fmtUsd(g.put_wall) + " (" + fmtPct(g.dist_to_put_wall_pct, 1) + ")") : "N/D") +
          kvRow("Gamma Flip", g.gamma_flip != null ? fmtUsd(g.gamma_flip) : "N/D") +
          kvRow("Ratio OI Call/Put", g.source === "unavailable" ? "N/D" : fmtNum(g.call_put_oi_ratio, 2)) +
          kvRow("Fuente / Venc.", (g.source || "unavailable") + " (" + (g.expirations_used || 0) + ")") +
          '</div>';

        const oCard = '<div class="intel-box"><h3>Orderflow</h3>' +
          kvRow("OFI 20d / 63d", fmtNum(o.ofi_20, 3) + " / " + fmtNum(o.ofi_63, 3), clsSign(o.ofi_20)) +
          kvRow("VPIN 20d", fmtNum(o.vpin_20, 3)) +
          kvRow("RVOL 5/60", fmtNum(o.rvol_5_60, 2) + "x") +
          kvRow("Absorción institucional", o.absorption_detected ? "SÍ (Activa)" : "No", o.absorption_detected ? "pos" : "") +
          kvRow("VWAP 5d (Dist %)", o.vwap_5d != null ? (fmtUsd(o.vwap_5d) + " (" + fmtPct(o.dist_to_vwap_pct, 2) + ")") : "N/D") +
          kvRow("CVD intradía", o.intraday_cvd_ratio != null ? fmtNum(o.intraday_cvd_ratio, 3) : "N/D", clsSign(o.intraday_cvd_ratio)) +
          kvRow("Estado Flujo", o.orderflow_label || "—", clsSign(o.orderflow_score)) +
          '</div>';

        const sCard = '<div class="intel-box"><h3>Pivotes y Estructura S/R</h3>' +
          kvRow("Pivot PP", fmtUsd(st.pivot_pp)) +
          kvRow("R1 / R2", fmtUsd(st.r1) + " / " + fmtUsd(st.r2)) +
          kvRow("S1 / S2", fmtUsd(st.s1) + " / " + fmtUsd(st.s2)) +
          kvRow("Camarilla H3 / L3", fmtUsd(st.cam_h3) + " / " + fmtUsd(st.cam_l3)) +
          kvRow("Volume Profile (VPOC)", fmtUsd(st.vpoc) + " (VAL " + fmtUsd(st.val) + " – VAH " + fmtUsd(st.vah) + ")") +
          kvRow("Soporte cercano", fmtUsd(st.nearest_support) + " (-" + fmtPct(st.dist_to_support_pct, 1) + " · " + fmtNum(st.dist_to_support_atr, 1) + " ATR)", "pos") +
          kvRow("Resistencia cercana", fmtUsd(st.nearest_resistance) + " (+" + fmtPct(st.dist_to_resistance_pct, 1) + " · " + fmtNum(st.dist_to_resistance_atr, 1) + " ATR)", "neg") +
          kvRow("Ratio R:R / Señal", fmtNum(st.risk_reward_ratio, 2) + "x · " + (st.structure_signal || "—")) +
          '</div>';

        numEl.innerHTML = gCard + oCard + sCard;
        if (snap.summary_es) {
          sumEl.textContent = snap.summary_es;
          sumEl.style.display = "block";
        } else {
          sumEl.style.display = "none";
        }
      }

      function renderIntel(data) {
        const intel = data.intel || {};
        const macroEl = document.getElementById("intel-macro-panel");
        const updEl = document.getElementById("intel-updated");
        const selEl = document.getElementById("intel-symbol-select");
        const radarBody = document.getElementById("tbl-intel-radar");

        if (!intel.exists) {
          updEl.textContent = "Sin quant_intel.json todavía";
          macroEl.innerHTML = '<div class="intel-summary">Ejecuta <code>python3 -m quantbot quant-intel</code> o <code>arena-run</code> para generar el análisis Macro, Gammas (GEX), Orderflow y Pivotes.</div>';
          selEl.innerHTML = '<option value="">— Sin acciones —</option>';
          radarBody.innerHTML = '<tr><td colspan="10" class="empty">Sin datos en reports/quant_intel.json</td></tr>';
          renderIntelSelectedSymbol(intel);
          return;
        }

        updEl.textContent = intel.generated_at
          ? ("Intel: " + String(intel.generated_at).slice(0, 19).replace("T", " "))
          : "Intel activo";

        const m = intel.macro || null;
        if (!m) {
          macroEl.innerHTML = '<div class="intel-summary">Sin bloque macro en quant_intel.json.</div>';
        } else {
          macroEl.innerHTML =
            '<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:10px;">' +
              '<div>' + regimePillHtml(m.regime) + ' <span class="subline" style="display:inline;margin-left:8px;">Fecha macro: ' + esc(m.date || "—") + '</span></div>' +
              '<span class="subline">Score Macro: <strong class="' + clsSign(m.macro_score) + '">' + fmtNum(m.macro_score, 2) + '</strong></span>' +
            '</div>' +
            '<div class="intel-macro-grid">' +
              '<div class="mini-kpi"><div class="lbl">VIX</div><div class="val">' + fmtNum(m.vix, 2) + '</div></div>' +
              '<div class="mini-kpi"><div class="lbl">Ratio VIX/VIX3M</div><div class="val">' + fmtNum(m.vix_term_ratio, 3) + '</div></div>' +
              '<div class="mini-kpi"><div class="lbl">Curva 10Y–3M</div><div class="val ' + clsSign(m.yield_curve_10y_3m) + '">' + fmtNum(m.yield_curve_10y_3m, 2) + '%</div></div>' +
              '<div class="mini-kpi"><div class="lbl">Cambio 10Y 63d</div><div class="val">' + fmtNum(m.tnx_change_63d_bps, 0) + ' bps</div></div>' +
              '<div class="mini-kpi"><div class="lbl">DXY (Tend 126d)</div><div class="val">' + fmtNum(m.dxy, 2) + ' <span style="font-size:0.75rem;color:var(--muted)">(' + fmtPct(m.dxy_trend_126d, 1) + ')</span></div></div>' +
              '<div class="mini-kpi"><div class="lbl">Cobre/Oro (126d)</div><div class="val ' + clsSign(m.copper_gold_trend_126d) + '">' + fmtPct(m.copper_gold_trend_126d, 1) + '</div></div>' +
              '<div class="mini-kpi"><div class="lbl">WTI Petróleo</div><div class="val">' + fmtUsd(m.wti_oil) + '</div></div>' +
              '<div class="mini-kpi"><div class="lbl">Mult. Riesgo</div><div class="val">' + fmtPct(m.risk_budget_mult, 0) + '</div></div>' +
            '</div>' +
            (m.summary_es ? ('<div class="intel-summary">' + esc(m.summary_es) + '</div>') : "");
        }

        const syms = intel.symbols || {};
        const order = (intel.radar_order && intel.radar_order.length) ? intel.radar_order : Object.keys(syms);
        if (!state.intelSymbol || !syms[state.intelSymbol]) {
          state.intelSymbol = order[0] || null;
        }

        if (!order.length) {
          selEl.innerHTML = '<option value="">— Sin acciones —</option>';
          radarBody.innerHTML = '<tr><td colspan="10" class="empty">Sin símbolos analizados</td></tr>';
        } else {
          selEl.innerHTML = order.map(sym => {
            const snap = syms[sym] || {};
            const selAttr = sym === state.intelSymbol ? " selected" : "";
            return '<option value="' + esc(sym) + '"' + selAttr + '>' + esc(sym) + ' · ' + fmtUsd(snap.spot) + ' (' + esc(snap.combined_signal || "NEUTRAL") + ')</option>';
          }).join("");

          radarBody.innerHTML = order.map(sym => {
            const snap = syms[sym] || {};
            const g = snap.gamma || {};
            const o = snap.orderflow || {};
            const st = snap.structure || {};
            const activeCls = sym === state.intelSymbol ? " intel-row-active" : "";
            const gTxt = g.source === "unavailable" ? "N/D" : (g.gamma_regime === "NEGATIVE_GAMMA" ? "NEGATIVE" : "POSITIVE");
            const gBadgeCls = g.source === "unavailable" ? "" : (g.gamma_regime === "NEGATIVE_GAMMA" ? "neg" : "pos");
            return '<tr class="intel-row-click' + activeCls + '" data-intel-sym="' + esc(sym) + '">' +
              '<td><strong>' + esc(sym) + '</strong></td>' +
              '<td><span class="arena-badge">' + esc(snap.combined_signal || st.structure_signal || "NEUTRAL") + '</span></td>' +
              '<td><span class="sem-badge ' + gBadgeCls + '">' + esc(gTxt) + '</span></td>' +
              '<td class="num">' + (g.call_wall != null ? fmtUsd(g.call_wall) : "N/D") + '</td>' +
              '<td class="num">' + (g.put_wall != null ? fmtUsd(g.put_wall) : "N/D") + '</td>' +
              '<td class="num">' + fmtUsd(st.vpoc) + '</td>' +
              '<td class="num pos">' + fmtUsd(st.nearest_support) + '</td>' +
              '<td class="num neg">' + fmtUsd(st.nearest_resistance) + '</td>' +
              '<td class="num ' + clsSign(o.ofi_20) + '">' + fmtNum(o.ofi_20, 3) + '</td>' +
              '<td class="num">' + fmtNum(st.risk_reward_ratio, 2) + 'x</td>' +
              '</tr>';
          }).join("");

          radarBody.querySelectorAll("tr[data-intel-sym]").forEach(row => {
            row.addEventListener("click", function () {
              state.intelSymbol = this.getAttribute("data-intel-sym");
              renderIntel(data);
            });
          });
        }

        renderIntelSelectedSymbol(intel);
      }

      function renderOverview(data) {
        state.payload = data;
        const mkt = data.market || {};
        const sys = data.system || {};
        const acct = data.account || {};
        const metrics = (data.backtest && data.backtest.metrics) || {};
        const base = metrics.base || {};
        const sp = metrics.benchmark_sp500 || {};

        const pill = document.getElementById("market-pill");
        pill.className = "pill " + (mkt.nyse_open ? "open" : "closed");
        pill.innerHTML = '<span class="dot"></span>' + (mkt.nyse_open ? "NYSE Abierto" : "NYSE Cerrado");
        document.getElementById("ny-time").textContent = "Hora NY: " + String(mkt.ny_time || "—").slice(0, 19).replace("T", " ");
        document.getElementById("last-sync").textContent = "Actualizado: " + new Date().toLocaleTimeString();

        const hbs = data.heartbeats || [];
        const hbEl = document.getElementById("heartbeat-info");
        if (hbs.length) {
          const h0 = hbs[0];
          hbEl.textContent = "Último heartbeat: " + String(h0.timestamp).slice(0, 19).replace("T", " ") + " (" + h0.status + ")";
        } else {
          hbEl.textContent = "Último heartbeat: sin registros";
        }

        const ips = sys.host_ips || [];
        document.getElementById("ip-badges").innerHTML = ips.map(ip => '<span class="pill ip">' + esc(ip) + ':8501</span>').join("");

        document.getElementById("hw-cpu").textContent = sys.cpu_model || "—";
        const tempEl = document.getElementById("hw-temp");
        if (sys.temp_max_c != null && isFinite(Number(sys.temp_max_c))) {
          const tc = Number(sys.temp_max_c);
          tempEl.textContent = tc + " °C";
          tempEl.style.color = tc >= 85 ? "var(--red)" : (tc >= 72 ? "var(--amber)" : "var(--green)");
        } else {
          tempEl.textContent = "N/D";
          tempEl.style.color = "";
        }
        document.getElementById("hw-sys-ram").textContent = fmtNum(sys.ram_used_mb, 0) + " / " + fmtNum(sys.ram_total_mb, 0) + " MB";
        const ramBar = document.getElementById("hw-ram-bar");
        if (ramBar) {
          const rTot = Number(sys.ram_total_mb || 0);
          const rUsed = Number(sys.ram_used_mb || 0);
          const rPct = rTot > 0 ? Math.max(0, Math.min(100, (rUsed / rTot) * 100)) : 0;
          ramBar.style.width = rPct.toFixed(1) + "%";
        }
        document.getElementById("hw-proc-ram").textContent = fmtNum(sys.process_ram_mb, 1) + " MB";
        document.getElementById("hw-load").textContent = fmtNum(sys.load_1m, 2);
        document.getElementById("hw-uptime").textContent = fmtUptime(sys.uptime_seconds);
        document.getElementById("hw-universe").textContent = (mkt.universe_count || 55) + " acciones (0 ETFs)";

        document.getElementById("kpi-equity").textContent = fmtUsd(acct.equity);
        document.getElementById("kpi-pos-count").textContent = (acct.positions_count || 0) + " posiciones abiertas";

        const retEl = document.getElementById("kpi-return");
        retEl.textContent = fmtPct(acct.paper_return_pct, 2);
        retEl.className = "hero-ret-pill " + clsSign(acct.paper_return_pct);
        document.getElementById("kpi-init-cap").textContent = "Base " + fmtUsd(acct.initial_capital);

        document.getElementById("kpi-cash").textContent = fmtUsd(acct.cash);
        document.getElementById("kpi-last-reb").textContent = "Últ. reb. " + (acct.last_rebalance_date || "—");

        document.getElementById("kpi-exposure").textContent = fmtPct(acct.gross_exposure, 1);
        document.getElementById("kpi-pos-val").textContent = fmtUsd(acct.positions_value);
        const allocBar = document.getElementById("alloc-bar-invested");
        if (allocBar) {
          const expPct = Math.max(0, Math.min(100, Number(acct.gross_exposure || 0) * 100));
          allocBar.style.width = expPct.toFixed(1) + "%";
        }

        const ddEl = document.getElementById("kpi-dd");
        ddEl.textContent = fmtPct(acct.drawdown_pct, 2);
        ddEl.className = "kpi-val " + (acct.drawdown_pct < -0.001 ? "neg" : "");
        document.getElementById("kpi-peak-eq").textContent = "Pico " + fmtUsd(acct.peak_equity);

        const btCagrEl = document.getElementById("kpi-bt-cagr");
        btCagrEl.textContent = fmtPct(base.cagr, 2);
        btCagrEl.className = "kpi-val " + clsSign(base.cagr);
        document.getElementById("kpi-bt-comp").textContent = "S&P 500 " + fmtPct(sp.cagr, 2) + " · Obj 10%";

        document.getElementById("kpi-bt-sharpe").textContent = fmtNum(base.sharpe, 2);
        document.getElementById("kpi-bt-calmar").textContent = "Calmar " + fmtNum(base.calmar, 2);

        const mddEl = document.getElementById("kpi-bt-mdd");
        mddEl.textContent = fmtPct(base.max_drawdown, 2);
        mddEl.className = "kpi-val neg";
        document.getElementById("kpi-bt-win").textContent = "Win rate " + fmtPct(base.win_rate, 1);

        renderArena(data);
        renderIntel(data);
        renderEquityChart(data);
        renderDrawdownChart(data);
        renderAnnualChart(data);
        renderLearning(data);
        renderTables(data);
      }

      async function fetchOverview() {
        const errEl = document.getElementById("err-banner");
        try {
          const resp = await fetch(withToken("/api/overview"), { cache: "no-store" });
          if (!resp.ok) {
            throw new Error("HTTP " + resp.status + " al consultar /api/overview");
          }
          const data = await resp.json();
          errEl.style.display = "none";
          renderOverview(data);
        } catch (err) {
          errEl.textContent = "Error actualizando panel: " + (err && err.message ? err.message : String(err));
          errEl.style.display = "block";
        }
      }

      document.getElementById("btn-refresh").addEventListener("click", fetchOverview);
      document.getElementById("btn-toggle").addEventListener("click", function () {
        state.paused = !state.paused;
        this.textContent = state.paused ? "Reanudar" : "Pausar (15s)";
        this.classList.toggle("active", state.paused);
      });
      document.getElementById("tab-bt").addEventListener("click", function () {
        state.eqMode = "backtest";
        this.classList.add("active");
        document.getElementById("tab-live").classList.remove("active");
        if (state.payload) renderEquityChart(state.payload);
      });
      document.getElementById("tab-live").addEventListener("click", function () {
        state.eqMode = "live";
        this.classList.add("active");
        document.getElementById("tab-bt").classList.remove("active");
        if (state.payload) renderEquityChart(state.payload);
      });
      document.getElementById("intel-symbol-select").addEventListener("change", function () {
        state.intelSymbol = this.value || null;
        if (state.payload) renderIntel(state.payload);
      });

      const callsLink = document.getElementById("link-calls");
      if (callsLink && tokenParam) {
        callsLink.href = withToken("/calls");
      }
      const learnLink = document.getElementById("link-learn");
      if (learnLink && tokenParam) {
        learnLink.href = withToken("/learn");
      }

      fetchOverview();
      state.timerId = setInterval(function () {
        if (!state.paused) fetchOverview();
      }, 15000);
    })();
  </script>
</body>
</html>
"""


class _QuantBotHTTPServer(ThreadingHTTPServer):
    """Threaded read-only HTTP server holding QuantBot runtime configuration."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        config: StrategyConfig,
        token: str,
        start_monotonic: float,
    ) -> None:
        self.config = config
        self.token = token
        self.start_monotonic = start_monotonic
        super().__init__(server_address, RequestHandlerClass)


class _QuantBotRequestHandler(BaseHTTPRequestHandler):
    """Strictly GET-only HTTP request handler for the QuantBot LAN monitoring panel."""

    server: _QuantBotHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        headers = {"Cache-Control": "no-store"}
        if extra_headers:
            headers.update(extra_headers)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", encoded, headers)

    def _is_authorized(self, query_params: dict[str, list[str]]) -> bool:
        expected = self.server.token
        if not expected:
            return True

        query_tokens = query_params.get("token", [])
        if query_tokens and hmac.compare_digest(query_tokens[0], expected):
            return True

        auth_header = self.headers.get("Authorization", "")
        if auth_header[:7].lower() == "bearer ":
            bearer = auth_header[7:].strip()
            if bearer and hmac.compare_digest(bearer, expected):
                return True

        return False

    def _reject_method(self) -> None:
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "Method Not Allowed", "status": 405},
            extra_headers={"Allow": "GET"},
        )

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query_params = parse_qs(parsed.query, keep_blank_values=False)

        if not self._is_authorized(query_params):
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "Unauthorized", "status": 401},
            )
            return

        if parsed.path in ("/", "/index.html"):
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                _DASHBOARD_HTML.encode("utf-8"),
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        if parsed.path in ("/calls", "/calls/"):
            payload = _build_calls_response_payload(self.server.config)
            rendered = render_calls_html(payload)
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                rendered.encode("utf-8"),
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        if parsed.path == "/api/calls":
            self._send_json(
                HTTPStatus.OK,
                _build_calls_response_payload(self.server.config),
            )
            return

        if parsed.path in ("/learn", "/learn/"):
            payload = _build_learn_response_payload(self.server.config)
            rendered = render_learn_html(payload)
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                rendered.encode("utf-8"),
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        if parsed.path == "/api/learn":
            self._send_json(
                HTTPStatus.OK,
                _build_learn_response_payload(self.server.config),
            )
            return

        if parsed.path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                build_health_payload(self.server.config, self.server.start_monotonic),
            )
            return

        if parsed.path == "/api/overview":
            self._send_json(
                HTTPStatus.OK,
                build_overview_payload(self.server.config, self.server.start_monotonic),
            )
            return

        if parsed.path == "/api/arena":
            self._send_json(
                HTTPStatus.OK,
                _read_arena_data(self.server.config),
            )
            return

        if parsed.path == "/api/intel":
            self._send_json(
                HTTPStatus.OK,
                _read_quant_intel(self.server.config),
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found", "status": 404})

    def do_POST(self) -> None:
        self._reject_method()

    def do_PUT(self) -> None:
        self._reject_method()

    def do_DELETE(self) -> None:
        self._reject_method()

    def do_PATCH(self) -> None:
        self._reject_method()

    def do_OPTIONS(self) -> None:
        self._reject_method()

    def do_HEAD(self) -> None:
        self._reject_method()


def create_web_server(
    config: StrategyConfig,
    host: str = "0.0.0.0",
    port: int = 8501,
    token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a configured read-only ThreadingHTTPServer for the QuantBot web panel."""
    raw_token = os.environ.get("QUANTBOT_WEB_TOKEN", "") if token is None else token
    effective_token = raw_token.strip()
    return _QuantBotHTTPServer(
        (host, int(port)),
        _QuantBotRequestHandler,
        config=config,
        token=effective_token,
        start_monotonic=time.monotonic(),
    )


def serve_web_panel(
    config: StrategyConfig,
    host: str = "0.0.0.0",
    port: int = 8501,
    token: str | None = None,
) -> None:
    """Start the QuantBot LAN web panel and handle SIGINT/SIGTERM gracefully."""
    server = create_web_server(config=config, host=host, port=port, token=token)
    bound_host, bound_port = server.server_address[:2]

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    logger.info("QuantBot web panel listening on http://%s:%s", bound_host, bound_port)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if prev_sigterm is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)
