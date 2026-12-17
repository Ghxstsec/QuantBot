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
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from quantbot.broker import get_process_ram_mb
from quantbot.calendar_us import is_market_open, ny_now
from quantbot.config import TARGET_HURDLE_CAGR, UNIVERSE_STOCKS, StrategyConfig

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
    if not metrics_path.is_file():
        return False, {
            "exists": False,
            "generated_at": None,
            "metrics": {},
            "curves": {},
            "learning_summary": {},
        }

    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, {
            "exists": False,
            "generated_at": None,
            "metrics": {},
            "curves": {},
            "learning_summary": {},
        }

    raw_curves = raw.get("curves", {}) if isinstance(raw, dict) else {}
    downsampled_curves = {
        str(k): _downsample_curve(v)
        for k, v in raw_curves.items()
        if isinstance(v, dict)
    }
    raw_learning = raw.get("learning_summary", {}) if isinstance(raw, dict) else {}
    return True, {
        "exists": True,
        "generated_at": raw.get("generated_at"),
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


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantBot · Panel LAN en Vivo</title>
  <style>
    :root {
      --bg: #0b101b;
      --surface: #121a2b;
      --surface-2: #182238;
      --border: #25334f;
      --text: #e6edf7;
      --muted: #8fa3c4;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 18px;
      background: radial-gradient(circle at top right, #142038 0%, var(--bg) 55%);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.45;
    }
    .container { max-width: 1440px; margin: 0 auto; }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 20px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      margin-bottom: 12px;
    }
    .brand { display: flex; flex-direction: column; gap: 4px; }
    .brand h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.01em; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .subline { color: var(--muted); font-size: 0.85rem; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
    }
    .pill.open { border-color: rgba(34,197,94,0.45); color: #86efac; background: rgba(34,197,94,0.12); }
    .pill.closed { border-color: rgba(245,158,11,0.4); color: #fcd34d; background: rgba(245,158,11,0.1); }
    .pill.policy { border-color: rgba(56,189,248,0.4); color: #7dd3fc; background: rgba(56,189,248,0.1); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; display: inline-block; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    button {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); color: #fff; }
    button.active { background: rgba(56,189,248,0.16); border-color: var(--accent); color: #bae6fd; }
    .hw-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      justify-content: space-between;
      padding: 10px 16px;
      background: rgba(18, 26, 43, 0.85);
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 14px;
    }
    .hw-items { display: flex; flex-wrap: wrap; gap: 16px; }
    .hw-item strong { color: var(--text); font-family: var(--mono); font-weight: 600; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px 15px;
    }
    .kpi-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.35rem; font-weight: 700; font-family: var(--mono); margin-top: 4px; }
    .kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 3px; font-family: var(--mono); }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .warn { color: var(--amber); }
    .charts-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }
    @media (min-width: 1080px) {
      .charts-two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
      margin-bottom: 14px;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
    }
    .card-title { margin: 0; font-size: 1rem; font-weight: 600; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td {
      padding: 8px 10px;
      text-align: left;
      border-bottom: 1px solid rgba(37, 51, 79, 0.7);
      white-space: nowrap;
    }
    th {
      color: var(--muted);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-weight: 600;
    }
    td.num, th.num { text-align: right; font-family: var(--mono); }
    td.wrap { white-space: normal; min-width: 240px; max-width: 520px; }
    .two-col { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 1120px) {
      .two-col { grid-template-columns: 1fr 1fr; }
    }
    .empty { color: var(--muted); font-size: 0.86rem; padding: 14px 4px; }
    .err-banner {
      display: none;
      padding: 10px 14px;
      border-radius: 8px;
      background: rgba(239,68,68,0.14);
      border: 1px solid rgba(239,68,68,0.45);
      color: #fecaca;
      margin-bottom: 12px;
      font-size: 0.86rem;
    }
    .learn-grid { display: grid; grid-template-columns: 1fr; gap: 16px; }
    @media (min-width: 1024px) {
      .learn-grid { grid-template-columns: 1fr 1.35fr; }
    }
    .weight-item { margin-bottom: 11px; }
    .weight-head { display: flex; justify-content: space-between; font-size: 0.84rem; margin-bottom: 4px; }
    .weight-head .vals { font-family: var(--mono); font-size: 0.82rem; }
    .bar-track {
      position: relative;
      height: 10px;
      background: var(--surface-2);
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
      opacity: 0.9;
    }
    .learn-kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .mini-kpi {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .mini-kpi .lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .mini-kpi .val { font-size: 1.15rem; font-weight: 700; font-family: var(--mono); margin-top: 3px; }
    .chips-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 10px; }
    .chip-loss {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-family: var(--mono);
      background: rgba(239,68,68,0.14);
      border: 1px solid rgba(239,68,68,0.45);
      color: #fca5a5;
    }
  </style>
</head>
<body>
  <div class="container">
    <div id="err-banner" class="err-banner"></div>
    <header>
      <div class="brand">
        <h1>
          <span>QuantBot</span>
          <span id="market-pill" class="pill closed"><span class="dot"></span>NYSE —</span>
          <span class="pill policy">0% ETFs · 100% Acciones US</span>
        </h1>
        <div class="subline">
          <span id="ny-time">Hora NY: —</span>
          <span>·</span>
          <span id="heartbeat-info">Último heartbeat: —</span>
          <span>·</span>
          <span id="last-sync">Actualizado: —</span>
        </div>
      </div>
      <div class="badges" id="ip-badges"></div>
      <div class="controls">
        <button id="btn-toggle" type="button">Pausar auto-refresh (15s)</button>
        <button id="btn-refresh" type="button">Actualizar ahora</button>
      </div>
    </header>

    <div class="hw-strip">
      <div class="hw-items">
        <span class="hw-item">CPU: <strong id="hw-cpu">—</strong></span>
        <span class="hw-item">Temp Máx: <strong id="hw-temp">—</strong></span>
        <span class="hw-item">RAM Sistema: <strong id="hw-sys-ram">—</strong></span>
        <span class="hw-item">RAM Panel: <strong id="hw-proc-ram">—</strong></span>
        <span class="hw-item">Load 1m: <strong id="hw-load">—</strong></span>
        <span class="hw-item">Uptime: <strong id="hw-uptime">—</strong></span>
      </div>
      <div class="hw-item">Universo: <strong id="hw-universe">55 acciones</strong></div>
    </div>

    <section class="kpi-grid" id="kpi-grid">
      <div class="kpi"><div class="kpi-label">Equity Paper</div><div class="kpi-val" id="kpi-equity">—</div><div class="kpi-sub" id="kpi-pos-count">—</div></div>
      <div class="kpi"><div class="kpi-label">Rentabilidad Paper</div><div class="kpi-val" id="kpi-return">—</div><div class="kpi-sub" id="kpi-init-cap">—</div></div>
      <div class="kpi"><div class="kpi-label">Efectivo Libre</div><div class="kpi-val" id="kpi-cash">—</div><div class="kpi-sub" id="kpi-last-reb">—</div></div>
      <div class="kpi"><div class="kpi-label">Exposición Bruta</div><div class="kpi-val" id="kpi-exposure">—</div><div class="kpi-sub" id="kpi-pos-val">—</div></div>
      <div class="kpi"><div class="kpi-label">Drawdown Actual</div><div class="kpi-val" id="kpi-dd">—</div><div class="kpi-sub" id="kpi-peak-eq">—</div></div>
      <div class="kpi"><div class="kpi-label">CAGR Backtest Base</div><div class="kpi-val" id="kpi-bt-cagr">—</div><div class="kpi-sub" id="kpi-bt-comp">vs S&amp;P 500 — · Obj 10%</div></div>
      <div class="kpi"><div class="kpi-label">Sharpe (Base)</div><div class="kpi-val" id="kpi-bt-sharpe">—</div><div class="kpi-sub" id="kpi-bt-calmar">—</div></div>
      <div class="kpi"><div class="kpi-label">Max Drawdown (Base)</div><div class="kpi-val" id="kpi-bt-mdd">—</div><div class="kpi-sub" id="kpi-bt-win">—</div></div>
    </section>

    <section class="charts-grid">
      <div class="card">
        <div class="card-head">
          <h2 class="card-title" id="eq-chart-title">Crecimiento de Capital (Backtest Base vs S&amp;P 500 vs Objetivo 10% vs Stress -2.5%)</h2>
          <div class="controls">
            <button id="tab-bt" class="active" type="button">Backtest Base</button>
            <button id="tab-live" type="button">Curva Paper Live</button>
          </div>
        </div>
        <div id="chart-equity"></div>
      </div>

      <div class="charts-two">
        <div class="card">
          <div class="card-head"><h2 class="card-title">Curva Drawdown (%) · Estrategia vs S&amp;P 500</h2></div>
          <div id="chart-drawdown"></div>
        </div>
        <div class="card">
          <div class="card-head"><h2 class="card-title">Rentabilidad Anual (2018–2026) · Estrategia vs S&amp;P 500 (+10%)</h2></div>
          <div id="chart-annual"></div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2 class="card-title">Posiciones Abiertas Paper Trading</h2>
        <span class="subline" id="positions-summary">0 posiciones activas</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ticker</th><th>Sector</th><th class="num">Acciones</th>
              <th class="num">Precio Entrada</th><th class="num">Precio Actual</th>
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
        <h2 class="card-title">Motor de Aprendizaje y Automejora (Medio/Largo Plazo)</h2>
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
              <div class="lbl">Stop Dinámico (%)</div>
              <div class="val" id="learn-stop">—</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Whipsaws evitados vs Caídas frenadas</div>
              <div class="val" id="learn-whipsaw">—</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Post-mortems analizados</div>
              <div class="val" id="learn-total">—</div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Fecha</th><th>Símbolo</th><th>Categoría</th><th class="num">Retorno post-21d</th><th>Lección</th>
                </tr>
              </thead>
              <tbody id="tbl-postmortems"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head"><h2 class="card-title">Resultados Backtest, Walk-Forward y Stress Tests</h2></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Escenario</th><th>Periodo</th><th class="num">CAGR</th>
              <th class="num">Retorno Total</th><th class="num">Vol. Anual</th>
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
        <div class="card-head"><h2 class="card-title">Últimas Órdenes Ejecutadas (Fills)</h2></div>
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
        <div class="card-head"><h2 class="card-title">Alertas RSS de Noticias</h2></div>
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
        timerId: null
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
          '<text x="360" y="' + (h / 2) + '" text-anchor="middle" fill="#8fa3c4" font-size="13">' + esc(msg) + '</text></svg>';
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
            host.innerHTML = emptySvg("Sin puntos en equity_history todavía (ejecuta daemon o run-once)", 250);
            return;
          }
          const dates = hist.map(p => String(p.timestamp).slice(0, 16).replace("T", " "));
          const eq = hist.map(p => Number(p.equity));
          drawLineSvg(host, dates, [{ label: "Equity Paper ($)", vals: eq, color: "#38bdf8", dash: "" }], true);
          return;
        }

        titleEl.textContent = "Crecimiento de " + capStr + " (Backtest Base vs S&P 500 vs Objetivo 10% vs Stress -2.5%)";
        const curves = (data.backtest && data.backtest.curves) || {};
        const base = curves.base || {};
        const dates = base.dates || [];
        if (!dates.length || !(base.equity || []).length) {
          host.innerHTML = emptySvg("Ejecuta backtest para generar curvas históricas de " + capStr, 250);
          return;
        }
        const series = [
          { label: "Estrategia Base", vals: base.equity || [], color: "#38bdf8", dash: "" },
          { label: "S&P 500", vals: (curves.benchmark_sp500 && curves.benchmark_sp500.equity) || [], color: "#94a3b8", dash: "" },
          { label: "Objetivo 10%", vals: (curves.hurdle_10pct && curves.hurdle_10pct.equity) || [], color: "#f59e0b", dash: "5,4" },
          { label: "Stress -2.5%", vals: (curves.stress_survivorship && curves.stress_survivorship.equity) || [], color: "#c084fc", dash: "4,4" }
        ].filter(s => s.vals.length > 0);
        drawLineSvg(host, dates, series, false);
      }

      function drawLineSvg(host, dates, series, isLive) {
        const w = 740, h = 250, pl = 66, pr = 18, pt = 28, pb = 32;
        const pw = w - pl - pr, ph = h - pt - pb;
        const all = [];
        series.forEach(s => s.vals.forEach(v => { if (isFinite(v)) all.push(v); }));
        if (!all.length) { host.innerHTML = emptySvg("Sin datos numéricos", h); return; }
        let ymin = Math.min.apply(null, all) * 0.96;
        let ymax = Math.max.apply(null, all) * 1.04;
        if (ymax <= ymin) ymax = ymin + 1000;

        let out = ['<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        for (let step = 0; step < 5; step++) {
          const frac = step / 4;
          const yv = ymin + (ymax - ymin) * frac;
          const yp = pt + ph - frac * ph;
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="#25334f" stroke-dasharray="3,3"/>');
          const lbl = ymax < 20000
            ? ("$" + Math.round(yv).toLocaleString("en-US"))
            : (isLive ? ("$" + (yv / 1000).toFixed(1) + "k") : ("$" + Math.round(yv / 1000) + "k"));
          out.push('<text x="' + (pl - 8) + '" y="' + (yp + 4).toFixed(1) + '" text-anchor="end" fill="#8fa3c4" font-size="10" font-family="monospace">' + lbl + '</text>');
        }
        const n = dates.length;
        if (n >= 1) {
          const idxs = n === 1 ? [0] : [0, Math.floor(n / 2), n - 1];
          idxs.forEach((idx, k) => {
            const anchor = k === 0 ? "start" : (k === idxs.length - 1 ? "end" : "middle");
            const xp = pl + (pw * idx) / Math.max(1, n - 1);
            out.push('<text x="' + xp.toFixed(1) + '" y="' + (h - 9) + '" text-anchor="' + anchor + '" fill="#8fa3c4" font-size="10" font-family="monospace">' + esc(dates[idx].slice(0, 16)) + '</text>');
          });
        }
        series.forEach(s => {
          const len = Math.min(n, s.vals.length);
          const pts = polylinePoints(s.vals.slice(0, len), pl, pt, pw, ph, ymin, ymax);
          if (pts) {
            const dAttr = s.dash ? ' stroke-dasharray="' + s.dash + '"' : "";
            out.push('<polyline fill="none" stroke="' + s.color + '" stroke-width="2.1"' + dAttr + ' points="' + pts + '"/>');
          }
        });
        let lx = pl;
        series.forEach(s => {
          out.push('<rect x="' + lx + '" y="9" width="12" height="3" fill="' + s.color + '"/>');
          out.push('<text x="' + (lx + 16) + '" y="14" fill="#e6edf7" font-size="10.5">' + esc(s.label) + '</text>');
          lx += Math.max(115, s.label.length * 6.5 + 34);
        });
        out.push("</svg>");
        host.innerHTML = out.join("");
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
          host.innerHTML = emptySvg("Sin serie de drawdown disponible", 220);
          return;
        }
        const w = 680, h = 220, pl = 52, pr = 16, pt = 26, pb = 30;
        const pw = w - pl - pr, ph = h - pt - pb;
        const minLen = bdd.length ? Math.min(dates.length, sdd.length, bdd.length) : Math.min(dates.length, sdd.length);
        const sSlice = sdd.slice(0, minLen);
        const bSlice = bdd.slice(0, minLen);
        const ymin = Math.min(-0.05, Math.min.apply(null, sSlice.concat(bSlice))) * 1.1;
        const ymax = 0.0;

        let out = ['<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        for (let step = 0; step < 4; step++) {
          const frac = step / 3;
          const yv = ymin + (ymax - ymin) * frac;
          const yp = pt + ph - frac * ph;
          out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="#25334f" stroke-dasharray="3,3"/>');
          out.push('<text x="' + (pl - 8) + '" y="' + (yp + 4).toFixed(1) + '" text-anchor="end" fill="#8fa3c4" font-size="10" font-family="monospace">' + (yv * 100).toFixed(0) + '%</text>');
        }
        [0, Math.floor(minLen / 2), minLen - 1].forEach((idx, k) => {
          const anchor = k === 0 ? "start" : (k === 2 ? "end" : "middle");
          const xp = pl + (pw * idx) / Math.max(1, minLen - 1);
          out.push('<text x="' + xp.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="' + anchor + '" fill="#8fa3c4" font-size="10" font-family="monospace">' + esc(dates[idx].slice(0, 10)) + '</text>');
        });
        if (bSlice.length) {
          out.push('<polyline fill="none" stroke="#94a3b8" stroke-width="1.7" points="' + polylinePoints(bSlice, pl, pt, pw, ph, ymin, ymax) + '"/>');
        }
        const sPts = polylinePoints(sSlice, pl, pt, pw, ph, ymin, ymax);
        out.push('<polygon fill="#ef4444" fill-opacity="0.16" points="' + pl + ',' + pt + ' ' + sPts + ' ' + (pl + pw).toFixed(1) + ',' + pt + '"/>');
        out.push('<polyline fill="none" stroke="#ef4444" stroke-width="2" points="' + sPts + '"/>');
        out.push('<rect x="' + pl + '" y="8" width="12" height="3" fill="#ef4444"/><text x="' + (pl + 16) + '" y="13" fill="#e6edf7" font-size="10.5">Estrategia DD</text>');
        if (bSlice.length) {
          out.push('<rect x="' + (pl + 115) + '" y="8" width="12" height="3" fill="#94a3b8"/><text x="' + (pl + 131) + '" y="13" fill="#e6edf7" font-size="10.5">S&amp;P 500 DD</text>');
        }
        out.push("</svg>");
        host.innerHTML = out.join("");
      }

      function renderAnnualChart(data) {
        const host = document.getElementById("chart-annual");
        const metrics = (data.backtest && data.backtest.metrics) || {};
        const sAnn = (metrics.base && metrics.base.annual_returns) || {};
        const bAnn = (metrics.benchmark_sp500 && metrics.benchmark_sp500.annual_returns) || {};
        const years = Array.from(new Set(Object.keys(sAnn).concat(Object.keys(bAnn)))).sort();
        if (!years.length) {
          host.innerHTML = emptySvg("Sin retornos anuales 2018–2026 disponibles", 220);
          return;
        }
        const vals = years.map(y => Number(sAnn[y] || 0)).concat(years.map(y => Number(bAnn[y] || 0))).concat([0.10, -0.10]);
        let ymin = Math.min.apply(null, vals) * 1.15;
        let ymax = Math.max.apply(null, vals) * 1.15;
        if (ymin > -0.05) ymin = -0.05;
        if (ymax < 0.15) ymax = 0.15;
        const span = ymax - ymin;

        const w = 680, h = 220, pl = 52, pr = 16, pt = 26, pb = 30;
        const pw = w - pl - pr, ph = h - pt - pb;
        const yPx = v => pt + ph - ((v - ymin) / span) * ph;

        let out = ['<svg viewBox="0 0 ' + w + ' ' + h + '" style="width:100%;height:' + h + 'px;display:block">'];
        [-0.20, 0.0, 0.10, 0.20, 0.40].forEach(tick => {
          if (tick >= ymin && tick <= ymax) {
            const yp = yPx(tick);
            out.push('<line x1="' + pl + '" y1="' + yp.toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yp.toFixed(1) + '" stroke="#25334f" stroke-dasharray="3,3"/>');
            out.push('<text x="' + (pl - 8) + '" y="' + (yp + 4).toFixed(1) + '" text-anchor="end" fill="#8fa3c4" font-size="10" font-family="monospace">' + Math.round(tick * 100) + '%</text>');
          }
        });
        out.push('<line x1="' + pl + '" y1="' + yPx(0).toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yPx(0).toFixed(1) + '" stroke="#64748b" stroke-width="1"/>');
        out.push('<line x1="' + pl + '" y1="' + yPx(0.10).toFixed(1) + '" x2="' + (w - pr) + '" y2="' + yPx(0.10).toFixed(1) + '" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="5,4"/>');

        const gw = pw / Math.max(1, years.length);
        const bw = Math.min(20, gw * 0.34);
        years.forEach((yr, i) => {
          const cx = pl + (i + 0.5) * gw;
          [{ off: -bw - 1.5, val: Number(sAnn[yr] || 0), col: "#38bdf8" }, { off: 1.5, val: Number(bAnn[yr] || 0), col: "#94a3b8" }].forEach(b => {
            const ty = yPx(Math.max(0, b.val));
            const by = yPx(Math.min(0, b.val));
            out.push('<rect x="' + (cx + b.off).toFixed(1) + '" y="' + ty.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, by - ty).toFixed(1) + '" rx="2" fill="' + b.col + '"/>');
          });
          out.push('<text x="' + cx.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="middle" fill="#8fa3c4" font-size="10" font-family="monospace">' + esc(yr) + '</text>');
        });
        out.push('<rect x="' + pl + '" y="8" width="10" height="10" rx="2" fill="#38bdf8"/><text x="' + (pl + 14) + '" y="16" fill="#e6edf7" font-size="10.5">Estrategia</text>');
        out.push('<rect x="' + (pl + 85) + '" y="8" width="10" height="10" rx="2" fill="#94a3b8"/><text x="' + (pl + 99) + '" y="16" fill="#e6edf7" font-size="10.5">S&amp;P 500</text>');
        out.push('<line x1="' + (pl + 165) + '" y1="13" x2="' + (pl + 183) + '" y2="13" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,3"/><text x="' + (pl + 188) + '" y="16" fill="#e6edf7" font-size="10.5">Objetivo 10%</text>');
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
            return '<tr>' +
              '<td><strong>' + esc(p.symbol) + '</strong></td>' +
              '<td>' + esc(p.sector) + '</td>' +
              '<td class="num">' + fmtNum(p.quantity, 4) + '</td>' +
              '<td class="num">' + fmtUsd(p.avg_cost) + '</td>' +
              '<td class="num">' + fmtUsd(p.last_price) + '</td>' +
              '<td class="num">' + fmtUsd(p.market_value) + '</td>' +
              '<td class="num">' + fmtPct(p.weight_pct, 1) + '</td>' +
              '<td class="num ' + c + '">' + fmtUsd(p.unrealized_pnl) + '</td>' +
              '<td class="num ' + c + '">' + fmtPct(p.unrealized_pnl_pct, 2) + '</td>' +
              '<td class="num">' + fmtUsd(p.peak_price) + '</td>' +
              '<td class="num">' + fmtUsd(p.stop_floor_est) + ' (' + fmtPct(p.dist_to_stop_pct, 1) + ')</td>' +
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
              '<td class="num">' + esc(m.total_trades) + '</td>' +
              '</tr>';
          }).join("");
        }

        const fillsBody = document.getElementById("tbl-fills");
        const fills = data.fills || [];
        if (!fills.length) {
          fillsBody.innerHTML = '<tr><td colspan="7" class="empty">Sin órdenes ejecutadas todavía</td></tr>';
        } else {
          fillsBody.innerHTML = fills.map(f => {
            const sideCls = f.side === "BUY" ? "pos" : "neg";
            return '<tr>' +
              '<td>' + esc(String(f.filled_at).slice(0, 19).replace("T", " ")) + '</td>' +
              '<td><strong>' + esc(f.symbol) + '</strong></td>' +
              '<td class="' + sideCls + '"><strong>' + esc(f.side) + '</strong></td>' +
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
            const flag = n.red_flag ? '<span class="neg">ROJA</span>' : '<span class="pos">OK</span>';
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
        document.getElementById("ip-badges").innerHTML = ips.map(ip => '<span class="pill">' + esc(ip) + ':8501</span>').join("");

        document.getElementById("hw-cpu").textContent = sys.cpu_model || "—";
        document.getElementById("hw-temp").textContent = sys.temp_max_c != null ? (sys.temp_max_c + " °C") : "N/D";
        document.getElementById("hw-sys-ram").textContent = fmtNum(sys.ram_used_mb, 0) + " / " + fmtNum(sys.ram_total_mb, 0) + " MB";
        document.getElementById("hw-proc-ram").textContent = fmtNum(sys.process_ram_mb, 1) + " MB";
        document.getElementById("hw-load").textContent = fmtNum(sys.load_1m, 2);
        document.getElementById("hw-uptime").textContent = fmtUptime(sys.uptime_seconds);
        document.getElementById("hw-universe").textContent = (mkt.universe_count || 55) + " acciones (0 ETFs)";

        document.getElementById("kpi-equity").textContent = fmtUsd(acct.equity);
        document.getElementById("kpi-pos-count").textContent = (acct.positions_count || 0) + " posiciones abiertas";

        const retEl = document.getElementById("kpi-return");
        retEl.textContent = fmtPct(acct.paper_return_pct, 2);
        retEl.className = "kpi-val " + clsSign(acct.paper_return_pct);
        document.getElementById("kpi-init-cap").textContent = "Capital base " + fmtUsd(acct.initial_capital);

        document.getElementById("kpi-cash").textContent = fmtUsd(acct.cash);
        document.getElementById("kpi-last-reb").textContent = "Últ. rebalanceo: " + (acct.last_rebalance_date || "—");

        document.getElementById("kpi-exposure").textContent = fmtPct(acct.gross_exposure, 1);
        document.getElementById("kpi-pos-val").textContent = "Invertido " + fmtUsd(acct.positions_value);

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
        this.textContent = state.paused ? "Reanudar auto-refresh" : "Pausar auto-refresh (15s)";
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
