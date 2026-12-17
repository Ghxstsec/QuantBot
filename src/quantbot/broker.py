"""Broker adapters for local SQLite paper trading and Alpaca paper trading."""

from __future__ import annotations

import json
import math
import os
try:
    import resource
except ImportError:  # Windows compatibility
    resource = None  # type: ignore[assignment]
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Iterable

import requests

from quantbot.config import SECTOR_MAP, StrategyConfig, assert_tradable_equity
from quantbot.models import (
    AccountSnapshot,
    Fill,
    LearnerState,
    LearningEvent,
    NewsRiskSummary,
    Order,
    Position,
    Quote,
    TradePostMortem,
)


def _utc_now_iso() -> str:
    """Return a high-resolution UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def get_process_ram_mb() -> float:
    """Read current resident set size (VmRSS) in MB from /proc/self/status."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    if resource is None:
        return 0.0
    usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(usage_kb) / 1024.0


class BrokerAdapter(ABC):
    """Abstract interface for paper/live equity broker adapters."""

    @abstractmethod
    def get_snapshot(self) -> AccountSnapshot:
        """Return the current account valuation snapshot."""

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Return open positions keyed by uppercase equity symbol."""

    @abstractmethod
    def submit_order(
        self,
        order: Order,
        daily_vol_bps: float = 150.0,
        instrument_type: str | None = "EQUITY",
    ) -> Fill:
        """Validate and submit an equity order, returning its Fill."""

    @abstractmethod
    def mark_to_market(self, quotes: dict[str, Quote]) -> AccountSnapshot:
        """Update position valuations from live quotes and return AccountSnapshot."""


class LocalPaperBroker(BrokerAdapter):
    """SQLite-backed local paper broker with realistic slippage, fees, and idempotency."""

    _SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS account_state (
        id INTEGER PRIMARY KEY,
        cash REAL NOT NULL,
        peak_equity REAL NOT NULL,
        last_rebalance_date TEXT,
        updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS positions (
        symbol TEXT PRIMARY KEY,
        sector TEXT NOT NULL,
        quantity REAL NOT NULL,
        avg_cost REAL NOT NULL,
        peak_price REAL NOT NULL,
        last_price REAL NOT NULL,
        entry_date TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS orders (
        client_order_id TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        quantity REAL NOT NULL,
        order_type TEXT NOT NULL,
        ref_price REAL NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS fills (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        client_order_id TEXT UNIQUE NOT NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        quantity REAL NOT NULL,
        fill_price REAL NOT NULL,
        slippage_bps REAL NOT NULL,
        fee REAL NOT NULL,
        filled_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS equity_history (
        timestamp TEXT PRIMARY KEY,
        cash REAL NOT NULL,
        equity REAL NOT NULL,
        gross_exposure REAL NOT NULL,
        positions_count INTEGER NOT NULL,
        drawdown_pct REAL NOT NULL,
        ram_mb REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS news_alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        symbol TEXT NOT NULL,
        score REAL NOT NULL,
        red_flag INTEGER NOT NULL,
        headline TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS heartbeats (
        timestamp TEXT PRIMARY KEY,
        market_open INTEGER NOT NULL,
        ram_mb REAL NOT NULL,
        status TEXT NOT NULL,
        note TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS learner_state (
        id INTEGER PRIMARY KEY,
        state_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS trade_postmortems (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trade_id TEXT UNIQUE NOT NULL,
        symbol TEXT NOT NULL,
        exit_date TEXT NOT NULL,
        exit_reason TEXT NOT NULL,
        pnl REAL NOT NULL,
        return_pct REAL NOT NULL,
        post_21d_return REAL,
        category TEXT NOT NULL,
        lesson TEXT NOT NULL,
        evaluated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS learning_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        event_type TEXT NOT NULL,
        summary TEXT NOT NULL,
        details_json TEXT NOT NULL
    );
    """

    def __init__(
        self,
        config: StrategyConfig,
        sector_map: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.sector_map = sector_map if sector_map is not None else SECTOR_MAP
        self.db_path = config.paper_db_path
        self.config.ensure_dirs()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        now_iso = _utc_now_iso()
        with self._connect() as conn:
            conn.executescript(self._SCHEMA_SQL)
            row = conn.execute("SELECT id FROM account_state WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO account_state (id, cash, peak_equity, last_rebalance_date, updated_at)
                    VALUES (1, ?, ?, NULL, ?)
                    """,
                    (self.config.initial_capital, self.config.initial_capital, now_iso),
                )

    def _build_snapshot_from_conn(self, conn: sqlite3.Connection) -> AccountSnapshot:
        acct = conn.execute("SELECT cash, peak_equity, updated_at FROM account_state WHERE id = 1").fetchone()
        pos_rows = conn.execute("SELECT quantity, last_price FROM positions").fetchall()
        cash = float(acct["cash"])
        peak_equity = float(acct["peak_equity"])
        positions_value = sum(float(r["quantity"]) * float(r["last_price"]) for r in pos_rows)
        equity = cash + positions_value
        peak_equity = max(peak_equity, equity)
        gross_exposure = (positions_value / equity) if equity > 0.0 else 0.0
        drawdown_pct = ((equity / peak_equity) - 1.0) if peak_equity > 0.0 else 0.0
        return AccountSnapshot(
            timestamp=_utc_now_iso(),
            cash=cash,
            equity=equity,
            gross_exposure=gross_exposure,
            positions_count=len(pos_rows),
            drawdown_pct=drawdown_pct,
            ram_mb=get_process_ram_mb(),
        )

    def get_snapshot(self) -> AccountSnapshot:
        with self._connect() as conn:
            return self._build_snapshot_from_conn(conn)

    def get_positions(self) -> dict[str, Position]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT symbol, sector, quantity, avg_cost, peak_price, last_price, entry_date
                FROM positions
                ORDER BY symbol ASC
                """
            ).fetchall()
        positions: dict[str, Position] = {}
        for r in rows:
            qty = float(r["quantity"])
            avg_cost = float(r["avg_cost"])
            last_price = float(r["last_price"])
            market_value = qty * last_price
            unrealized_pnl = (last_price - avg_cost) * qty
            positions[r["symbol"]] = Position(
                symbol=r["symbol"],
                sector=r["sector"],
                quantity=qty,
                avg_cost=avg_cost,
                peak_price=float(r["peak_price"]),
                last_price=last_price,
                market_value=market_value,
                unrealized_pnl=unrealized_pnl,
                entry_date=r["entry_date"],
            )
        return positions

    def submit_order(
        self,
        order: Order,
        daily_vol_bps: float = 150.0,
        instrument_type: str | None = "EQUITY",
    ) -> Fill:
        assert_tradable_equity(order.symbol, instrument_type)

        symbol = order.symbol.strip().upper()
        side = order.side.strip().upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported order side '{order.side}'. Expected BUY or SELL.")
        if order.ref_price <= 0.0 or not math.isfinite(order.ref_price):
            raise ValueError(f"Invalid ref_price={order.ref_price} for {symbol}.")
        if order.quantity <= 0.0 or not math.isfinite(order.quantity):
            raise ValueError(f"Invalid quantity={order.quantity} for {symbol}.")

        slip_bps = max(self.config.base_slippage_bps, 0.02 * max(0.0, float(daily_vol_bps)))
        if side == "BUY":
            fill_price = order.ref_price * (1.0 + slip_bps / 10_000.0)
        else:
            fill_price = order.ref_price * (1.0 - slip_bps / 10_000.0)

        now_iso = _utc_now_iso()
        entry_date = now_iso[:10]

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")

            existing_fill = conn.execute(
                """
                SELECT client_order_id, symbol, side, quantity, fill_price, slippage_bps, fee, filled_at
                FROM fills
                WHERE client_order_id = ?
                """,
                (order.client_order_id,),
            ).fetchone()
            if existing_fill is not None:
                conn.rollback()
                return Fill(
                    client_order_id=existing_fill["client_order_id"],
                    symbol=existing_fill["symbol"],
                    side=existing_fill["side"],
                    quantity=float(existing_fill["quantity"]),
                    fill_price=float(existing_fill["fill_price"]),
                    slippage_bps=float(existing_fill["slippage_bps"]),
                    fee=float(existing_fill["fee"]),
                    filled_at=existing_fill["filled_at"],
                )

            existing_order = conn.execute(
                "SELECT client_order_id FROM orders WHERE client_order_id = ?",
                (order.client_order_id,),
            ).fetchone()
            if existing_order is not None:
                conn.rollback()
                raise ValueError(
                    f"Order '{order.client_order_id}' already exists without a fill."
                )

            acct = conn.execute(
                "SELECT cash, peak_equity FROM account_state WHERE id = 1"
            ).fetchone()
            cash = float(acct["cash"])
            peak_equity = float(acct["peak_equity"])

            pos_row = conn.execute(
                """
                SELECT sector, quantity, avg_cost, peak_price, last_price, entry_date
                FROM positions
                WHERE symbol = ?
                """,
                (symbol,),
            ).fetchone()

            if side == "BUY":
                max_affordable = math.floor((cash / fill_price) * 1e6) / 1e6
                exec_qty = min(float(order.quantity), max_affordable)
                if exec_qty <= 1e-8:
                    conn.rollback()
                    raise ValueError(
                        f"Insufficient cash ({cash:.2f}) to BUY {symbol} at {fill_price:.4f}."
                    )
                fee = 0.0
                new_cash = cash - exec_qty * fill_price
                if pos_row is None:
                    sector = self.sector_map.get(symbol, "Unknown")
                    conn.execute(
                        """
                        INSERT INTO positions (symbol, sector, quantity, avg_cost, peak_price, last_price, entry_date)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (symbol, sector, exec_qty, fill_price, fill_price, fill_price, entry_date),
                    )
                else:
                    old_qty = float(pos_row["quantity"])
                    old_avg = float(pos_row["avg_cost"])
                    old_peak = float(pos_row["peak_price"])
                    new_qty = old_qty + exec_qty
                    new_avg = ((old_qty * old_avg) + (exec_qty * fill_price)) / new_qty
                    new_peak = max(old_peak, fill_price)
                    conn.execute(
                        """
                        UPDATE positions
                        SET quantity = ?, avg_cost = ?, peak_price = ?, last_price = ?
                        WHERE symbol = ?
                        """,
                        (new_qty, new_avg, new_peak, fill_price, symbol),
                    )
            else:
                if pos_row is None or float(pos_row["quantity"]) <= 1e-8:
                    conn.rollback()
                    raise ValueError(f"Cannot SELL {symbol}: no held position.")
                held_qty = float(pos_row["quantity"])
                exec_qty = min(float(order.quantity), held_qty)
                if exec_qty <= 1e-8:
                    conn.rollback()
                    raise ValueError(f"SELL quantity for {symbol} is <= 0.")
                fee = exec_qty * 0.000166 + exec_qty * fill_price * 0.0000278
                new_cash = cash + (exec_qty * fill_price) - fee
                rem_qty = held_qty - exec_qty
                if rem_qty <= 1e-8:
                    conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
                else:
                    new_peak = max(float(pos_row["peak_price"]), fill_price)
                    conn.execute(
                        """
                        UPDATE positions
                        SET quantity = ?, peak_price = ?, last_price = ?
                        WHERE symbol = ?
                        """,
                        (rem_qty, new_peak, fill_price, symbol),
                    )

            pos_rows = conn.execute("SELECT quantity, last_price FROM positions").fetchall()
            equity = new_cash + sum(float(r["quantity"]) * float(r["last_price"]) for r in pos_rows)
            peak_equity = max(peak_equity, equity)

            conn.execute(
                """
                UPDATE account_state
                SET cash = ?, peak_equity = ?, updated_at = ?
                WHERE id = 1
                """,
                (new_cash, peak_equity, now_iso),
            )
            conn.execute(
                """
                INSERT INTO orders (
                    client_order_id, symbol, side, quantity, order_type, ref_price, reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'FILLED', ?)
                """,
                (
                    order.client_order_id,
                    symbol,
                    side,
                    exec_qty,
                    order.order_type,
                    order.ref_price,
                    order.reason,
                    order.created_at or now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO fills (
                    client_order_id, symbol, side, quantity, fill_price, slippage_bps, fee, filled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.client_order_id,
                    symbol,
                    side,
                    exec_qty,
                    fill_price,
                    slip_bps,
                    fee,
                    now_iso,
                ),
            )
            conn.commit()
            return Fill(
                client_order_id=order.client_order_id,
                symbol=symbol,
                side=side,
                quantity=exec_qty,
                fill_price=fill_price,
                slippage_bps=slip_bps,
                fee=fee,
                filled_at=now_iso,
            )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def mark_to_market(self, quotes: dict[str, Quote]) -> AccountSnapshot:
        for sym, quote in quotes.items():
            assert_tradable_equity(quote.symbol or sym, quote.instrument_type)

        now_iso = _utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            pos_rows = conn.execute(
                "SELECT symbol, quantity, peak_price, last_price FROM positions"
            ).fetchall()
            for r in pos_rows:
                sym = r["symbol"]
                quote = quotes.get(sym)
                if quote is not None and quote.price > 0.0 and math.isfinite(quote.price):
                    new_peak = max(float(r["peak_price"]), float(quote.price))
                    conn.execute(
                        "UPDATE positions SET last_price = ?, peak_price = ? WHERE symbol = ?",
                        (float(quote.price), new_peak, sym),
                    )

            acct = conn.execute("SELECT cash, peak_equity FROM account_state WHERE id = 1").fetchone()
            cash = float(acct["cash"])
            peak_equity = float(acct["peak_equity"])
            updated_pos = conn.execute("SELECT quantity, last_price FROM positions").fetchall()
            positions_value = sum(float(r["quantity"]) * float(r["last_price"]) for r in updated_pos)
            equity = cash + positions_value
            peak_equity = max(peak_equity, equity)
            gross_exposure = (positions_value / equity) if equity > 0.0 else 0.0
            drawdown_pct = ((equity / peak_equity) - 1.0) if peak_equity > 0.0 else 0.0
            ram_mb = get_process_ram_mb()

            conn.execute(
                "UPDATE account_state SET peak_equity = ?, updated_at = ? WHERE id = 1",
                (peak_equity, now_iso),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO equity_history (
                    timestamp, cash, equity, gross_exposure, positions_count, drawdown_pct, ram_mb
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now_iso, cash, equity, gross_exposure, len(updated_pos), drawdown_pct, ram_mb),
            )
            conn.commit()
            return AccountSnapshot(
                timestamp=now_iso,
                cash=cash,
                equity=equity,
                gross_exposure=gross_exposure,
                positions_count=len(updated_pos),
                drawdown_pct=drawdown_pct,
                ram_mb=ram_mb,
            )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_last_rebalance_date(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_rebalance_date FROM account_state WHERE id = 1"
            ).fetchone()
            return str(row["last_rebalance_date"]) if row and row["last_rebalance_date"] else None

    def set_last_rebalance_date(self, date_str: str) -> None:
        now_iso = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE account_state SET last_rebalance_date = ?, updated_at = ? WHERE id = 1",
                (date_str, now_iso),
            )

    def record_heartbeat(self, market_open: bool, status: str, note: str = "") -> None:
        now_iso = _utc_now_iso()
        ram_mb = get_process_ram_mb()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO heartbeats (timestamp, market_open, ram_mb, status, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now_iso, 1 if market_open else 0, ram_mb, status, note),
            )

    def record_news_alerts(
        self,
        alerts: dict[str, NewsRiskSummary] | Iterable[NewsRiskSummary],
    ) -> int:
        summaries = list(alerts.values()) if isinstance(alerts, dict) else list(alerts)
        now_iso = _utc_now_iso()
        rows_to_insert: list[tuple[str, str, float, int, str]] = []
        for summary in summaries:
            if summary.red_flag or summary.score <= -0.25:
                headline = (
                    summary.alerts[0].title
                    if summary.alerts
                    else f"News risk score {summary.score:.2f} ({summary.headline_count} headlines)"
                )
                rows_to_insert.append(
                    (
                        now_iso,
                        summary.symbol.strip().upper(),
                        float(summary.score),
                        1 if summary.red_flag else 0,
                        headline[:500],
                    )
                )
        if not rows_to_insert:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_alerts (timestamp, symbol, score, red_flag, headline)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
        return len(rows_to_insert)

    def get_recent_fills(self, limit: int = 25) -> list[Fill]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT client_order_id, symbol, side, quantity, fill_price, slippage_bps, fee, filled_at
                FROM fills
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            Fill(
                client_order_id=r["client_order_id"],
                symbol=r["symbol"],
                side=r["side"],
                quantity=float(r["quantity"]),
                fill_price=float(r["fill_price"]),
                slippage_bps=float(r["slippage_bps"]),
                fee=float(r["fee"]),
                filled_at=r["filled_at"],
            )
            for r in rows
        ]

    def get_recent_alerts(self, limit: int = 15) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, symbol, score, red_flag, headline
                FROM news_alerts
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "timestamp": r["timestamp"],
                "symbol": r["symbol"],
                "score": float(r["score"]),
                "red_flag": bool(r["red_flag"]),
                "headline": r["headline"],
            }
            for r in rows
        ]

    def get_equity_history(self, limit: int = 500) -> list[AccountSnapshot]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, cash, equity, gross_exposure, positions_count, drawdown_pct, ram_mb
                FROM equity_history
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        rows_asc = list(reversed(rows))
        return [
            AccountSnapshot(
                timestamp=r["timestamp"],
                cash=float(r["cash"]),
                equity=float(r["equity"]),
                gross_exposure=float(r["gross_exposure"]),
                positions_count=int(r["positions_count"]),
                drawdown_pct=float(r["drawdown_pct"]),
                ram_mb=float(r["ram_mb"]),
            )
            for r in rows_asc
        ]

    def _state_to_dict(self, state: LearnerState) -> dict[str, Any]:
        try:
            from quantbot.learner import AdaptiveQuantLearner

            return AdaptiveQuantLearner.to_dict(state)
        except Exception:
            return {
                "factor_weights": [float(w) for w in state.factor_weights],
                "dynamic_stop_pct": float(state.dynamic_stop_pct),
                "whipsaw_count": int(state.whipsaw_count),
                "true_save_count": int(state.true_save_count),
                "total_postmortems": int(state.total_postmortems),
                "symbol_loss_streaks": {
                    str(sym): [int(pair[0]), str(pair[1])]
                    for sym, pair in state.symbol_loss_streaks.items()
                },
                "ic_history": [[float(v) for v in row] for row in state.ic_history],
                "last_learn_date": state.last_learn_date,
                "updated_at": state.updated_at,
            }

    def _state_from_dict(self, data: dict[str, Any]) -> LearnerState:
        try:
            from quantbot.learner import AdaptiveQuantLearner

            return AdaptiveQuantLearner.from_dict(data, self.config)
        except Exception:
            raw_fw = data.get("factor_weights", self.config.prior_factor_weights)
            fw_vals = [float(x) for x in raw_fw] if len(raw_fw) == 4 else list(self.config.prior_factor_weights)
            raw_streaks = data.get("symbol_loss_streaks") or {}
            streaks: dict[str, tuple[int, str]] = {}
            if isinstance(raw_streaks, dict):
                for sym, pair in raw_streaks.items():
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        streaks[str(sym)] = (int(pair[0]), str(pair[1]))
            raw_ic = data.get("ic_history") or []
            ic_hist = [
                [float(v) for v in row]
                for row in raw_ic
                if isinstance(row, (list, tuple))
            ]
            return LearnerState(
                factor_weights=(fw_vals[0], fw_vals[1], fw_vals[2], fw_vals[3]),
                dynamic_stop_pct=float(data.get("dynamic_stop_pct", self.config.stop_loss_min_pct)),
                whipsaw_count=int(data.get("whipsaw_count", 0)),
                true_save_count=int(data.get("true_save_count", 0)),
                total_postmortems=int(data.get("total_postmortems", 0)),
                symbol_loss_streaks=streaks,
                ic_history=ic_hist,
                last_learn_date=data.get("last_learn_date"),
                updated_at=str(data.get("updated_at") or _utc_now_iso()),
            )

    def load_learner_state(self) -> LearnerState | None:
        """Load persisted adaptive learner state from SQLite, or None if not yet initialized."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM learner_state WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(str(row["state_json"]))
        if not isinstance(payload, dict):
            return None
        return self._state_from_dict(payload)

    def save_learner_state(self, state: LearnerState) -> None:
        """Persist adaptive learner state atomically into SQLite."""
        payload = self._state_to_dict(state)
        updated_at = str(state.updated_at or _utc_now_iso())
        state_json = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learner_state (id, state_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (state_json, updated_at),
            )

    def record_postmortem(self, pm: TradePostMortem) -> None:
        """Insert or update a closed-trade post-mortem record keyed by trade_id."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trade_postmortems (
                    trade_id, symbol, exit_date, exit_reason, pnl, return_pct,
                    post_21d_return, category, lesson, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    exit_date = excluded.exit_date,
                    exit_reason = excluded.exit_reason,
                    pnl = excluded.pnl,
                    return_pct = excluded.return_pct,
                    post_21d_return = excluded.post_21d_return,
                    category = excluded.category,
                    lesson = excluded.lesson,
                    evaluated_at = excluded.evaluated_at
                """,
                (
                    str(pm.trade_id),
                    str(pm.symbol).strip().upper(),
                    str(pm.exit_date),
                    str(pm.exit_reason),
                    float(pm.pnl),
                    float(pm.return_pct),
                    float(pm.post_21d_return) if pm.post_21d_return is not None else None,
                    str(pm.category),
                    str(pm.lesson),
                    str(pm.evaluated_at),
                ),
            )

    def record_learning_event(self, ev: LearningEvent) -> None:
        """Append an adaptive learning event to the SQLite audit log."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_events (timestamp, event_type, summary, details_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    str(ev.timestamp),
                    str(ev.event_type),
                    str(ev.summary),
                    str(ev.details_json),
                ),
            )

    def get_recent_postmortems(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent trade post-mortems ordered by latest evaluation."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trade_id, symbol, exit_date, exit_reason, pnl, return_pct,
                       post_21d_return, category, lesson, evaluated_at
                FROM trade_postmortems
                ORDER BY evaluated_at DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "trade_id": str(r["trade_id"]),
                "symbol": str(r["symbol"]),
                "exit_date": str(r["exit_date"]),
                "exit_reason": str(r["exit_reason"]),
                "pnl": float(r["pnl"]),
                "return_pct": float(r["return_pct"]),
                "post_21d_return": float(r["post_21d_return"]) if r["post_21d_return"] is not None else None,
                "category": str(r["category"]),
                "lesson": str(r["lesson"]),
                "evaluated_at": str(r["evaluated_at"]),
            }
            for r in rows
        ]

    def get_recent_learning_events(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent learning events ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, event_type, summary, details_json
                FROM learning_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "timestamp": str(r["timestamp"]),
                "event_type": str(r["event_type"]),
                "summary": str(r["summary"]),
                "details_json": str(r["details_json"]),
            }
            for r in rows
        ]

    def get_pending_stop_evals(self) -> list[dict[str, Any]]:
        """Return pending stop-loss evaluations joined with fill prices for 21d maturation checks."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    pm.trade_id,
                    pm.symbol,
                    pm.exit_date,
                    COALESCE(f.fill_price, 0.0) AS exit_price,
                    pm.pnl,
                    pm.return_pct
                FROM trade_postmortems pm
                LEFT JOIN fills f ON f.client_order_id = pm.trade_id
                WHERE pm.category = 'PENDING_STOP_EVAL'
                ORDER BY pm.exit_date ASC, pm.id ASC
                """
            ).fetchall()
        return [
            {
                "trade_id": str(r["trade_id"]),
                "symbol": str(r["symbol"]),
                "exit_date": str(r["exit_date"]),
                "exit_price": float(r["exit_price"]),
                "pnl": float(r["pnl"]),
                "return_pct": float(r["return_pct"]),
            }
            for r in rows
        ]


class AlpacaPaperBroker(BrokerAdapter):
    """Alpaca Paper Trading REST API adapter (strictly paper URL, zero ETFs)."""

    BASE_URL = "https://paper-api.alpaca.markets"

    def __init__(
        self,
        config: StrategyConfig | None = None,
        sector_map: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        api_key = os.environ.get("ALPACA_API_KEY", "").strip()
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
        if not api_key or not secret_key:
            raise RuntimeError(
                "Missing ALPACA_API_KEY and/or ALPACA_SECRET_KEY environment variables for AlpacaPaperBroker."
            )
        self.config = config or StrategyConfig()
        self.sector_map = sector_map if sector_map is not None else SECTOR_MAP
        self.timeout = timeout
        self._peak_equity = self.config.initial_capital
        self._session = requests.Session()
        self._session.headers.update(
            {
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": secret_key,
                "Content-Type": "application/json",
            }
        )

    def _request(self, method: str, path: str, json_payload: dict | None = None) -> dict | list:
        url = f"{self.BASE_URL}{path}"
        resp = self._session.request(method, url, json=json_payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_positions(self) -> dict[str, Position]:
        data = self._request("GET", "/v2/positions")
        positions: dict[str, Position] = {}
        if not isinstance(data, list):
            return positions
        for item in data:
            sym = str(item.get("symbol", "")).strip().upper()
            if not sym:
                continue
            qty = float(item.get("qty", 0.0))
            avg_cost = float(item.get("avg_entry_price", 0.0))
            last_price = float(item.get("current_price", avg_cost))
            market_value = float(item.get("market_value", qty * last_price))
            unrealized_pnl = float(item.get("unrealized_pl", (last_price - avg_cost) * qty))
            positions[sym] = Position(
                symbol=sym,
                sector=self.sector_map.get(sym, "Unknown"),
                quantity=qty,
                avg_cost=avg_cost,
                peak_price=max(avg_cost, last_price),
                last_price=last_price,
                market_value=market_value,
                unrealized_pnl=unrealized_pnl,
                entry_date="",
            )
        return positions

    def get_snapshot(self) -> AccountSnapshot:
        acct = self._request("GET", "/v2/account")
        if not isinstance(acct, dict):
            raise RuntimeError("Unexpected response from Alpaca /v2/account")
        positions = self.get_positions()
        cash = float(acct.get("cash", 0.0))
        equity = float(acct.get("equity", cash))
        gross_value = sum(abs(p.market_value) for p in positions.values())
        self._peak_equity = max(self._peak_equity, equity)
        gross_exposure = (gross_value / equity) if equity > 0.0 else 0.0
        drawdown_pct = ((equity / self._peak_equity) - 1.0) if self._peak_equity > 0.0 else 0.0
        return AccountSnapshot(
            timestamp=_utc_now_iso(),
            cash=cash,
            equity=equity,
            gross_exposure=gross_exposure,
            positions_count=len(positions),
            drawdown_pct=drawdown_pct,
            ram_mb=get_process_ram_mb(),
        )

    def submit_order(
        self,
        order: Order,
        daily_vol_bps: float = 150.0,
        instrument_type: str | None = "EQUITY",
    ) -> Fill:
        assert_tradable_equity(order.symbol, instrument_type)
        symbol = order.symbol.strip().upper()
        side = order.side.strip().lower()
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported order side '{order.side}'.")
        payload = {
            "symbol": symbol,
            "qty": str(round(float(order.quantity), 6)),
            "side": side,
            "type": order.order_type.lower() if order.order_type else "market",
            "time_in_force": "day",
            "client_order_id": order.client_order_id,
        }
        resp = self._request("POST", "/v2/orders", json_payload=payload)
        if not isinstance(resp, dict):
            raise RuntimeError("Unexpected response from Alpaca /v2/orders")
        filled_qty = float(resp.get("filled_qty") or resp.get("qty") or order.quantity)
        filled_avg = resp.get("filled_avg_price")
        fill_price = float(filled_avg) if filled_avg not in (None, "", "0") else float(order.ref_price)
        slip_bps = (
            abs(fill_price - order.ref_price) / order.ref_price * 10_000.0
            if order.ref_price > 0.0
            else 0.0
        )
        return Fill(
            client_order_id=str(resp.get("client_order_id", order.client_order_id)),
            symbol=symbol,
            side=side.upper(),
            quantity=filled_qty,
            fill_price=fill_price,
            slippage_bps=slip_bps,
            fee=0.0,
            filled_at=str(resp.get("filled_at") or _utc_now_iso()),
        )

    def mark_to_market(self, quotes: dict[str, Quote]) -> AccountSnapshot:
        for sym, quote in quotes.items():
            assert_tradable_equity(quote.symbol or sym, quote.instrument_type)
        return self.get_snapshot()
