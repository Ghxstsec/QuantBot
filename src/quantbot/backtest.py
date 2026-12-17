"""Causal next-day-open backtesting engine, benchmarks, and walk-forward evaluation."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from quantbot.config import TARGET_HURDLE_CAGR, StrategyConfig, assert_tradable_equity
from quantbot.learner import AdaptiveQuantLearner
from quantbot.models import BacktestMetrics, LearningEvent, TradePostMortem
from quantbot.strategy import HybridEquityAlphaStrategy, _get_column, _slice_as_of

TAF_FEE_PER_SHARE = 0.000166
SEC_FEE_PER_DOLLAR = 0.0000278


@dataclass
class _SimPosition:
    symbol: str
    sector: str
    quantity: float
    avg_cost: float
    peak_price: float
    last_price: float
    entry_date: str
    entry_timing_score: float = 0.0


@dataclass(frozen=True)
class _QueuedOrder:
    side: str
    symbol: str
    quantity: float
    reason: str
    entry_timing_score: float = 0.0


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with sorted, timezone-naive DatetimeIndex."""
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    return out


def _build_calendar(
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
) -> pd.DatetimeIndex:
    """Build sorted common trading calendar from panel and optional benchmark."""
    all_dates: set[pd.Timestamp] = set()
    for df in panel.values():
        all_dates.update(df.index)
    if benchmark_df is not None and not benchmark_df.empty:
        bench_dates = set(benchmark_df.index)
        common = sorted(d for d in all_dates if d in bench_dates)
        return pd.DatetimeIndex(common)
    return pd.DatetimeIndex(sorted(all_dates))


def _compute_atr_20(df_slice: pd.DataFrame) -> float:
    """Compute causal 20-day ATR on data <= current close."""
    if df_slice.empty:
        return 0.0
    close = _get_column(df_slice, "close").to_numpy(dtype=float)
    high = _get_column(df_slice, "high").to_numpy(dtype=float)
    low = _get_column(df_slice, "low").to_numpy(dtype=float)
    if len(close) < 2:
        return float(max(0.0, high[-1] - low[-1]))
    n = min(20, len(close) - 1)
    prev_close = close[-(n + 1) : -1]
    h = high[-n:]
    l = low[-n:]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)))
    atr = float(np.nanmean(tr))
    return atr if np.isfinite(atr) else 0.02 * float(close[-1])


def _get_price_at(df: pd.DataFrame, dt: pd.Timestamp, col: str) -> float | None:
    """Lookup scalar price at exact timestamp dt without future data."""
    if dt not in df.index:
        return None
    val = _get_column(df, col).loc[dt]
    if isinstance(val, pd.Series):
        val = val.iloc[-1]
    fval = float(val)
    return fval if (np.isfinite(fval) and fval > 0.0) else None


def compute_metrics(
    name: str,
    equity_curve: pd.Series,
    trades: list[dict[str, Any]],
    turnover_dollars: float,
) -> BacktestMetrics:
    """Compute standard institutional performance and risk metrics from an equity curve."""
    if equity_curve.empty:
        return BacktestMetrics(
            name=name,
            start_date="",
            end_date="",
            cagr=0.0,
            total_return=0.0,
            ann_vol=0.0,
            sharpe=0.0,
            sortino=0.0,
            max_drawdown=0.0,
            calmar=0.0,
            annual_turnover=0.0,
            total_trades=0,
            win_rate=0.0,
            profit_factor=0.0,
            annual_returns={},
        )

    eq = equity_curve.astype(float).dropna()
    idx = pd.DatetimeIndex(eq.index)
    eq.index = idx

    start_date = idx[0].strftime("%Y-%m-%d")
    end_date = idx[-1].strftime("%Y-%m-%d")
    start_val = float(eq.iloc[0])
    end_val = float(eq.iloc[-1])

    n_periods = max(1, len(eq) - 1)
    total_return = (end_val / start_val - 1.0) if start_val > 0.0 else 0.0
    cagr = ((end_val / start_val) ** (252.0 / float(n_periods)) - 1.0) if (start_val > 0.0 and end_val > 0.0) else 0.0

    rets = eq.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    ann_vol = float(rets.std(ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    mean_ann = float(rets.mean() * 252.0) if len(rets) > 0 else 0.0
    sharpe = (mean_ann / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = np.minimum(0.0, rets.to_numpy(dtype=float))
    downside_dev = float(math.sqrt(np.mean(downside * downside) * 252.0)) if len(downside) > 0 else 0.0
    sortino = (mean_ann / downside_dev) if downside_dev > 1e-12 else 0.0

    drawdown = eq / eq.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    calmar = (cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-9 else 0.0

    avg_equity = float(eq.mean())
    years = max(1.0 / 252.0, float(n_periods) / 252.0)
    # One-way annualized turnover = (buys + sells) / (2 * avg_equity * years)
    annual_turnover = float(0.5 * turnover_dollars / (avg_equity * years)) if avg_equity > 0.0 else 0.0

    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if float(t.get("pnl", 0.0)) > 0.0]
        gross_profit = sum(float(t["pnl"]) for t in trades if float(t.get("pnl", 0.0)) > 0.0)
        gross_loss = abs(sum(float(t["pnl"]) for t in trades if float(t.get("pnl", 0.0)) < 0.0))
        win_rate = float(len(wins) / total_trades)
        if gross_loss > 1e-9:
            profit_factor = float(gross_profit / gross_loss)
        elif gross_profit > 0.0:
            profit_factor = 99.99
        else:
            profit_factor = 0.0
    else:
        win_rate = 0.0
        profit_factor = 0.0

    annual_returns: dict[str, float] = {}
    prev_end = start_val
    for year, grp in eq.groupby(eq.index.year):
        yr_end = float(grp.iloc[-1])
        annual_returns[str(year)] = float(yr_end / prev_end - 1.0) if prev_end > 0.0 else 0.0
        prev_end = yr_end

    return BacktestMetrics(
        name=name,
        start_date=start_date,
        end_date=end_date,
        cagr=float(cagr),
        total_return=float(total_return),
        ann_vol=float(ann_vol),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_drawdown=float(max_drawdown),
        calmar=float(calmar),
        annual_turnover=float(annual_turnover),
        total_trades=int(total_trades),
        win_rate=float(win_rate),
        profit_factor=float(profit_factor),
        annual_returns=annual_returns,
    )


def _execute_pending_orders(
    orders: list[_QueuedOrder],
    dt: pd.Timestamp,
    clean_panel: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    positions: dict[str, _SimPosition],
    cash: float,
    slip: float,
    trades: list[dict[str, Any]],
) -> tuple[float, float]:
    """Execute next-day-open orders (sells first, then buys) and return (new_cash, added_turnover)."""
    dt_str = dt.strftime("%Y-%m-%d")
    turnover = 0.0

    sells = [o for o in orders if o.side == "SELL"]
    buys = [o for o in orders if o.side == "BUY"]

    for order in sells:
        pos = positions.get(order.symbol)
        if pos is None or pos.quantity <= 0.0:
            continue
        open_px = _get_price_at(clean_panel[order.symbol], dt, "open")
        if open_px is None:
            continue

        sell_qty = min(order.quantity, pos.quantity)
        if sell_qty <= 1e-9:
            continue

        fill_price = open_px * (1.0 - slip)
        notional = sell_qty * fill_price
        fee = sell_qty * TAF_FEE_PER_SHARE + notional * SEC_FEE_PER_DOLLAR
        proceeds = notional - fee

        cash += proceeds
        turnover += notional

        cost_basis = sell_qty * pos.avg_cost
        pnl = proceeds - cost_basis
        ret_pct = (fill_price / pos.avg_cost - 1.0) if pos.avg_cost > 0.0 else 0.0
        trades.append(
            {
                "symbol": order.symbol,
                "sector": pos.sector,
                "entry_date": pos.entry_date,
                "exit_date": dt_str,
                "quantity": float(sell_qty),
                "entry_price": float(pos.avg_cost),
                "exit_price": float(fill_price),
                "fee": float(fee),
                "pnl": float(pnl),
                "return_pct": float(ret_pct),
                "reason": order.reason,
                "entry_timing_score": float(pos.entry_timing_score),
            }
        )

        rem_qty = pos.quantity - sell_qty
        if rem_qty <= 1e-9:
            del positions[order.symbol]
        else:
            pos.quantity = rem_qty

    for order in buys:
        if cash <= 1.0:
            break
        open_px = _get_price_at(clean_panel[order.symbol], dt, "open")
        if open_px is None:
            continue

        fill_price = open_px * (1.0 + slip)
        if fill_price <= 0.0:
            continue
        buy_qty = min(order.quantity, cash / fill_price)
        if buy_qty <= 1e-9:
            continue

        notional = buy_qty * fill_price
        cash -= notional
        turnover += notional

        existing = positions.get(order.symbol)
        if existing is None:
            positions[order.symbol] = _SimPosition(
                symbol=order.symbol,
                sector=sector_map.get(order.symbol, "Unknown"),
                quantity=float(buy_qty),
                avg_cost=float(fill_price),
                peak_price=float(fill_price),
                last_price=float(fill_price),
                entry_date=dt_str,
                entry_timing_score=float(order.entry_timing_score),
            )
        else:
            new_qty = existing.quantity + buy_qty
            existing.avg_cost = (existing.quantity * existing.avg_cost + notional) / new_qty
            existing.quantity = new_qty
            existing.last_price = fill_price
            existing.peak_price = max(existing.peak_price, fill_price)
            if order.entry_timing_score != 0.0:
                existing.entry_timing_score = float(order.entry_timing_score)

    return cash, turnover


def run_backtest(
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    sector_map: dict[str, str],
    config: StrategyConfig,
    slippage_bps: float | None = None,
    annual_drag: float = 0.0,
    start_date: str | None = None,
    end_date: str | None = None,
    name: str = "Hybrid Multi-Alpha",
    enable_learning: bool = True,
) -> dict[str, Any]:
    """Run causal daily simulation with next-day open execution, stops, cooldowns, and adaptive learning."""
    for sym in panel:
        assert_tradable_equity(sym)

    clean_panel = {sym: _normalize_df(df) for sym, df in panel.items() if not df.empty}
    clean_bench = _normalize_df(benchmark_df) if (benchmark_df is not None and not benchmark_df.empty) else None

    learner = AdaptiveQuantLearner(config) if enable_learning else None

    calendar = _build_calendar(clean_panel, clean_bench)
    if calendar.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics(name, empty_series, [], 0.0),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "trades": [],
            "learner_state": learner.state if learner is not None else None,
            "postmortems": [],
            "learning_events": [],
        }

    # Determine warmup date when >= 30 stocks (or all if <30) have min_history_days
    ready_dates: list[pd.Timestamp] = []
    for df in clean_panel.values():
        if len(df) >= config.min_history_days:
            ready_dates.append(pd.Timestamp(df.index[config.min_history_days - 1]))
    ready_dates.sort()
    if ready_dates:
        warmup_idx = min(30, len(ready_dates)) - 1
        warmup_date = ready_dates[warmup_idx]
    else:
        warmup_date = calendar[0]

    eff_start = pd.Timestamp(start_date) if start_date is not None else warmup_date
    eff_end = pd.Timestamp(end_date) if end_date is not None else calendar[-1]
    sim_dates = calendar[(calendar >= eff_start) & (calendar <= eff_end)]

    if sim_dates.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics(name, empty_series, [], 0.0),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "trades": [],
            "learner_state": learner.state if learner is not None else None,
            "postmortems": [],
            "learning_events": [],
        }

    strategy = HybridEquityAlphaStrategy(config)
    slip = (slippage_bps if slippage_bps is not None else config.base_slippage_bps) / 10_000.0
    daily_drag_factor = max(0.0, 1.0 - annual_drag / 252.0) if annual_drag > 0.0 else 1.0

    cash = float(config.initial_capital)
    positions: dict[str, _SimPosition] = {}
    pending_orders: list[_QueuedOrder] = []
    cooldown_until: dict[str, int] = {}
    trades: list[dict[str, Any]] = []
    turnover_dollars = 0.0
    last_rebal_idx: int | None = None

    pending_stops: list[dict[str, Any]] = []
    postmortems: list[TradePostMortem] = []
    learning_events: list[LearningEvent] = []
    trade_seq = 0
    latest_sector_weak: dict[str, bool] = {}

    equity_points: list[float] = []
    date_points: list[pd.Timestamp] = []

    for i, dt in enumerate(sim_dates):
        if pending_orders:
            prev_trade_count = len(trades)
            cash, traded = _execute_pending_orders(
                orders=pending_orders,
                dt=dt,
                clean_panel=clean_panel,
                sector_map=sector_map,
                positions=positions,
                cash=cash,
                slip=slip,
                trades=trades,
            )
            turnover_dollars += traded
            pending_orders = []

            if learner is not None:
                for tr in trades[prev_trade_count:]:
                    trade_seq += 1
                    trade_id = f"BT-{trade_seq:05d}-{tr['symbol']}"
                    pm = learner.record_closed_trade(
                        trade_id=trade_id,
                        symbol=str(tr["symbol"]),
                        exit_date=str(tr["exit_date"]),
                        exit_reason=str(tr["reason"]),
                        pnl=float(tr["pnl"]),
                        return_pct=float(tr["return_pct"]),
                        entry_timing_score=float(tr.get("entry_timing_score", 0.0)),
                        sector_weak=bool(latest_sector_weak.get(str(tr.get("sector", "")), False)),
                    )
                    postmortems.append(pm)
                    if str(tr["reason"]).upper() == "STOP_LOSS":
                        pending_stops.append(
                            {
                                "trade_id": trade_id,
                                "symbol": str(tr["symbol"]),
                                "exit_date": str(tr["exit_date"]),
                                "exit_price": float(tr["exit_price"]),
                                "pnl": float(tr["pnl"]),
                                "return_pct": float(tr["return_pct"]),
                            }
                        )

        # Mark-to-market at close[dt]
        for sym, pos in positions.items():
            close_px = _get_price_at(clean_panel[sym], dt, "close")
            if close_px is not None:
                pos.last_price = close_px
                pos.peak_price = max(pos.peak_price, close_px)

        if annual_drag > 0.0 and i >= 1:
            cash *= daily_drag_factor
            for pos in positions.values():
                pos.quantity *= daily_drag_factor

        equity = cash + sum(pos.quantity * pos.last_price for pos in positions.values())
        date_points.append(dt)
        equity_points.append(float(equity))

        if i + 1 >= len(sim_dates):
            break

        dt_str = dt.strftime("%Y-%m-%d")

        # 0. Causal learner updates (matured stops & quarterly factor IC)
        if learner is not None:
            if pending_stops:
                matured_pms, stop_events = learner.evaluate_matured_stops(
                    as_of_date=dt_str,
                    pending_stops=pending_stops,
                    panel=clean_panel,
                )
                if matured_pms:
                    done_ids = {pm.trade_id for pm in matured_pms}
                    pending_stops = [s for s in pending_stops if s["trade_id"] not in done_ids]
                    postmortems.extend(matured_pms)
                if stop_events:
                    learning_events.extend(stop_events)

            if i >= config.learning_horizon_days and (i % config.learning_horizon_days == 0):
                ic_event = learner.update_quarterly_ic(
                    as_of_date=dt_str,
                    panel=clean_panel,
                    sector_map=sector_map,
                )
                if ic_event is not None:
                    learning_events.append(ic_event)

        # 1. Check Chandelier trailing stops at close[dt]
        eff_stop_pct = learner.state.dynamic_stop_pct if learner is not None else config.stop_loss_min_pct
        stopped_syms: set[str] = set()
        for sym, pos in positions.items():
            df_slice = _slice_as_of(clean_panel[sym], dt)
            atr_20 = _compute_atr_20(df_slice)
            stop_dist = max(config.stop_loss_atr_mult * atr_20, eff_stop_pct * pos.peak_price)
            stop_level = pos.peak_price - stop_dist
            if pos.last_price < stop_level:
                pending_orders.append(_QueuedOrder("SELL", sym, pos.quantity, "STOP_LOSS"))
                cooldown_until[sym] = i + config.cooldown_days
                stopped_syms.add(sym)

        # 2. Check rebalance schedule
        if last_rebal_idx is None or (i - last_rebal_idx) >= config.rebalance_every_n_days:
            last_rebal_idx = i
            active_holdings = set(positions.keys()) - stopped_syms
            target = strategy.compute_signals(
                as_of_date=dt,
                panel=clean_panel,
                sector_map=sector_map,
                current_holdings=active_holdings,
                learner_state=(learner.state if learner is not None else None),
            )

            # Track sector weakness & entry timing scores causally
            timing_by_sym: dict[str, float] = {}
            sector_mom: dict[str, list[float]] = {}
            for sig in target.signals:
                timing_by_sym[sig.symbol] = float(sig.timing_score)
                sector_mom.setdefault(sig.sector, []).append(float(sig.mom_score))
            latest_sector_weak = {
                sec: (sum(vals) / float(len(vals)) < 0.0) for sec, vals in sector_mom.items() if vals
            }

            # Respect active cooldowns
            target_weights = {
                sym: w
                for sym, w in target.weights.items()
                if sym not in stopped_syms and cooldown_until.get(sym, -1) <= i
            }

            sell_orders: list[_QueuedOrder] = []
            buy_orders: list[_QueuedOrder] = []

            # Exit positions no longer in target_weights
            for sym, pos in positions.items():
                if sym in stopped_syms:
                    continue
                if sym not in target_weights:
                    sell_orders.append(_QueuedOrder("SELL", sym, pos.quantity, "REBALANCE_EXIT"))

            # Adjust or open target positions (apply min order threshold and drift band)
            min_order_dollars = max(15.0, 0.005 * equity)
            band_dollars = config.rebalance_band_pct * equity
            for sym, w in target_weights.items():
                close_px = _get_price_at(clean_panel[sym], dt, "close")
                if close_px is None:
                    continue
                target_val = equity * w
                cur_pos = positions.get(sym)
                cur_val = (cur_pos.quantity * close_px) if cur_pos is not None else 0.0
                diff_val = target_val - cur_val

                if cur_pos is not None and abs(diff_val) < max(min_order_dollars, band_dollars):
                    continue

                if diff_val < -min_order_dollars and cur_pos is not None:
                    trim_qty = min(cur_pos.quantity, abs(diff_val) / close_px)
                    if trim_qty > 1e-9:
                        sell_orders.append(_QueuedOrder("SELL", sym, trim_qty, "REBALANCE_TRIM"))
                elif diff_val > min_order_dollars:
                    add_qty = diff_val / close_px
                    if add_qty > 1e-9:
                        buy_orders.append(
                            _QueuedOrder(
                                "BUY",
                                sym,
                                add_qty,
                                "REBALANCE_BUY",
                                entry_timing_score=timing_by_sym.get(sym, 0.0),
                            )
                        )

            pending_orders.extend(sell_orders)
            pending_orders.extend(buy_orders)

    equity_curve = pd.Series(equity_points, index=pd.DatetimeIndex(date_points), dtype=float)
    drawdown_curve = equity_curve / equity_curve.cummax() - 1.0
    metrics = compute_metrics(name, equity_curve, trades, turnover_dollars)
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "trades": trades,
        "learner_state": learner.state if learner is not None else None,
        "postmortems": postmortems,
        "learning_events": learning_events,
    }


def run_equal_weight_stock_baseline(
    panel: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    config: StrategyConfig,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Monthly equal-weight baseline across all tradable individual stocks (zero ETFs)."""
    for sym in panel:
        assert_tradable_equity(sym)

    clean_panel = {sym: _normalize_df(df) for sym, df in panel.items() if not df.empty}
    calendar = _build_calendar(clean_panel, None)
    if calendar.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics("Equal-Weight Stocks", empty_series, [], 0.0),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "trades": [],
        }

    eff_start = pd.Timestamp(start_date) if start_date is not None else calendar[0]
    eff_end = pd.Timestamp(end_date) if end_date is not None else calendar[-1]
    sim_dates = calendar[(calendar >= eff_start) & (calendar <= eff_end)]

    if sim_dates.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics("Equal-Weight Stocks", empty_series, [], 0.0),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "trades": [],
        }

    slip = config.base_slippage_bps / 10_000.0
    cash = float(config.initial_capital)
    positions: dict[str, _SimPosition] = {}
    pending_orders: list[_QueuedOrder] = []
    trades: list[dict[str, Any]] = []
    turnover_dollars = 0.0

    equity_points: list[float] = []
    date_points: list[pd.Timestamp] = []
    prev_month: tuple[int, int] | None = None

    for i, dt in enumerate(sim_dates):
        if pending_orders:
            cash, traded = _execute_pending_orders(
                orders=pending_orders,
                dt=dt,
                clean_panel=clean_panel,
                sector_map=sector_map,
                positions=positions,
                cash=cash,
                slip=slip,
                trades=trades,
            )
            turnover_dollars += traded
            pending_orders = []

        for sym, pos in positions.items():
            close_px = _get_price_at(clean_panel[sym], dt, "close")
            if close_px is not None:
                pos.last_price = close_px
                pos.peak_price = max(pos.peak_price, close_px)

        equity = cash + sum(pos.quantity * pos.last_price for pos in positions.values())
        date_points.append(dt)
        equity_points.append(float(equity))

        if i + 1 >= len(sim_dates):
            break

        cur_month = (dt.year, dt.month)
        if prev_month is None or cur_month != prev_month:
            prev_month = cur_month
            tradable_today: list[tuple[str, float]] = []
            for sym in sorted(clean_panel.keys()):
                close_px = _get_price_at(clean_panel[sym], dt, "close")
                if close_px is not None and close_px >= config.min_price:
                    tradable_today.append((sym, close_px))

            if tradable_today:
                target_w = 1.0 / float(len(tradable_today))
                tradable_syms = {s for s, _ in tradable_today}
                sell_orders: list[_QueuedOrder] = []
                buy_orders: list[_QueuedOrder] = []

                for sym, pos in positions.items():
                    if sym not in tradable_syms:
                        sell_orders.append(_QueuedOrder("SELL", sym, pos.quantity, "EW_EXIT"))

                for sym, close_px in tradable_today:
                    target_val = equity * target_w
                    cur_pos = positions.get(sym)
                    cur_val = (cur_pos.quantity * close_px) if cur_pos is not None else 0.0
                    diff_val = target_val - cur_val
                    if diff_val < -1.0 and cur_pos is not None:
                        trim_qty = min(cur_pos.quantity, abs(diff_val) / close_px)
                        if trim_qty > 1e-9:
                            sell_orders.append(_QueuedOrder("SELL", sym, trim_qty, "EW_TRIM"))
                    elif diff_val > 1.0:
                        add_qty = diff_val / close_px
                        if add_qty > 1e-9:
                            buy_orders.append(_QueuedOrder("BUY", sym, add_qty, "EW_BUY"))

                pending_orders.extend(sell_orders)
                pending_orders.extend(buy_orders)

    equity_curve = pd.Series(equity_points, index=pd.DatetimeIndex(date_points), dtype=float)
    drawdown_curve = equity_curve / equity_curve.cummax() - 1.0
    label = f"Equal-Weight Stocks ({len(clean_panel)})"
    metrics = compute_metrics(label, equity_curve, trades, turnover_dollars)
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "trades": trades,
    }


def run_benchmark_series(
    benchmark_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    initial_capital: float = 100_000.0,
) -> dict[str, Any]:
    """Read-only buy-and-hold benchmark series on ^GSPC aligned to [start_date, end_date]."""
    clean_bench = _normalize_df(benchmark_df)
    sliced = clean_bench.loc[
        (clean_bench.index >= pd.Timestamp(start_date))
        & (clean_bench.index <= pd.Timestamp(end_date))
    ]
    if sliced.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics("S&P 500 (^GSPC)", empty_series, [], 0.0),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "trades": [],
        }

    close = _get_column(sliced, "close").astype(float)
    equity_curve = initial_capital * (close / float(close.iloc[0]))
    drawdown_curve = equity_curve / equity_curve.cummax() - 1.0
    metrics = compute_metrics("S&P 500 (^GSPC)", equity_curve, [], 0.0)
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "trades": [],
    }


def run_full_evaluation(
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    sector_map: dict[str, str],
    config: StrategyConfig,
) -> dict[str, Any]:
    """Run base, walk-forward, stress tests, equal-weight, S&P 500, and 10% hurdle evaluations."""
    config.ensure_dirs()

    base = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.base_slippage_bps,
        annual_drag=0.0,
        name="Hybrid Multi-Alpha (Base 5 bps)",
    )

    base_start = base["metrics"].start_date
    base_end = base["metrics"].end_date

    wf_2018_2021 = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.base_slippage_bps,
        annual_drag=0.0,
        start_date=base_start or None,
        end_date="2021-12-31",
        name="Walk-Forward 2018-2021",
    )

    wf_2022_2026 = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.base_slippage_bps,
        annual_drag=0.0,
        start_date="2022-01-01",
        end_date=base_end or None,
        name="Walk-Forward 2022-2026",
    )

    stress_slippage = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.stress_slippage_bps,
        annual_drag=0.0,
        start_date=base_start or None,
        end_date=base_end or None,
        name="Stress Slippage (20 bps)",
    )

    stress_survivorship = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.base_slippage_bps,
        annual_drag=config.survivorship_drag_annual,
        start_date=base_start or None,
        end_date=base_end or None,
        name="Stress Survivorship (-2.5%/yr)",
    )

    static_no_learning = run_backtest(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        slippage_bps=config.base_slippage_bps,
        annual_drag=0.0,
        start_date=base_start or None,
        end_date=base_end or None,
        name="Static Baseline (No Learning)",
        enable_learning=False,
    )

    equal_weight_stocks = run_equal_weight_stock_baseline(
        panel=panel,
        sector_map=sector_map,
        config=config,
        start_date=base_start or None,
        end_date=base_end or None,
    )

    benchmark_sp500 = run_benchmark_series(
        benchmark_df=benchmark_df,
        start_date=base_start,
        end_date=base_end,
        initial_capital=config.initial_capital,
    )

    base_index = base["equity_curve"].index
    if len(base_index) > 0:
        hurdle_vals = [
            config.initial_capital * ((1.0 + TARGET_HURDLE_CAGR) ** (i / 252.0))
            for i in range(len(base_index))
        ]
        hurdle_eq = pd.Series(hurdle_vals, index=base_index, dtype=float)
    else:
        hurdle_eq = pd.Series(dtype=float)
    hurdle_dd = hurdle_eq / hurdle_eq.cummax() - 1.0 if not hurdle_eq.empty else hurdle_eq
    hurdle_10pct = {
        "metrics": compute_metrics("10% Annual Hurdle", hurdle_eq, [], 0.0),
        "equity_curve": hurdle_eq,
        "drawdown_curve": hurdle_dd,
        "trades": [],
    }

    results: dict[str, Any] = {
        "base": base,
        "static_no_learning": static_no_learning,
        "wf_2018_2021": wf_2018_2021,
        "wf_2022_2026": wf_2022_2026,
        "stress_slippage": stress_slippage,
        "stress_survivorship": stress_survivorship,
        "equal_weight_stocks": equal_weight_stocks,
        "benchmark_sp500": benchmark_sp500,
        "hurdle_10pct": hurdle_10pct,
    }

    l_state = base.get("learner_state")
    base_pms: list[TradePostMortem] = list(base.get("postmortems", []))
    base_events: list[LearningEvent] = list(base.get("learning_events", []))
    category_counts = dict(Counter(pm.category for pm in base_pms))

    learning_summary: dict[str, Any] = {
        "factor_weights": (
            [round(float(w), 6) for w in l_state.factor_weights]
            if l_state is not None
            else [float(w) for w in config.prior_factor_weights]
        ),
        "prior_weights": [float(w) for w in config.prior_factor_weights],
        "dynamic_stop_pct": (
            round(float(l_state.dynamic_stop_pct), 6)
            if l_state is not None
            else float(config.stop_loss_min_pct)
        ),
        "whipsaw_count": int(l_state.whipsaw_count) if l_state is not None else 0,
        "true_save_count": int(l_state.true_save_count) if l_state is not None else 0,
        "total_postmortems": int(l_state.total_postmortems) if l_state is not None else 0,
        "symbol_loss_streaks": (
            {sym: [int(s), str(d)] for sym, (s, d) in l_state.symbol_loss_streaks.items()}
            if l_state is not None
            else {}
        ),
        "category_counts": category_counts,
        "recent_events": [asdict(ev) for ev in base_events[-12:]],
        "recent_postmortems": [asdict(pm) for pm in base_pms[-15:]],
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {key: asdict(res["metrics"]) for key, res in results.items()},
        "curves": {
            key: {
                "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in res["equity_curve"].index],
                "equity": [round(float(v), 2) for v in res["equity_curve"].to_numpy(dtype=float)],
                "drawdown": [round(float(v), 6) for v in res["drawdown_curve"].to_numpy(dtype=float)],
            }
            for key, res in results.items()
        },
        "learning_summary": learning_summary,
    }

    report_path = config.reports_dir / "backtest_metrics.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return results
