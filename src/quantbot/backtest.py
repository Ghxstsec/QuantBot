"""Causal next-day-open backtesting engine, benchmarks, and walk-forward evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import subprocess
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from quantbot.config import (
    PROJECT_ROOT,
    SEC_FEE_PER_DOLLAR,
    TAF_FEE_PER_SHARE,
    TARGET_HURDLE_CAGR,
    StrategyConfig,
    assert_tradable_equity,
    compute_sell_reg_fee,
)
from quantbot.learner import AdaptiveQuantLearner
from quantbot.models import (
    BacktestMetrics,
    LearningEvent,
    SimulationFillRecord,
    SimulationOrderRecord,
    TradePostMortem,
)
from quantbot.strategy import HybridEquityAlphaStrategy, _get_column, _slice_as_of

ARTIFACT_SCHEMA_VERSION = "2.0"
STOP_EVALUATION_TIMING = "close_trigger_next_open_fill"
MissingOpenPolicy = Literal["expire", "reject", "retry_next_session"]

METRICS_FORMULA_SPEC: dict[str, Any] = {
    "annualization_sessions": 252,
    "risk_free_rate_annual": 0.0,
    "daily_return": "r_t = NAV_t / NAV_{t-1} - 1",
    "cagr": "(NAV_end / NAV_start) ** (252.0 / (N_sessions - 1)) - 1",
    "ann_vol": "std(r_t, ddof=1) * sqrt(252.0)",
    "sharpe": "(mean(r_t) * 252.0) / ann_vol [conventional daily Sharpe, rf=0, ddof=1]",
    "sortino": "(mean(r_t) * 252.0) / sqrt(mean(min(0, r_t)^2) * 252.0) [target=0, all-observations denominator]",
    "max_drawdown": "min_t(NAV_t / cummax(NAV_t) - 1)",
    "calmar": "cagr / abs(max_drawdown)",
    "annual_turnover": "0.5 * turnover_dollars / (mean(NAV) * ((N_sessions - 1) / 252.0))",
    "trade_counts": (
        "total_trades = sell/exit realization records (trims + full exits); "
        "closed_trades = full exits only; total_orders and total_fills reported separately"
    ),
    "stop_evaluation_timing": (
        f"{STOP_EVALUATION_TIMING} (evaluated at daily close[t], executed earliest at open[t+1]; "
        "NOT an intraday stop)"
    ),
}


@lru_cache(maxsize=1)
def _get_git_commit() -> str:
    """Return current HEAD commit SHA or 'unknown' if git metadata is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _serialize_effective_config(config: StrategyConfig) -> dict[str, Any]:
    return {
        "initial_capital": float(config.initial_capital),
        "top_k": int(config.top_k),
        "keep_rank_buffer": int(config.keep_rank_buffer),
        "rebalance_every_n_days": int(config.rebalance_every_n_days),
        "rebalance_band_pct": float(config.rebalance_band_pct),
        "max_single_weight": float(config.max_single_weight),
        "max_sector_weight": float(config.max_sector_weight),
        "target_annual_vol": float(config.target_annual_vol),
        "min_price": float(config.min_price),
        "min_dollar_vol_20d": float(config.min_dollar_vol_20d),
        "min_history_days": int(config.min_history_days),
        "stop_loss_atr_mult": float(config.stop_loss_atr_mult),
        "stop_loss_min_pct": float(config.stop_loss_min_pct),
        "cooldown_days": int(config.cooldown_days),
        "learning_horizon_days": int(config.learning_horizon_days),
        "learning_shrinkage_prior": float(config.learning_shrinkage_prior),
        "prior_factor_weights": [float(w) for w in config.prior_factor_weights],
        "base_slippage_bps": float(config.base_slippage_bps),
        "stress_slippage_bps": float(config.stress_slippage_bps),
        "survivorship_drag_annual": float(config.survivorship_drag_annual),
    }


def build_artifact_metadata(
    *,
    config: StrategyConfig,
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    start_date: str,
    end_date: str,
    n_sessions: int,
    run_prefix: str = "run",
    macro_panel: dict[str, pd.Series] | None = None,
    missing_open_policy: MissingOpenPolicy = "expire",
    equity_source: str = "panel_dataframe",
    benchmark_source: str = "S&P 500 (^GSPC, price-only)",
    live_only_signals_not_used: list[str] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build versioned v2 provenance metadata shared by backtest and arena artifacts."""
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    commit = _get_git_commit()
    short_sha = commit[:8] if commit != "unknown" else "nogit"
    eff_run_id = run_id or f"{run_prefix}-{now_dt.strftime('%Y%m%dT%H%M%SZ')}-{short_sha}"

    panel_dates: list[pd.Timestamp] = []
    for df in panel.values():
        if df is not None and not df.empty:
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            panel_dates.append(idx.min())
            panel_dates.append(idx.max())

    panel_start = min(panel_dates).strftime("%Y-%m-%d") if panel_dates else ""
    panel_end = max(panel_dates).strftime("%Y-%m-%d") if panel_dates else ""
    bench_ok = bool(benchmark_df is not None and not benchmark_df.empty)
    macro_syms = sorted(macro_panel.keys()) if macro_panel else []

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": eff_run_id,
        "generated_at": now_iso,
        "git_commit": commit,
        "date_range": {
            "start_date": start_date,
            "end_date": end_date,
            "n_sessions": int(n_sessions),
        },
        "effective_config": _serialize_effective_config(config),
        "data_sources": {
            "equity_panel": equity_source,
            "benchmark": benchmark_source if bench_ok else "unavailable",
            "macro_panel": f"loaded ({len(macro_syms)} symbols)" if macro_syms else "not_loaded",
        },
        "coverage_status": {
            "universe_symbols_loaded": len(panel),
            "panel_start_date": panel_start,
            "panel_end_date": panel_end,
            "benchmark_available": bench_ok,
            "macro_symbols_loaded": macro_syms,
            "missing_open_policy": missing_open_policy,
            "stop_evaluation_timing": STOP_EVALUATION_TIMING,
            "live_only_signals_not_used_in_backtest": list(
                live_only_signals_not_used
                if live_only_signals_not_used is not None
                else ["rss_news_sentiment"]
            ),
        },
        "formulas": dict(METRICS_FORMULA_SPEC),
    }


@dataclass(frozen=True)
class StopLossPolicy:
    """Policy controlling close-evaluated Chandelier trailing stops (never intraday)."""

    enabled: bool = True
    stop_loss_pct: float = 0.25
    atr_mult: float = 4.5
    cooldown_days: int = 15
    evaluation_timing: str = STOP_EVALUATION_TIMING


@dataclass(frozen=True)
class RebalanceOrderPolicy:
    """Policy controlling minimum trade thresholds, drift bands, and order labels."""

    min_order_dollars_floor: float = 15.0
    min_order_equity_pct: float = 0.005
    rebalance_band_pct: float = 0.03
    use_band_for_existing: bool = True
    exit_reason: str = "REBALANCE_EXIT"
    trim_reason: str = "REBALANCE_TRIM"
    buy_reason: str = "REBALANCE_BUY"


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
    signal_date: str = ""
    order_id: str = ""
    stop_trigger_price: float | None = None
    stop_evaluation_timing: str | None = None
    retries_left: int = 0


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
    *,
    total_orders: int = 0,
    total_fills: int = 0,
    closed_trades: int | None = None,
) -> BacktestMetrics:
    """Compute canonical performance/risk metrics (252d, rf=0, all-obs Sortino) with explicit nulls."""
    all_null_reasons = {
        "cagr": "empty_or_all_nan_equity_curve",
        "total_return": "empty_or_all_nan_equity_curve",
        "ann_vol": "empty_or_all_nan_equity_curve",
        "sharpe": "empty_or_all_nan_equity_curve",
        "sortino": "empty_or_all_nan_equity_curve",
        "max_drawdown": "empty_or_all_nan_equity_curve",
        "calmar": "empty_or_all_nan_equity_curve",
        "annual_turnover": "empty_or_all_nan_equity_curve",
        "win_rate": "empty_or_all_nan_equity_curve",
        "profit_factor": "empty_or_all_nan_equity_curve",
    }
    if equity_curve is None or equity_curve.empty:
        return BacktestMetrics(
            name=name,
            start_date="",
            end_date="",
            cagr=None,
            total_return=None,
            ann_vol=None,
            sharpe=None,
            sortino=None,
            max_drawdown=None,
            calmar=None,
            annual_turnover=None,
            total_trades=0,
            win_rate=None,
            profit_factor=None,
            annual_returns={},
            total_orders=int(total_orders),
            total_fills=int(total_fills),
            closed_trades=0 if closed_trades is None else int(closed_trades),
            metric_status="INSUFFICIENT_DATA",
            null_reasons=all_null_reasons,
        )

    eq = pd.to_numeric(equity_curve, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if eq.empty:
        return BacktestMetrics(
            name=name,
            start_date="",
            end_date="",
            cagr=None,
            total_return=None,
            ann_vol=None,
            sharpe=None,
            sortino=None,
            max_drawdown=None,
            calmar=None,
            annual_turnover=None,
            total_trades=0,
            win_rate=None,
            profit_factor=None,
            annual_returns={},
            total_orders=int(total_orders),
            total_fills=int(total_fills),
            closed_trades=0 if closed_trades is None else int(closed_trades),
            metric_status="INSUFFICIENT_DATA",
            null_reasons=all_null_reasons,
        )

    idx = pd.DatetimeIndex(eq.index)
    eq.index = idx
    null_reasons: dict[str, str] = {}

    start_date = idx[0].strftime("%Y-%m-%d")
    end_date = idx[-1].strftime("%Y-%m-%d")
    start_val = float(eq.iloc[0])
    end_val = float(eq.iloc[-1])
    n_obs = len(eq)

    total_trades = len(trades)
    if closed_trades is not None:
        closed_count = int(closed_trades)
    else:
        closed_count = sum(1 for t in trades if bool(t.get("is_full_exit", True)))

    if total_trades > 0:
        wins = [t for t in trades if float(t.get("pnl", 0.0)) > 0.0]
        gross_profit = sum(float(t["pnl"]) for t in trades if float(t.get("pnl", 0.0)) > 0.0)
        gross_loss = abs(sum(float(t["pnl"]) for t in trades if float(t.get("pnl", 0.0)) < 0.0))
        win_rate: float | None = float(len(wins) / total_trades)
        if gross_loss > 1e-12:
            profit_factor: float | None = float(gross_profit / gross_loss)
        else:
            profit_factor = None
            null_reasons["profit_factor"] = "no_losing_trades_zero_gross_loss"
    else:
        win_rate = None
        profit_factor = None
        null_reasons["win_rate"] = "no_closed_or_sell_trades"
        null_reasons["profit_factor"] = "no_closed_or_sell_trades"

    if n_obs < 2:
        total_return: float | None = 0.0 if start_val > 0.0 else None
        if total_return is None:
            null_reasons["total_return"] = "non_positive_start_nav"
        max_drawdown: float | None = 0.0 if start_val > 0.0 else None
        if max_drawdown is None:
            null_reasons["max_drawdown"] = "non_positive_start_nav"
        null_reasons["cagr"] = "insufficient_sessions_lt_2"
        null_reasons["ann_vol"] = "insufficient_returns_lt_2"
        null_reasons["sharpe"] = "insufficient_returns_lt_2"
        null_reasons["sortino"] = "insufficient_returns_lt_1"
        null_reasons["calmar"] = "zero_max_drawdown"
        null_reasons["annual_turnover"] = "insufficient_sessions_lt_2"
        return BacktestMetrics(
            name=name,
            start_date=start_date,
            end_date=end_date,
            cagr=None,
            total_return=total_return,
            ann_vol=None,
            sharpe=None,
            sortino=None,
            max_drawdown=max_drawdown,
            calmar=None,
            annual_turnover=None,
            total_trades=int(total_trades),
            win_rate=win_rate,
            profit_factor=profit_factor,
            annual_returns={},
            total_orders=int(total_orders),
            total_fills=int(total_fills),
            closed_trades=int(closed_count),
            metric_status="INSUFFICIENT_DATA",
            null_reasons=null_reasons,
        )

    n_periods = n_obs - 1
    if start_val > 0.0:
        total_return = float(end_val / start_val - 1.0)
    else:
        total_return = None
        null_reasons["total_return"] = "non_positive_start_nav"

    if start_val > 0.0 and end_val > 0.0:
        cagr: float | None = float((end_val / start_val) ** (252.0 / float(n_periods)) - 1.0)
    else:
        cagr = None
        null_reasons["cagr"] = "non_positive_nav"

    rets = eq.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    mean_ann: float | None = float(rets.mean() * 252.0) if len(rets) > 0 else None

    if len(rets) > 1:
        ann_vol: float | None = float(rets.std(ddof=1) * math.sqrt(252.0))
    else:
        ann_vol = None
        null_reasons["ann_vol"] = "insufficient_returns_lt_2"

    if ann_vol is not None and mean_ann is not None and ann_vol > 1e-12:
        sharpe: float | None = float(mean_ann / ann_vol)
    elif ann_vol is None:
        sharpe = None
        null_reasons["sharpe"] = "insufficient_returns_lt_2"
    else:
        sharpe = None
        null_reasons["sharpe"] = "zero_return_volatility"

    if len(rets) > 0 and mean_ann is not None:
        downside = np.minimum(0.0, rets.to_numpy(dtype=float))
        downside_dev = float(math.sqrt(np.mean(downside * downside) * 252.0))
        if downside_dev > 1e-12:
            sortino: float | None = float(mean_ann / downside_dev)
        else:
            sortino = None
            null_reasons["sortino"] = "zero_downside_deviation"
    else:
        sortino = None
        null_reasons["sortino"] = "insufficient_returns_lt_1"

    cummax = eq.cummax().replace(0.0, np.nan)
    drawdown = (eq / cummax - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
    if not drawdown.empty:
        max_drawdown = float(drawdown.min())
    else:
        max_drawdown = None
        null_reasons["max_drawdown"] = "non_positive_nav_peak"

    if cagr is None:
        calmar: float | None = None
        null_reasons["calmar"] = "undefined_cagr"
    elif max_drawdown is None or abs(max_drawdown) <= 1e-12:
        calmar = None
        null_reasons["calmar"] = "zero_max_drawdown"
    else:
        calmar = float(cagr / abs(max_drawdown))

    avg_equity = float(eq.mean())
    years = max(1.0 / 252.0, float(n_periods) / 252.0)
    # One-way annualized turnover = (buys + sells) / (2 * avg_equity * years)
    if avg_equity > 0.0:
        annual_turnover: float | None = float(0.5 * turnover_dollars / (avg_equity * years))
    else:
        annual_turnover = None
        null_reasons["annual_turnover"] = "non_positive_avg_nav"

    annual_returns: dict[str, float] = {}
    prev_end = start_val
    for year, grp in eq.groupby(eq.index.year):
        yr_end = float(grp.iloc[-1])
        if prev_end > 0.0:
            annual_returns[str(year)] = float(yr_end / prev_end - 1.0)
        prev_end = yr_end

    metric_status = "DEGENERATE_SERIES" if (ann_vol is not None and ann_vol <= 1e-12) else "OK"

    return BacktestMetrics(
        name=name,
        start_date=start_date,
        end_date=end_date,
        cagr=cagr,
        total_return=total_return,
        ann_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        annual_turnover=annual_turnover,
        total_trades=int(total_trades),
        win_rate=win_rate,
        profit_factor=profit_factor,
        annual_returns=annual_returns,
        total_orders=int(total_orders),
        total_fills=int(total_fills),
        closed_trades=int(closed_count),
        metric_status=metric_status,
        null_reasons=null_reasons,
    )


def _resolve_warmup_date(
    clean_panel: dict[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    min_history_days: int,
    use_warmup: bool,
) -> pd.Timestamp:
    """Resolve simulation warmup start date consistently across strategies."""
    if not use_warmup:
        return calendar[0]
    ready_dates: list[pd.Timestamp] = []
    for df in clean_panel.values():
        if len(df) >= min_history_days:
            ready_dates.append(pd.Timestamp(df.index[min_history_days - 1]))
    ready_dates.sort()
    if ready_dates:
        warmup_idx = min(30, len(ready_dates)) - 1
        return ready_dates[warmup_idx]
    return calendar[0]


def _evaluate_close_stops(
    positions: dict[str, _SimPosition],
    clean_panel: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    day_idx: int,
    stop_policy: StopLossPolicy,
    eff_stop_pct: float,
    cooldown_until: dict[str, int],
    order_seq_fn: Callable[[], str],
    missing_open_policy: MissingOpenPolicy,
) -> tuple[list[_QueuedOrder], set[str]]:
    """Evaluate Chandelier trailing stops at daily close[t] (NOT intraday); fill earliest at open[t+1]."""
    if not stop_policy.enabled:
        return [], set()

    dt_str = dt.strftime("%Y-%m-%d")
    orders: list[_QueuedOrder] = []
    stopped_syms: set[str] = set()
    for sym, pos in positions.items():
        df_slice = _slice_as_of(clean_panel[sym], dt)
        atr_20 = _compute_atr_20(df_slice)
        stop_dist = max(stop_policy.atr_mult * atr_20, eff_stop_pct * pos.peak_price)
        stop_level = pos.peak_price - stop_dist
        if pos.last_price < stop_level:
            orders.append(
                _QueuedOrder(
                    side="SELL",
                    symbol=sym,
                    quantity=pos.quantity,
                    reason="STOP_LOSS",
                    signal_date=dt_str,
                    order_id=order_seq_fn(),
                    stop_trigger_price=float(stop_level),
                    stop_evaluation_timing=stop_policy.evaluation_timing,
                    retries_left=1 if missing_open_policy == "retry_next_session" else 0,
                )
            )
            cooldown_until[sym] = day_idx + stop_policy.cooldown_days
            stopped_syms.add(sym)
    return orders, stopped_syms


def _build_rebalance_orders(
    *,
    target_weights: dict[str, float],
    positions: dict[str, _SimPosition],
    stopped_syms: set[str],
    clean_panel: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    equity: float,
    order_policy: RebalanceOrderPolicy,
    timing_by_sym: dict[str, float] | None,
    order_seq_fn: Callable[[], str],
    missing_open_policy: MissingOpenPolicy,
) -> list[_QueuedOrder]:
    """Build rebalance SELL exits, SELL trims, and BUY orders (always sells before buys)."""
    dt_str = dt.strftime("%Y-%m-%d")
    retries = 1 if missing_open_policy == "retry_next_session" else 0
    sell_orders: list[_QueuedOrder] = []
    buy_orders: list[_QueuedOrder] = []

    for sym, pos in positions.items():
        if sym in stopped_syms:
            continue
        if sym not in target_weights:
            sell_orders.append(
                _QueuedOrder(
                    side="SELL",
                    symbol=sym,
                    quantity=pos.quantity,
                    reason=order_policy.exit_reason,
                    signal_date=dt_str,
                    order_id=order_seq_fn(),
                    retries_left=retries,
                )
            )

    min_order_dollars = max(
        order_policy.min_order_dollars_floor,
        order_policy.min_order_equity_pct * equity,
    )
    band_dollars = order_policy.rebalance_band_pct * equity

    for sym, w in target_weights.items():
        close_px = _get_price_at(clean_panel[sym], dt, "close")
        if close_px is None:
            continue
        target_val = equity * w
        cur_pos = positions.get(sym)
        cur_val = (cur_pos.quantity * close_px) if cur_pos is not None else 0.0
        diff_val = target_val - cur_val

        if (
            order_policy.use_band_for_existing
            and cur_pos is not None
            and abs(diff_val) < max(min_order_dollars, band_dollars)
        ):
            continue

        if diff_val < -min_order_dollars and cur_pos is not None:
            trim_qty = min(cur_pos.quantity, abs(diff_val) / close_px)
            if trim_qty > 1e-9:
                sell_orders.append(
                    _QueuedOrder(
                        side="SELL",
                        symbol=sym,
                        quantity=trim_qty,
                        reason=order_policy.trim_reason,
                        signal_date=dt_str,
                        order_id=order_seq_fn(),
                        retries_left=retries,
                    )
                )
        elif diff_val > min_order_dollars:
            add_qty = diff_val / close_px
            if add_qty > 1e-9:
                buy_orders.append(
                    _QueuedOrder(
                        side="BUY",
                        symbol=sym,
                        quantity=add_qty,
                        reason=order_policy.buy_reason,
                        entry_timing_score=(timing_by_sym.get(sym, 0.0) if timing_by_sym else 0.0),
                        signal_date=dt_str,
                        order_id=order_seq_fn(),
                        retries_left=retries,
                    )
                )

    return [*sell_orders, *buy_orders]


def _execute_pending_orders_detailed(
    orders: list[_QueuedOrder],
    dt: pd.Timestamp,
    clean_panel: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    positions: dict[str, _SimPosition],
    cash: float,
    slip: float,
    trades: list[dict[str, Any]],
    *,
    orders_log: list[SimulationOrderRecord] | None = None,
    fills_log: list[SimulationFillRecord] | None = None,
    missing_open_policy: MissingOpenPolicy = "expire",
    fill_seq_fn: Callable[[], str] | None = None,
) -> tuple[float, float, list[_QueuedOrder], float, float]:
    """Execute next-day-open orders (sells before buys) with explicit missing-open policy and audit logs."""
    dt_str = dt.strftime("%Y-%m-%d")
    turnover = 0.0
    total_fees = 0.0
    total_slip_usd = 0.0
    carried_orders: list[_QueuedOrder] = []
    slip_bps = slip * 10_000.0
    local_fill_counter = 0

    def _next_fill_id() -> str:
        nonlocal local_fill_counter
        if fill_seq_fn is not None:
            return fill_seq_fn()
        local_fill_counter += 1
        return f"SIM-FILL-{local_fill_counter:06d}"

    def _record_order(order: _QueuedOrder, status: str, status_reason: str) -> None:
        if orders_log is None:
            return
        orders_log.append(
            SimulationOrderRecord(
                order_id=order.order_id or f"SIM-ORD-{dt_str}-{order.symbol}-{order.side}",
                symbol=order.symbol,
                side=order.side,
                requested_qty=float(order.quantity),
                signal_date=order.signal_date,
                target_execution_date=dt_str,
                reason=order.reason,
                status=status,
                status_reason=status_reason,
                stop_trigger_price=order.stop_trigger_price,
                stop_evaluation_timing=order.stop_evaluation_timing,
            )
        )

    def _handle_missing_open(order: _QueuedOrder) -> None:
        if missing_open_policy == "retry_next_session" and order.retries_left > 0:
            _record_order(order, "CARRIED", "missing_open_retry_next_session")
            carried_orders.append(
                _QueuedOrder(
                    side=order.side,
                    symbol=order.symbol,
                    quantity=order.quantity,
                    reason=order.reason,
                    entry_timing_score=order.entry_timing_score,
                    signal_date=order.signal_date,
                    order_id=order.order_id,
                    stop_trigger_price=order.stop_trigger_price,
                    stop_evaluation_timing=order.stop_evaluation_timing,
                    retries_left=order.retries_left - 1,
                )
            )
        elif missing_open_policy == "reject":
            _record_order(order, "REJECTED_MISSING_OPEN", "missing_or_invalid_open_price")
        else:
            _record_order(order, "EXPIRED_MISSING_OPEN", "missing_or_invalid_open_price")

    sells = [o for o in orders if o.side == "SELL"]
    buys = [o for o in orders if o.side == "BUY"]

    for order in sells:
        pos = positions.get(order.symbol)
        if pos is None or pos.quantity <= 0.0:
            _record_order(order, "SKIPPED_NO_POSITION", "no_open_position")
            continue
        open_px = _get_price_at(clean_panel[order.symbol], dt, "open")
        if open_px is None:
            _handle_missing_open(order)
            continue

        sell_qty = min(order.quantity, pos.quantity)
        if sell_qty <= 1e-9:
            _record_order(order, "SKIPPED_ZERO_QTY", "quantity_below_epsilon")
            continue

        fill_price = open_px * (1.0 - slip)
        notional = sell_qty * fill_price
        fee = compute_sell_reg_fee(sell_qty, fill_price)
        proceeds = notional - fee

        cash += proceeds
        turnover += notional
        total_fees += fee
        total_slip_usd += sell_qty * (open_px - fill_price)

        rem_qty = pos.quantity - sell_qty
        is_full_exit = rem_qty <= 1e-9
        cost_basis = sell_qty * pos.avg_cost
        pnl = proceeds - cost_basis
        ret_pct = (fill_price / pos.avg_cost - 1.0) if pos.avg_cost > 0.0 else 0.0
        fill_id = _next_fill_id()
        oid = order.order_id or f"SIM-ORD-{dt_str}-{order.symbol}-{order.side}"

        if fills_log is not None:
            fills_log.append(
                SimulationFillRecord(
                    fill_id=fill_id,
                    order_id=oid,
                    symbol=order.symbol,
                    side="SELL",
                    quantity=float(sell_qty),
                    signal_date=order.signal_date,
                    execution_date=dt_str,
                    open_price=float(open_px),
                    fill_price=float(fill_price),
                    slippage_bps=float(slip_bps),
                    fee=float(fee),
                    notional=float(notional),
                    reason=order.reason,
                )
            )
        _record_order(
            order,
            "FILLED" if sell_qty + 1e-9 >= order.quantity else "PARTIAL",
            "filled_at_next_open",
        )

        trades.append(
            {
                "symbol": order.symbol,
                "sector": pos.sector,
                "entry_date": pos.entry_date,
                "exit_date": dt_str,
                "signal_date": order.signal_date,
                "order_id": oid,
                "fill_id": fill_id,
                "quantity": float(sell_qty),
                "entry_price": float(pos.avg_cost),
                "exit_price": float(fill_price),
                "fee": float(fee),
                "pnl": float(pnl),
                "return_pct": float(ret_pct),
                "reason": order.reason,
                "is_full_exit": bool(is_full_exit),
                "stop_trigger_price": order.stop_trigger_price,
                "stop_evaluation_timing": order.stop_evaluation_timing,
                "entry_timing_score": float(pos.entry_timing_score),
            }
        )

        if is_full_exit:
            del positions[order.symbol]
        else:
            pos.quantity = rem_qty

    cash_exhausted = False
    for order in buys:
        if cash_exhausted or cash <= 1.0:
            cash_exhausted = True
            _record_order(order, "SKIPPED_NO_CASH", "cash_below_min_threshold")
            continue
        open_px = _get_price_at(clean_panel[order.symbol], dt, "open")
        if open_px is None:
            _handle_missing_open(order)
            continue

        fill_price = open_px * (1.0 + slip)
        if fill_price <= 0.0:
            _record_order(order, "REJECTED_INVALID_PRICE", "non_positive_fill_price")
            continue
        buy_qty = min(order.quantity, cash / fill_price)
        if buy_qty <= 1e-9:
            _record_order(order, "SKIPPED_ZERO_QTY", "quantity_below_epsilon")
            continue

        notional = buy_qty * fill_price
        cash -= notional
        turnover += notional
        total_slip_usd += buy_qty * (fill_price - open_px)

        fill_id = _next_fill_id()
        oid = order.order_id or f"SIM-ORD-{dt_str}-{order.symbol}-{order.side}"
        if fills_log is not None:
            fills_log.append(
                SimulationFillRecord(
                    fill_id=fill_id,
                    order_id=oid,
                    symbol=order.symbol,
                    side="BUY",
                    quantity=float(buy_qty),
                    signal_date=order.signal_date,
                    execution_date=dt_str,
                    open_price=float(open_px),
                    fill_price=float(fill_price),
                    slippage_bps=float(slip_bps),
                    fee=0.0,
                    notional=float(notional),
                    reason=order.reason,
                )
            )
        _record_order(
            order,
            "FILLED" if buy_qty + 1e-9 >= order.quantity else "PARTIAL",
            "filled_at_next_open",
        )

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

    return cash, turnover, carried_orders, total_fees, total_slip_usd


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
    new_cash, turnover, _, _, _ = _execute_pending_orders_detailed(
        orders=orders,
        dt=dt,
        clean_panel=clean_panel,
        sector_map=sector_map,
        positions=positions,
        cash=cash,
        slip=slip,
        trades=trades,
        missing_open_policy="expire",
    )
    return new_cash, turnover


def run_portfolio_simulation(
    *,
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    sector_map: dict[str, str],
    config: StrategyConfig,
    target_weights_fn: Callable[
        [pd.Timestamp, int, dict[str, pd.DataFrame], set[str], AdaptiveQuantLearner | None],
        tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None],
    ],
    name: str,
    rebalance_mode: Literal["every_n_days", "monthly_calendar_change"] = "every_n_days",
    rebalance_every_n_days: int | None = None,
    use_warmup: bool = True,
    stop_policy: StopLossPolicy | None = None,
    order_policy: RebalanceOrderPolicy | None = None,
    slippage_bps: float | None = None,
    annual_drag: float = 0.0,
    start_date: str | None = None,
    end_date: str | None = None,
    enable_learning: bool = False,
    missing_open_policy: MissingOpenPolicy = "expire",
) -> dict[str, Any]:
    """Canonical daily next-open portfolio simulation engine shared by backtest, Arena, and EW baseline."""
    for sym in panel:
        assert_tradable_equity(sym)

    clean_panel = {sym: _normalize_df(df) for sym, df in panel.items() if not df.empty}
    clean_bench = (
        _normalize_df(benchmark_df)
        if (benchmark_df is not None and not benchmark_df.empty)
        else None
    )
    learner = AdaptiveQuantLearner(config) if enable_learning else None
    eff_stop_policy = stop_policy if stop_policy is not None else StopLossPolicy(
        enabled=True,
        stop_loss_pct=config.stop_loss_min_pct,
        atr_mult=config.stop_loss_atr_mult,
        cooldown_days=config.cooldown_days,
    )
    eff_order_policy = order_policy if order_policy is not None else RebalanceOrderPolicy(
        rebalance_band_pct=config.rebalance_band_pct,
    )
    reb_days = (
        int(rebalance_every_n_days)
        if rebalance_every_n_days is not None
        else int(config.rebalance_every_n_days)
    )

    calendar = _build_calendar(clean_panel, clean_bench)
    if calendar.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics(
                name, empty_series, [], 0.0, total_orders=0, total_fills=0, closed_trades=0
            ),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "exposure_curve": empty_series,
            "cash_curve": empty_series,
            "trades": [],
            "orders": [],
            "fills": [],
            "turnover_dollars": 0.0,
            "realized_costs": {"fees_usd": 0.0, "slippage_usd": 0.0, "total_usd": 0.0},
            "missing_open_policy": missing_open_policy,
            "stop_evaluation_timing": eff_stop_policy.evaluation_timing if eff_stop_policy.enabled else "disabled",
            "learner_state": learner.state if learner is not None else None,
            "postmortems": [],
            "learning_events": [],
        }

    warmup_date = _resolve_warmup_date(
        clean_panel=clean_panel,
        calendar=calendar,
        min_history_days=config.min_history_days,
        use_warmup=use_warmup,
    )
    eff_start = pd.Timestamp(start_date) if start_date is not None else warmup_date
    eff_end = pd.Timestamp(end_date) if end_date is not None else calendar[-1]
    sim_dates = calendar[(calendar >= eff_start) & (calendar <= eff_end)]

    if sim_dates.empty:
        empty_series = pd.Series(dtype=float)
        return {
            "metrics": compute_metrics(
                name, empty_series, [], 0.0, total_orders=0, total_fills=0, closed_trades=0
            ),
            "equity_curve": empty_series,
            "drawdown_curve": empty_series,
            "exposure_curve": empty_series,
            "cash_curve": empty_series,
            "trades": [],
            "orders": [],
            "fills": [],
            "turnover_dollars": 0.0,
            "realized_costs": {"fees_usd": 0.0, "slippage_usd": 0.0, "total_usd": 0.0},
            "missing_open_policy": missing_open_policy,
            "stop_evaluation_timing": eff_stop_policy.evaluation_timing if eff_stop_policy.enabled else "disabled",
            "learner_state": learner.state if learner is not None else None,
            "postmortems": [],
            "learning_events": [],
        }

    slip = (slippage_bps if slippage_bps is not None else config.base_slippage_bps) / 10_000.0
    daily_drag_factor = max(0.0, 1.0 - annual_drag / 252.0) if annual_drag > 0.0 else 1.0

    cash = float(config.initial_capital)
    positions: dict[str, _SimPosition] = {}
    pending_orders: list[_QueuedOrder] = []
    cooldown_until: dict[str, int] = {}
    trades: list[dict[str, Any]] = []
    orders_log: list[SimulationOrderRecord] = []
    fills_log: list[SimulationFillRecord] = []
    turnover_dollars = 0.0
    total_fees_usd = 0.0
    total_slip_usd = 0.0
    last_rebal_idx: int | None = None
    prev_month: tuple[int, int] | None = None

    pending_stops: list[dict[str, Any]] = []
    postmortems: list[TradePostMortem] = []
    learning_events: list[LearningEvent] = []
    trade_seq = 0
    order_seq = 0
    fill_seq = 0
    latest_sector_weak: dict[str, bool] = {}

    equity_points: list[float] = []
    exposure_points: list[float] = []
    cash_points: list[float] = []
    date_points: list[pd.Timestamp] = []

    def _next_order_id() -> str:
        nonlocal order_seq
        order_seq += 1
        return f"SIM-ORD-{order_seq:06d}"

    def _next_fill_id() -> str:
        nonlocal fill_seq
        fill_seq += 1
        return f"SIM-FILL-{fill_seq:06d}"

    for i, dt in enumerate(sim_dates):
        if pending_orders:
            prev_trade_count = len(trades)
            cash, traded, carried, fees_usd, slip_usd = _execute_pending_orders_detailed(
                orders=pending_orders,
                dt=dt,
                clean_panel=clean_panel,
                sector_map=sector_map,
                positions=positions,
                cash=cash,
                slip=slip,
                trades=trades,
                orders_log=orders_log,
                fills_log=fills_log,
                missing_open_policy=missing_open_policy,
                fill_seq_fn=_next_fill_id,
            )
            turnover_dollars += traded
            total_fees_usd += fees_usd
            total_slip_usd += slip_usd
            pending_orders = carried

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

        positions_value = sum(pos.quantity * pos.last_price for pos in positions.values())
        equity = cash + positions_value
        gross_exposure = (positions_value / equity) if equity > 0.0 else 0.0
        date_points.append(dt)
        equity_points.append(float(equity))
        exposure_points.append(float(gross_exposure))
        cash_points.append(float(cash))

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

        # 1. Close-evaluated Chandelier trailing stops (executed next session open)
        eff_stop_pct = (
            learner.state.dynamic_stop_pct if learner is not None else eff_stop_policy.stop_loss_pct
        )
        stop_orders, stopped_syms = _evaluate_close_stops(
            positions=positions,
            clean_panel=clean_panel,
            dt=dt,
            day_idx=i,
            stop_policy=eff_stop_policy,
            eff_stop_pct=eff_stop_pct,
            cooldown_until=cooldown_until,
            order_seq_fn=_next_order_id,
            missing_open_policy=missing_open_policy,
        )
        if stop_orders:
            pending_orders.extend(stop_orders)

        # 2. Check rebalance schedule
        if rebalance_mode == "monthly_calendar_change":
            cur_month = (dt.year, dt.month)
            should_rebalance = prev_month is None or cur_month != prev_month
            if should_rebalance:
                prev_month = cur_month
        else:
            should_rebalance = last_rebal_idx is None or (i - last_rebal_idx) >= reb_days
            if should_rebalance:
                last_rebal_idx = i

        if should_rebalance:
            active_holdings = set(positions.keys()) - stopped_syms
            raw_targets, timing_by_sym, sector_weak = target_weights_fn(
                dt, i, clean_panel, active_holdings, learner
            )
            if sector_weak is not None:
                latest_sector_weak = sector_weak

            if raw_targets:
                target_weights = {
                    sym: w
                    for sym, w in raw_targets.items()
                    if sym not in stopped_syms and cooldown_until.get(sym, -1) <= i
                }
                reb_orders = _build_rebalance_orders(
                    target_weights=target_weights,
                    positions=positions,
                    stopped_syms=stopped_syms,
                    clean_panel=clean_panel,
                    dt=dt,
                    equity=equity,
                    order_policy=eff_order_policy,
                    timing_by_sym=timing_by_sym,
                    order_seq_fn=_next_order_id,
                    missing_open_policy=missing_open_policy,
                )
                pending_orders.extend(reb_orders)

    idx_out = pd.DatetimeIndex(date_points)
    equity_curve = pd.Series(equity_points, index=idx_out, dtype=float)
    drawdown_curve = equity_curve / equity_curve.cummax() - 1.0
    exposure_curve = pd.Series(exposure_points, index=idx_out, dtype=float)
    cash_curve = pd.Series(cash_points, index=idx_out, dtype=float)
    closed_count = sum(1 for t in trades if bool(t.get("is_full_exit", True)))

    metrics = compute_metrics(
        name,
        equity_curve,
        trades,
        turnover_dollars,
        total_orders=len(orders_log),
        total_fills=len(fills_log),
        closed_trades=closed_count,
    )
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "exposure_curve": exposure_curve,
        "cash_curve": cash_curve,
        "trades": trades,
        "orders": [asdict(o) for o in orders_log],
        "fills": [asdict(f) for f in fills_log],
        "turnover_dollars": float(turnover_dollars),
        "realized_costs": {
            "fees_usd": float(total_fees_usd),
            "slippage_usd": float(total_slip_usd),
            "total_usd": float(total_fees_usd + total_slip_usd),
        },
        "missing_open_policy": missing_open_policy,
        "stop_evaluation_timing": eff_stop_policy.evaluation_timing if eff_stop_policy.enabled else "disabled",
        "learner_state": learner.state if learner is not None else None,
        "postmortems": postmortems,
        "learning_events": learning_events,
    }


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
    missing_open_policy: MissingOpenPolicy = "expire",
) -> dict[str, Any]:
    """Run causal daily Hybrid simulation via the canonical portfolio simulation engine."""
    strategy = HybridEquityAlphaStrategy(config)

    def _target_fn(
        dt: pd.Timestamp,
        _day_idx: int,
        clean_panel: dict[str, pd.DataFrame],
        active_holdings: set[str],
        learner: AdaptiveQuantLearner | None,
    ) -> tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None]:
        target = strategy.compute_signals(
            as_of_date=dt,
            panel=clean_panel,
            sector_map=sector_map,
            current_holdings=active_holdings,
            learner_state=(learner.state if learner is not None else None),
        )
        timing_by_sym: dict[str, float] = {}
        sector_mom: dict[str, list[float]] = {}
        for sig in target.signals:
            timing_by_sym[sig.symbol] = float(sig.timing_score)
            sector_mom.setdefault(sig.sector, []).append(float(sig.mom_score))
        sector_weak = {
            sec: (sum(vals) / float(len(vals)) < 0.0)
            for sec, vals in sector_mom.items()
            if vals
        }
        return target.weights, timing_by_sym, sector_weak

    return run_portfolio_simulation(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        target_weights_fn=_target_fn,
        name=name,
        rebalance_mode="every_n_days",
        rebalance_every_n_days=config.rebalance_every_n_days,
        use_warmup=True,
        stop_policy=StopLossPolicy(
            enabled=True,
            stop_loss_pct=config.stop_loss_min_pct,
            atr_mult=config.stop_loss_atr_mult,
            cooldown_days=config.cooldown_days,
        ),
        order_policy=RebalanceOrderPolicy(
            min_order_dollars_floor=15.0,
            min_order_equity_pct=0.005,
            rebalance_band_pct=config.rebalance_band_pct,
            use_band_for_existing=True,
            exit_reason="REBALANCE_EXIT",
            trim_reason="REBALANCE_TRIM",
            buy_reason="REBALANCE_BUY",
        ),
        slippage_bps=slippage_bps,
        annual_drag=annual_drag,
        start_date=start_date,
        end_date=end_date,
        enable_learning=enable_learning,
        missing_open_policy=missing_open_policy,
    )


def run_equal_weight_stock_baseline(
    panel: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    config: StrategyConfig,
    start_date: str | None = None,
    end_date: str | None = None,
    benchmark_df: pd.DataFrame | None = None,
    missing_open_policy: MissingOpenPolicy = "expire",
) -> dict[str, Any]:
    """Monthly equal-weight baseline across all tradable individual stocks (zero ETFs)."""
    label = f"Equal-Weight Stocks ({sum(1 for df in panel.values() if not df.empty)})"

    def _target_fn(
        dt: pd.Timestamp,
        _day_idx: int,
        clean_panel: dict[str, pd.DataFrame],
        _active_holdings: set[str],
        _learner: AdaptiveQuantLearner | None,
    ) -> tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None]:
        from quantbot.strategies import compute_equal_weight_eligible_weights

        weights, _ = compute_equal_weight_eligible_weights(
            as_of_date=dt,
            panel=clean_panel,
            min_price=config.min_price,
            target_gross=1.0,
            exact_date_only=True,
        )
        return weights, None, None

    return run_portfolio_simulation(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        target_weights_fn=_target_fn,
        name=label,
        rebalance_mode="monthly_calendar_change",
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=False),
        order_policy=RebalanceOrderPolicy(
            min_order_dollars_floor=1.0,
            min_order_equity_pct=0.0,
            rebalance_band_pct=0.0,
            use_band_for_existing=False,
            exit_reason="EW_EXIT",
            trim_reason="EW_TRIM",
            buy_reason="EW_BUY",
        ),
        slippage_bps=config.base_slippage_bps,
        annual_drag=0.0,
        start_date=start_date,
        end_date=end_date,
        enable_learning=False,
        missing_open_policy=missing_open_policy,
    )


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

    metadata = build_artifact_metadata(
        config=config,
        panel=panel,
        benchmark_df=benchmark_df,
        start_date=base_start,
        end_date=base_end,
        n_sessions=len(base_index),
        run_prefix="backtest",
        missing_open_policy=str(base.get("missing_open_policy", "expire")),  # type: ignore[arg-type]
    )
    payload: dict[str, Any] = {
        **metadata,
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
