"""Causal online adaptive learning engine for factor weights, dynamic stops, and trade post-mortems."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quantbot.config import StrategyConfig
from quantbot.models import LearnerState, LearningEvent, TradePostMortem

FACTOR_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.35, 0.65),
    (0.20, 0.42),
    (0.08, 0.25),
    (0.02, 0.12),
)
STOP_BOUNDS: tuple[float, float] = (0.22, 0.30)
STOP_EXIT_REASONS: tuple[str, ...] = ("STOP_LOSS", "TRAILING_STOP")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_date(date_str: str) -> date | None:
    try:
        return date.fromisoformat(date_str[:10])
    except (TypeError, ValueError):
        return None


def _get_column(df: pd.DataFrame, name: str) -> pd.Series:
    """Delegate OHLCV column lookup to canonical helper in quantbot.strategy."""
    from quantbot.strategy import _get_column as _strategy_get_column

    return _strategy_get_column(df, name)


def _align_ts(idx: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp:
    """Delegate timezone alignment to canonical helper in quantbot.strategy."""
    from quantbot.strategy import _align_ts as _strategy_align_ts

    return _strategy_align_ts(idx, ts)


def _slice_as_of(df: pd.DataFrame, as_of_ts: pd.Timestamp) -> pd.DataFrame:
    """Delegate causal <= as_of_ts truncation to canonical helper in quantbot.strategy."""
    from quantbot.strategy import _slice_as_of as _strategy_slice_as_of

    return _strategy_slice_as_of(df, as_of_ts)


def _centered_percentile_rank(values: list[float]) -> list[float]:
    """Delegate cross-sectional ranking to canonical helper in quantbot.strategy."""
    from quantbot.strategy import _centered_percentile_rank as _strategy_rank

    return _strategy_rank(values)


def _project_factor_weights(weights: np.ndarray) -> tuple[float, float, float, float]:
    """Clip factor weights to FACTOR_BOUNDS and project onto sum-to-one simplex."""
    w = np.array(weights, dtype=float)
    for _ in range(25):
        for j, (lo, hi) in enumerate(FACTOR_BOUNDS):
            w[j] = float(np.clip(w[j], lo, hi))
        diff = 1.0 - float(w.sum())
        if abs(diff) <= 1e-12:
            break
        if diff > 0.0:
            headroom = np.array([max(0.0, FACTOR_BOUNDS[j][1] - w[j]) for j in range(4)], dtype=float)
        else:
            headroom = np.array([max(0.0, w[j] - FACTOR_BOUNDS[j][0]) for j in range(4)], dtype=float)
        hr_sum = float(headroom.sum())
        if hr_sum <= 1e-12:
            break
        step = diff / hr_sum
        if diff > 0.0:
            w += headroom * min(1.0, step)
        else:
            w -= headroom * min(1.0, abs(step))
    for j, (lo, hi) in enumerate(FACTOR_BOUNDS):
        w[j] = float(np.clip(w[j], lo, hi))
    total = float(w.sum())
    if total > 0.0:
        w /= total
    return (float(w[0]), float(w[1]), float(w[2]), float(w[3]))


def _compute_raw_factors_at(
    df_slice: pd.DataFrame,
    min_price: float,
    min_dollar_vol_20d: float,
    min_history_days: int,
) -> tuple[float, float, float, float, float] | None:
    """Compute (mom_raw, trend_raw, stability_raw, timing_raw, current_close) via canonical strategy helper."""
    from quantbot.strategy import compute_hybrid_raw_factors

    factors = compute_hybrid_raw_factors(
        df_slice=df_slice,
        min_price=min_price,
        min_dollar_vol_20d=min_dollar_vol_20d,
        min_history_days=min_history_days,
    )
    if factors is None:
        return None
    return (
        float(factors["mom_raw"]),
        float(factors["trend_raw"]),
        float(factors["stability_raw"]),
        float(factors["timing_raw"]),
        float(factors["close"]),
    )


class AdaptiveQuantLearner:
    """Causal online learner adapting factor weights, trailing stop width, and loss penalties."""

    def __init__(
        self,
        config: StrategyConfig | None = None,
        state: LearnerState | None = None,
    ) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()
        self.state: LearnerState = state if state is not None else self.default_state(self.config)

    @staticmethod
    def default_state(config: StrategyConfig) -> LearnerState:
        """Create initial LearnerState anchored to StrategyConfig priors."""
        pw = tuple(float(w) for w in config.prior_factor_weights)
        if len(pw) != 4:
            pw = (0.50, 0.30, 0.15, 0.05)
        return LearnerState(
            factor_weights=(pw[0], pw[1], pw[2], pw[3]),
            dynamic_stop_pct=float(config.stop_loss_min_pct),
            whipsaw_count=0,
            true_save_count=0,
            total_postmortems=0,
            symbol_loss_streaks={},
            ic_history=[],
            last_learn_date=None,
            updated_at=_utc_now_iso(),
        )

    @staticmethod
    def to_dict(state: LearnerState) -> dict[str, Any]:
        """Serialize LearnerState into a JSON-compatible dictionary."""
        return {
            "factor_weights": [float(w) for w in state.factor_weights],
            "dynamic_stop_pct": float(state.dynamic_stop_pct),
            "whipsaw_count": int(state.whipsaw_count),
            "true_save_count": int(state.true_save_count),
            "total_postmortems": int(state.total_postmortems),
            "symbol_loss_streaks": {
                str(sym): [int(streak), str(dt)]
                for sym, (streak, dt) in state.symbol_loss_streaks.items()
            },
            "ic_history": [[float(x) for x in row] for row in state.ic_history],
            "last_learn_date": state.last_learn_date,
            "updated_at": str(state.updated_at),
        }

    @staticmethod
    def from_dict(data: dict[str, Any], config: StrategyConfig) -> LearnerState:
        """Deserialize LearnerState from a dictionary, falling back to config defaults."""
        base = AdaptiveQuantLearner.default_state(config)
        if not isinstance(data, dict) or not data:
            return base

        fw_raw = data.get("factor_weights", base.factor_weights)
        if isinstance(fw_raw, (list, tuple)) and len(fw_raw) == 4:
            fw = (float(fw_raw[0]), float(fw_raw[1]), float(fw_raw[2]), float(fw_raw[3]))
        else:
            fw = base.factor_weights

        streaks: dict[str, tuple[int, str]] = {}
        raw_streaks = data.get("symbol_loss_streaks", {})
        if isinstance(raw_streaks, dict):
            for sym, pair in raw_streaks.items():
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    streaks[str(sym)] = (int(pair[0]), str(pair[1]))

        ic_hist: list[list[float]] = []
        raw_ic = data.get("ic_history", [])
        if isinstance(raw_ic, list):
            for row in raw_ic:
                if isinstance(row, (list, tuple)) and len(row) == 4:
                    ic_hist.append([float(x) for x in row])

        last_learn = data.get("last_learn_date", None)
        return LearnerState(
            factor_weights=fw,
            dynamic_stop_pct=float(data.get("dynamic_stop_pct", base.dynamic_stop_pct)),
            whipsaw_count=int(data.get("whipsaw_count", 0)),
            true_save_count=int(data.get("true_save_count", 0)),
            total_postmortems=int(data.get("total_postmortems", 0)),
            symbol_loss_streaks=streaks,
            ic_history=ic_hist,
            last_learn_date=str(last_learn) if last_learn is not None else None,
            updated_at=str(data.get("updated_at") or _utc_now_iso()),
        )

    @staticmethod
    def compute_symbol_penalty(state: LearnerState | None, symbol: str, as_of_date: str) -> float:
        """Return exponentially decaying score penalty for symbols with >= 2 recent consecutive losses."""
        if state is None:
            return 0.0
        entry = state.symbol_loss_streaks.get(symbol)
        if entry is None:
            return 0.0
        streak, last_loss_date = entry
        if streak < 2:
            return 0.0
        d_loss = _parse_iso_date(last_loss_date)
        d_asof = _parse_iso_date(as_of_date)
        if d_loss is None or d_asof is None:
            return 0.0
        days = (d_asof - d_loss).days
        if 0 <= days <= 90:
            return float(-0.20 * math.exp(-days / 45.0))
        return 0.0

    def get_symbol_penalty(self, symbol: str, as_of_date: str) -> float:
        """Return decaying symbol penalty using current learner state."""
        return self.compute_symbol_penalty(self.state, symbol, as_of_date)

    def record_closed_trade(
        self,
        trade_id: str,
        symbol: str,
        exit_date: str,
        exit_reason: str,
        pnl: float,
        return_pct: float,
        entry_timing_score: float = 0.0,
        sector_weak: bool = False,
    ) -> TradePostMortem:
        """Record a closed trade, update symbol loss streaks, and classify immediate post-mortem."""
        exit_dt_str = exit_date[:10]
        reason_upper = exit_reason.upper()

        is_stop_exit = reason_upper in STOP_EXIT_REASONS
        if pnl < 0.0 and (is_stop_exit or reason_upper == "REBALANCE_EXIT"):
            prev = self.state.symbol_loss_streaks.get(symbol)
            new_streak = 1
            if prev is not None:
                prev_streak, prev_date = prev
                d_prev = _parse_iso_date(prev_date)
                d_exit = _parse_iso_date(exit_dt_str)
                if d_prev is not None and d_exit is not None:
                    delta_days = (d_exit - d_prev).days
                    if 0 <= delta_days <= 180:
                        new_streak = prev_streak + 1
            self.state.symbol_loss_streaks[symbol] = (new_streak, exit_dt_str)
        elif pnl > 0.0:
            self.state.symbol_loss_streaks[symbol] = (0, exit_dt_str)

        self.state.total_postmortems += 1

        if is_stop_exit:
            category = "PENDING_STOP_EVAL"
            lesson = "Stop ejecutado; pendiente evaluación causal tras 21 días bursátiles."
        elif pnl >= 0.0:
            category = "CLEAN_WINNER"
            lesson = f"Cierre ganador ({return_pct * 100:+.1f}%): tendencia capturada sin sobreoperar."
        elif entry_timing_score < -0.5:
            category = "LATE_MOMENTUM_ENTRY"
            lesson = f"Entrada sobreextendida ({return_pct * 100:+.1f}%): priorizar retrocesos controlados."
        elif sector_weak:
            category = "SECTOR_DRAG"
            lesson = f"Arrastre sectorial ({return_pct * 100:+.1f}%): debilidad relativa del sector."
        else:
            category = "NORMAL_ROTATION_LOSS"
            lesson = f"Salida por rotación ({return_pct * 100:+.1f}%): capital rotado a mayor convicción."

        now_iso = _utc_now_iso()
        self.state.updated_at = now_iso
        return TradePostMortem(
            trade_id=trade_id,
            symbol=symbol,
            exit_date=exit_dt_str,
            exit_reason=exit_reason,
            pnl=float(pnl),
            return_pct=float(return_pct),
            post_21d_return=None,
            category=category,
            lesson=lesson,
            evaluated_at=now_iso,
        )

    def evaluate_matured_stops(
        self,
        as_of_date: str,
        pending_stops: list[dict[str, Any]],
        panel: dict[str, pd.DataFrame],
    ) -> tuple[list[TradePostMortem], list[LearningEvent]]:
        """Causally evaluate stops >= 21 trading bars old and adapt dynamic trailing stop width."""
        as_of_ts = pd.Timestamp(as_of_date)
        as_of_str = as_of_ts.strftime("%Y-%m-%d")
        now_iso = _utc_now_iso()

        matured_postmortems: list[TradePostMortem] = []
        events: list[LearningEvent] = []

        for stop in pending_stops:
            symbol = str(stop.get("symbol", ""))
            exit_date_str = str(stop.get("exit_date", ""))[:10]
            exit_price = float(stop.get("exit_price", 0.0))
            if not symbol or exit_price <= 0.0 or symbol not in panel:
                continue

            df_causal = _slice_as_of(panel[symbol], as_of_ts)
            if df_causal.empty:
                continue

            exit_ts = _align_ts(df_causal.index, pd.Timestamp(exit_date_str))
            as_of_cmp = _align_ts(df_causal.index, as_of_ts)
            bars_between = df_causal.index[(df_causal.index > exit_ts) & (df_causal.index <= as_of_cmp)]
            bars_since = int(len(bars_between))
            if bars_since < 21:
                continue

            c_now = float(_get_column(df_causal, "close").astype(float).iloc[-1])
            if not np.isfinite(c_now) or c_now <= 0.0:
                continue

            post_ret = float(c_now / exit_price - 1.0)
            if post_ret > 0.10:
                category = "STOP_LOSS_WHIPSAW"
                self.state.whipsaw_count += 1
                lesson = (
                    f"Stop prematuro en {symbol}: rebotó {post_ret * 100:+.1f}% tras {bars_since} "
                    "sesiones; ajustar holgura del trailing stop."
                )
            elif post_ret < -0.05:
                category = "TRUE_CRASH_SAVE"
                self.state.true_save_count += 1
                lesson = (
                    f"Stop protector efectivo en {symbol}: evitó caída adicional de "
                    f"{post_ret * 100:.1f}% tras {bars_since} sesiones."
                )
            else:
                category = "STOP_LOSS_NEUTRAL"
                lesson = (
                    f"Stop neutral en {symbol}: variación posterior de {post_ret * 100:+.1f}% "
                    f"tras {bars_since} sesiones."
                )

            self.state.updated_at = now_iso
            matured_postmortems.append(
                TradePostMortem(
                    trade_id=str(stop.get("trade_id", "")),
                    symbol=symbol,
                    exit_date=exit_date_str,
                    exit_reason="STOP_LOSS",
                    pnl=float(stop.get("pnl", 0.0)),
                    return_pct=float(stop.get("return_pct", 0.0)),
                    post_21d_return=post_ret,
                    category=category,
                    lesson=lesson,
                    evaluated_at=now_iso,
                )
            )

            total_stop_evals = self.state.whipsaw_count + self.state.true_save_count
            if total_stop_evals >= 4:
                whip_ratio = self.state.whipsaw_count / float(total_stop_evals)
                old_stop = self.state.dynamic_stop_pct
                new_stop = float(np.clip(0.22 + 0.10 * whip_ratio, STOP_BOUNDS[0], STOP_BOUNDS[1]))
                if abs(new_stop - old_stop) >= 1e-4:
                    self.state.dynamic_stop_pct = new_stop
                    self.state.updated_at = now_iso
                    details = {
                        "symbol": symbol,
                        "old_stop_pct": round(old_stop, 4),
                        "new_stop_pct": round(new_stop, 4),
                        "whipsaw_count": self.state.whipsaw_count,
                        "true_save_count": self.state.true_save_count,
                        "whip_ratio": round(whip_ratio, 4),
                    }
                    events.append(
                        LearningEvent(
                            timestamp=as_of_str,
                            event_type="STOP_ADAPTATION",
                            summary=(
                                f"Stop dinámico ajustado de {old_stop * 100:.1f}% a {new_stop * 100:.1f}% "
                                f"(ratio whipsaw {whip_ratio * 100:.0f}%, n={total_stop_evals})."
                            ),
                            details_json=json.dumps(details, ensure_ascii=False),
                        )
                    )

        return matured_postmortems, events

    def update_quarterly_ic(
        self,
        as_of_date: str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        trading_days_since_last: int | None = None,
    ) -> LearningEvent | None:
        """Update factor weights causally using realized 63-day Spearman IC from t_start -> t_end."""
        _ = sector_map  # Reserved for future sector-neutral IC extensions.
        as_of_ts = pd.Timestamp(as_of_date)
        if as_of_ts.tzinfo is not None:
            as_of_ts = as_of_ts.tz_localize(None)

        all_dates: set[pd.Timestamp] = set()
        for df in panel.values():
            if df.empty:
                continue
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            all_dates.update(idx[idx <= as_of_ts])

        if len(all_dates) < 325:
            return None

        dates = pd.DatetimeIndex(sorted(all_dates))
        horizon = int(self.config.learning_horizon_days)
        if len(dates) <= horizon:
            return None

        if self.state.last_learn_date is not None:
            days_elapsed = trading_days_since_last
            if days_elapsed is None:
                last_ts = pd.Timestamp(self.state.last_learn_date[:10])
                days_elapsed = int(((dates > last_ts) & (dates <= as_of_ts)).sum())
            if days_elapsed < horizon:
                return None

        pos_end = len(dates) - 1
        t_end = dates[pos_end]
        t_start = dates[pos_end - horizon]

        mom_vals: list[float] = []
        trend_vals: list[float] = []
        stab_vals: list[float] = []
        time_vals: list[float] = []
        realized_63d: list[float] = []

        for sym in sorted(panel.keys()):
            df = panel[sym]
            if df.empty:
                continue
            df_start = _slice_as_of(df, t_start)
            raw = _compute_raw_factors_at(
                df_slice=df_start,
                min_price=self.config.min_price,
                min_dollar_vol_20d=self.config.min_dollar_vol_20d,
                min_history_days=max(252, self.config.min_history_days),
            )
            if raw is None:
                continue
            mom_raw, trend_raw, stab_raw, time_raw, c_start = raw

            df_end = _slice_as_of(df, t_end)
            if df_end.empty:
                continue
            end_idx_ts = pd.Timestamp(df_end.index[-1])
            if end_idx_ts.tzinfo is not None:
                end_idx_ts = end_idx_ts.tz_localize(None)
            if end_idx_ts <= t_start:
                continue

            c_end = float(_get_column(df_end, "close").astype(float).iloc[-1])
            if not np.isfinite(c_end) or c_end <= 0.0 or c_start <= 0.0:
                continue

            ret_fwd = c_end / c_start - 1.0
            if not np.isfinite(ret_fwd):
                continue

            mom_vals.append(mom_raw)
            trend_vals.append(trend_raw)
            stab_vals.append(stab_raw)
            time_vals.append(time_raw)
            realized_63d.append(float(ret_fwd))

        n_valid = len(realized_63d)
        if n_valid < 20:
            return None

        y_arr = np.array(realized_63d, dtype=float)
        factor_lists = [
            _centered_percentile_rank(mom_vals),
            _centered_percentile_rank(trend_vals),
            _centered_percentile_rank(stab_vals),
            _centered_percentile_rank(time_vals),
        ]

        ics: list[float] = []
        for ranked in factor_lists:
            res = spearmanr(np.array(ranked, dtype=float), y_arr)
            corr = float(res.statistic)
            ics.append(corr if np.isfinite(corr) else 0.0)

        self.state.ic_history.append(ics)
        if len(self.state.ic_history) > 8:
            self.state.ic_history = self.state.ic_history[-8:]

        mean_ic = np.mean(np.array(self.state.ic_history, dtype=float), axis=0)
        prior = np.array(self.config.prior_factor_weights, dtype=float)
        tilted = prior * np.exp(1.5 * np.clip(mean_ic, -0.25, 0.25))
        tilted_sum = float(tilted.sum())
        if tilted_sum > 0.0:
            tilted /= tilted_sum

        shrink = float(self.config.learning_shrinkage_prior)
        blended = shrink * prior + (1.0 - shrink) * tilted

        old_weights = self.state.factor_weights
        new_weights = _project_factor_weights(blended)

        self.state.factor_weights = new_weights
        self.state.last_learn_date = as_of_date[:10]
        self.state.updated_at = _utc_now_iso()

        details = {
            "t_start": t_start.strftime("%Y-%m-%d"),
            "t_end": t_end.strftime("%Y-%m-%d"),
            "n_stocks": n_valid,
            "ic_quarter": [round(x, 4) for x in ics],
            "mean_ic": [round(float(x), 4) for x in mean_ic],
            "old_weights": [round(w, 4) for w in old_weights],
            "new_weights": [round(w, 4) for w in new_weights],
            "quarters_in_memory": len(self.state.ic_history),
        }
        return LearningEvent(
            timestamp=t_end.strftime("%Y-%m-%d"),
            event_type="QUARTERLY_IC_UPDATE",
            summary=(
                f"Actualización trimestral IC ({t_start.strftime('%Y-%m-%d')}→{t_end.strftime('%Y-%m-%d')}, "
                f"n={n_valid}): pesos {[round(w, 3) for w in new_weights]}."
            ),
            details_json=json.dumps(details, ensure_ascii=False),
        )

    def bootstrap_from_history(
        self,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        benchmark_df: pd.DataFrame | None = None,
    ) -> tuple[LearnerState, list[TradePostMortem], list[LearningEvent]]:
        """Run causal historical simulation to bootstrap learner state, post-mortems, and events."""
        from quantbot.backtest import run_backtest

        res = run_backtest(
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=self.config,
            enable_learning=True,
        )
        learned_state = res.get("learner_state")
        if isinstance(learned_state, LearnerState):
            self.state = learned_state
        postmortems = list(res.get("postmortems", []))
        events = list(res.get("learning_events", []))
        return self.state, postmortems, events
