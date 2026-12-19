"""Causal multi-alpha cross-sectional equity selection and volatility-targeted sizing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quantbot.config import StrategyConfig, assert_tradable_equity
from quantbot.learner import AdaptiveQuantLearner
from quantbot.models import LearnerState, NewsRiskSummary, StockSignal, TargetPortfolio


def _get_column(df: pd.DataFrame, name: str) -> pd.Series:
    """Retrieve OHLCV column case-insensitively without mutating input DataFrame."""
    if name in df.columns:
        return df[name]
    lower_map = {str(c).lower(): c for c in df.columns}
    if name.lower() in lower_map:
        return df[lower_map[name.lower()]]
    raise KeyError(f"Missing required column '{name}' in DataFrame columns {list(df.columns)}")


def _align_ts(idx: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp:
    """Align timestamp tz-awareness to match a DatetimeIndex."""
    if idx.tz is not None and ts.tzinfo is None:
        return ts.tz_localize(idx.tz)
    if idx.tz is None and ts.tzinfo is not None:
        return ts.tz_localize(None)
    return ts


def _slice_as_of(df: pd.DataFrame, as_of_ts: pd.Timestamp) -> pd.DataFrame:
    """Strictly truncate DataFrame to rows with index <= as_of_ts (zero look-ahead)."""
    if df.empty:
        return df
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(idx)
        df = df.copy()
        df.index = idx
    as_of_cmp = _align_ts(idx, as_of_ts)

    if idx.is_monotonic_increasing:
        pos = int(idx.searchsorted(as_of_cmp, side="right"))
        return df.iloc[:pos]
    return df.loc[idx <= as_of_cmp]


def _centered_percentile_rank(values: list[float]) -> list[float]:
    """Map a list of raw factor scores into centered cross-sectional ranks in [-1.0, 1.0]."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    s = pd.Series(values, dtype=float)
    ranks = s.rank(method="average", ascending=True)
    pct = (ranks - 1.0) / float(n - 1)
    return (2.0 * pct - 1.0).tolist()


def project_constrained_weights(
    raw_weights: dict[str, float],
    sector_map: dict[str, str],
    max_single: float,
    max_sector: float,
) -> dict[str, float]:
    """Project positive weights onto single-stock (<=max_single), sector (<=max_sector), and gross (<=1.0) simplex."""
    if not raw_weights:
        return {}

    syms = list(raw_weights.keys())
    w = np.array([max(0.0, float(raw_weights[s])) for s in syms], dtype=float)
    total = float(w.sum())
    if total <= 0.0:
        return {}
    w /= total

    sectors = [sector_map.get(s, "Unknown") for s in syms]
    unique_sectors = set(sectors)

    for _ in range(30):
        # 1. Single-name cap
        w = np.minimum(w, max_single)

        # 2. Sector cap
        for sec in unique_sectors:
            mask = np.array([s == sec for s in sectors], dtype=bool)
            sec_sum = float(w[mask].sum())
            if sec_sum > max_sector and sec_sum > 0.0:
                w[mask] *= max_sector / sec_sum

        # 3. Total weight normalization / slack redistribution
        total = float(w.sum())
        if total > 1.0:
            w /= total
        elif total < 1.0 - 1e-9:
            slack = 1.0 - total
            sec_sums = {
                sec: float(sum(w[i] for i, s in enumerate(sectors) if s == sec))
                for sec in unique_sectors
            }
            headroom = np.array(
                [
                    max(
                        0.0,
                        min(
                            max_single - w[i],
                            max_sector - sec_sums[sectors[i]],
                        ),
                    )
                    for i in range(len(syms))
                ],
                dtype=float,
            )
            hr_sum = float(headroom.sum())
            if hr_sum <= 1e-12:
                break
            w += headroom * min(1.0, slack / hr_sum)

    # Final strict constraint enforcement pass
    w = np.minimum(w, max_single)
    for sec in unique_sectors:
        mask = np.array([s == sec for s in sectors], dtype=bool)
        sec_sum = float(w[mask].sum())
        if sec_sum > max_sector and sec_sum > 0.0:
            w[mask] *= max_sector / sec_sum
    total = float(w.sum())
    if total > 1.0:
        w /= total

    return {syms[i]: float(w[i]) for i in range(len(syms)) if w[i] > 1e-9}


def compute_hybrid_raw_factors(
    df_slice: pd.DataFrame,
    min_price: float,
    min_dollar_vol_20d: float,
    min_history_days: int,
) -> dict[str, Any] | None:
    """Compute canonical Hybrid raw factor values strictly from df_slice <= as_of_date."""
    min_bars = max(252, int(min_history_days))
    if df_slice.empty or len(df_slice) < min_bars:
        return None

    close_s = _get_column(df_slice, "close").astype(float)
    vol_s = _get_column(df_slice, "volume").astype(float)

    close = close_s.to_numpy(dtype=float)
    volume = vol_s.to_numpy(dtype=float)

    current_close = float(close[-1])
    if not np.isfinite(current_close) or current_close < min_price:
        return None

    dollar_vol_20d = float(np.nanmean(close[-20:] * volume[-20:]))
    if not np.isfinite(dollar_vol_20d) or dollar_vol_20d < min_dollar_vol_20d:
        return None

    close_22 = float(close[-22])
    close_126 = float(close[-126])
    close_252 = float(close[-252])
    if not (np.isfinite(close_22) and np.isfinite(close_126) and np.isfinite(close_252)):
        return None

    ret_12_1 = (close_22 / close_252 - 1.0) if close_252 > 0.0 else 0.0
    ret_6_1 = (close_22 / close_126 - 1.0) if close_126 > 0.0 else 0.0

    daily_rets_s = close_s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(daily_rets_s) < 126:
        return None
    daily_rets = daily_rets_s.to_numpy(dtype=float)

    std_126 = float(np.std(daily_rets[-126:], ddof=1))
    std_63 = float(np.std(daily_rets[-63:], ddof=1))
    vol_126 = max(1e-4, std_126 * math.sqrt(252.0)) if np.isfinite(std_126) else 1e-4
    vol_63 = max(1e-4, std_63 * math.sqrt(252.0)) if np.isfinite(std_63) else 1e-4

    mom_raw = 0.55 * ret_12_1 + 0.45 * ret_6_1

    # Frog-in-the-pan continuity & Sharpe-adjusted trend over 126 trading days
    rets_126 = daily_rets[-126:]
    ret_126 = (current_close / close_126 - 1.0) if close_126 > 0.0 else 0.0
    sign_126 = 1.0 if ret_126 > 0.0 else (-1.0 if ret_126 < 0.0 else 0.0)
    pct_pos = float(np.mean(rets_126 > 0.0))
    pct_neg = float(np.mean(rets_126 < 0.0))
    fip_126 = sign_126 * (pct_pos - pct_neg)
    trend_raw = 0.6 * (ret_12_1 / max(0.12, vol_126)) + 0.4 * fip_126

    # Downside stability over 126 trading days
    neg_rets = np.minimum(0.0, rets_126)
    downside_vol = float(np.sqrt(np.mean(neg_rets * neg_rets) * 252.0))
    c_126 = close[-126:]
    running_max = np.maximum.accumulate(c_126)
    max_dd_126 = abs(float(np.min(c_126 / np.maximum(running_max, 1e-9) - 1.0)))
    stability_raw = -(0.6 * downside_vol + 0.4 * max_dd_126)

    # Pullback timing relative to 100/150/200 SMAs
    sma_100 = float(np.mean(close[-100:]))
    sma_150 = float(np.mean(close[-150:]))
    sma_200 = float(np.mean(close[-200:]))
    close_11 = float(close[-11])
    ret_10d = (current_close / close_11 - 1.0) if close_11 > 0.0 else 0.0
    vol_10d = max(1e-4, std_63 * math.sqrt(10.0)) if np.isfinite(std_63) else 1e-4
    z_10d = float(np.clip(ret_10d / vol_10d, -2.5, 2.5))
    timing_raw = -z_10d if current_close > sma_100 else -3.0

    return {
        "close": current_close,
        "ret_12_1": ret_12_1,
        "ret_6_1": ret_6_1,
        "vol_63": vol_63,
        "vol_126": vol_126,
        "sma_100": sma_100,
        "sma_150": sma_150,
        "sma_200": sma_200,
        "mom_raw": mom_raw,
        "trend_raw": trend_raw,
        "stability_raw": stability_raw,
        "timing_raw": timing_raw,
        "daily_rets": daily_rets_s.iloc[-60:],
    }


class HybridEquityAlphaStrategy:
    """Multi-factor individual-equity strategy with regime breadth and vol targeting."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def _compute_single_metrics(
        self,
        symbol: str,
        sector: str,
        df_slice: pd.DataFrame,
        as_of_str: str,
    ) -> dict[str, Any] | None:
        """Compute causal factor metrics for a single stock using data <= as_of_date."""
        factors = compute_hybrid_raw_factors(
            df_slice=df_slice,
            min_price=self.config.min_price,
            min_dollar_vol_20d=self.config.min_dollar_vol_20d,
            min_history_days=self.config.min_history_days,
        )
        if factors is None:
            return None

        close = _get_column(df_slice, "close").astype(float).to_numpy(dtype=float)
        high = _get_column(df_slice, "high").astype(float).to_numpy(dtype=float)
        low = _get_column(df_slice, "low").astype(float).to_numpy(dtype=float)
        current_close = float(factors["close"])

        # 20-day Average True Range
        prev_close = close[-21:-1]
        h_20 = high[-20:]
        l_20 = low[-20:]
        tr_20 = np.maximum(
            h_20 - l_20,
            np.maximum(np.abs(h_20 - prev_close), np.abs(l_20 - prev_close)),
        )
        atr_20 = float(np.nanmean(tr_20))
        if not np.isfinite(atr_20):
            atr_20 = 0.02 * current_close

        return {
            "symbol": symbol,
            "sector": sector,
            "date": as_of_str,
            "close": current_close,
            "ret_12_1": factors["ret_12_1"],
            "vol_63": factors["vol_63"],
            "vol_126": factors["vol_126"],
            "atr_20": atr_20,
            "sma_100": factors["sma_100"],
            "sma_150": factors["sma_150"],
            "sma_200": factors["sma_200"],
            "above_sma100": current_close > factors["sma_100"],
            "above_sma150": current_close > factors["sma_150"],
            "above_sma200": current_close > factors["sma_200"],
            "mom_raw": factors["mom_raw"],
            "trend_raw": factors["trend_raw"],
            "stability_raw": factors["stability_raw"],
            "timing_raw": factors["timing_raw"],
            "daily_rets": factors["daily_rets"],
        }

    def _project_weights(
        self,
        raw_weights: dict[str, float],
        sector_map: dict[str, str],
    ) -> dict[str, float]:
        """Project weights onto single-stock (<=max_single), sector (<=max_sector), and gross (<=1.0) simplex."""
        return project_constrained_weights(
            raw_weights=raw_weights,
            sector_map=sector_map,
            max_single=self.config.max_single_weight,
            max_sector=self.config.max_sector_weight,
        )

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
    ) -> TargetPortfolio:
        """Score universe causally up to as_of_date and construct volatility-targeted weights."""
        for sym in panel:
            assert_tradable_equity(sym)

        as_of_ts = pd.Timestamp(as_of_date)
        as_of_str = as_of_ts.strftime("%Y-%m-%d")
        holdings = current_holdings if current_holdings is not None else set()

        metrics_rows: list[dict[str, Any]] = []
        for sym in sorted(panel.keys()):
            df_slice = _slice_as_of(panel[sym], as_of_ts)
            row = self._compute_single_metrics(
                symbol=sym,
                sector=sector_map.get(sym, "Unknown"),
                df_slice=df_slice,
                as_of_str=as_of_str,
            )
            if row is not None:
                metrics_rows.append(row)

        if not metrics_rows:
            return TargetPortfolio(
                date=as_of_str,
                regime_breadth=0.0,
                gross_exposure=0.0,
                weights={},
                signals=[],
                blocked_by_news=[],
            )

        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])
        trend_ranks = _centered_percentile_rank([r["trend_raw"] for r in metrics_rows])
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])
        time_ranks = _centered_percentile_rank([r["timing_raw"] for r in metrics_rows])

        w_fac = (
            learner_state.factor_weights
            if learner_state is not None
            else self.config.prior_factor_weights
        )
        blocked_by_news: list[str] = []
        for idx, row in enumerate(metrics_rows):
            base_score = (
                w_fac[0] * mom_ranks[idx]
                + w_fac[1] * trend_ranks[idx]
                + w_fac[2] * stab_ranks[idx]
                + w_fac[3] * time_ranks[idx]
            )
            news_adj = 0.0
            red_flag = False
            if news_risks is not None and row["symbol"] in news_risks:
                risk = news_risks[row["symbol"]]
                news_adj = float(np.clip(risk.score * 0.10, -0.10, 0.10))
                if risk.red_flag:
                    red_flag = True
                    blocked_by_news.append(row["symbol"])

            penalty = -0.5 if red_flag else 0.0
            sym_penalty = AdaptiveQuantLearner.compute_symbol_penalty(
                learner_state, row["symbol"], as_of_str
            )
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(trend_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = float(time_ranks[idx])
            row["news_adjustment"] = news_adj
            row["red_flag"] = red_flag
            row["eligible_entry"] = bool(not red_flag and row["above_sma100"] and row["ret_12_1"] > 0.0)
            row["composite_score"] = float(base_score + news_adj + penalty + sym_penalty)

        # Sort descending by composite_score (tie-break deterministically by symbol)
        metrics_rows.sort(key=lambda r: (-r["composite_score"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        # Market breadth across eligible universe
        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))
        if breadth >= 0.45:
            gross_cap = 1.00
        elif breadth >= 0.25:
            gross_cap = 0.45 + ((breadth - 0.25) / 0.20) * 0.55
        else:
            gross_cap = 0.40

        # Selection with hysteresis
        selected_rows: list[dict[str, Any]] = []
        selected_syms: set[str] = set()

        for row in metrics_rows:
            if (
                row["symbol"] in holdings
                and row["rank"] <= self.config.keep_rank_buffer
                and row["above_sma200"]
                and not row["red_flag"]
            ):
                selected_rows.append(row)
                selected_syms.add(row["symbol"])
                if len(selected_rows) >= self.config.top_k:
                    break

        if len(selected_rows) < self.config.top_k:
            for row in metrics_rows:
                if row["symbol"] in selected_syms:
                    continue
                if row["eligible_entry"]:
                    selected_rows.append(row)
                    selected_syms.add(row["symbol"])
                    if len(selected_rows) >= self.config.top_k:
                        break

        # Construct constrained inverse-sqrt-vol + alpha-tilted weights
        weights: dict[str, float] = {}
        if selected_rows:
            raw_weights = {
                r["symbol"]: (1.0 / math.sqrt(max(0.12, r["vol_63"])))
                * (1.0 + 0.50 * max(0.0, r["composite_score"]))
                for r in selected_rows
            }
            projected = self._project_weights(raw_weights, sector_map)

            if projected:
                sel_order = [r["symbol"] for r in selected_rows if r["symbol"] in projected]
                rets_df = pd.DataFrame({s: r["daily_rets"] for r in selected_rows if r["symbol"] in projected and (s := r["symbol"])})
                rets_df = rets_df.dropna(how="all").fillna(0.0)

                if len(sel_order) == 1:
                    only_sym = sel_order[0]
                    port_vol = next(r["vol_63"] for r in selected_rows if r["symbol"] == only_sym)
                elif len(rets_df) >= 10:
                    cov_ann = rets_df[sel_order].cov().fillna(0.0).to_numpy(dtype=float) * 252.0
                    w_vec = np.array([projected[s] for s in sel_order], dtype=float)
                    port_vol = math.sqrt(max(0.0, float(w_vec @ cov_ann @ w_vec)))
                else:
                    vol_map = {r["symbol"]: r["vol_63"] for r in selected_rows}
                    port_vol = sum(projected[s] * vol_map[s] for s in sel_order)

                target_gross = min(
                    gross_cap,
                    self.config.target_annual_vol / max(1e-4, port_vol),
                    1.0,
                )
                total_w = sum(projected.values())
                # Only scale down so single-name and sector caps are never exceeded
                scale = min(1.0, target_gross / max(1e-9, total_w))
                weights = {s: float(val * scale) for s, val in projected.items()}

        # Build StockSignal records
        signals: list[StockSignal] = []
        for row in metrics_rows:
            sym = row["symbol"]
            if sym in weights:
                reason = "SELECTED_HOLD" if sym in holdings else "SELECTED_NEW"
            elif row["red_flag"]:
                reason = "BLOCKED_NEWS"
            elif not row["above_sma100"]:
                reason = "BELOW_SMA100"
            elif row["ret_12_1"] <= 0.0:
                reason = "NEG_MOMENTUM"
            else:
                reason = "RANK_OUTSIDE_TOP_K"

            signals.append(
                StockSignal(
                    symbol=sym,
                    sector=row["sector"],
                    date=row["date"],
                    composite_score=row["composite_score"],
                    mom_score=row["mom_score"],
                    trend_score=row["trend_score"],
                    stability_score=row["stability_score"],
                    timing_score=row["timing_score"],
                    news_adjustment=row["news_adjustment"],
                    annualized_vol=row["vol_63"],
                    atr_20=row["atr_20"],
                    close=row["close"],
                    above_sma100=row["above_sma100"],
                    eligible=row["eligible_entry"],
                    rank=row["rank"],
                    reason=reason,
                )
            )

        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )
