"""Alternative causal equity strategies and registry for the 6-strategy QuantBot Arena."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.calls_engine import compute_commodity_sector_tilts
from quantbot.config import StrategyConfig, assert_tradable_equity
from quantbot.macro import MacroSnapshot, evaluate_macro_regime
from quantbot.microstructure import (
    GammaProfile,
    compute_orderflow_metrics,
    compute_structural_levels,
)
from quantbot.models import LearnerState, NewsRiskSummary, StockSignal, TargetPortfolio
from quantbot.strategy import (
    HybridEquityAlphaStrategy,
    _centered_percentile_rank,
    _get_column,
    _slice_as_of,
    project_constrained_weights as _project_constrained_weights,
)


@dataclass(frozen=True)
class StrategyProfile:
    """Immutable metadata and execution parameters for an arena strategy."""

    strategy_id: str
    name: str
    short_name: str
    badge: str
    description: str
    top_k: int
    rebalance_days: int
    stop_loss_pct: float
    use_stop_loss: bool
    use_learner: bool
    color: str
    is_control: bool = False
    uses_macro_budget: bool = False
    use_news_exit: bool = True
    min_trade_dollars_override: float | None = None
    rebalance_band_override: float | None = None


STRATEGY_PROFILES: dict[str, StrategyProfile] = {
    "hybrid_alpha": StrategyProfile(
        strategy_id="hybrid_alpha",
        name="Hybrid Multi-Alpha Adaptativo",
        short_name="Hybrid Alpha",
        badge="Adaptativo",
        description=(
            "Multi-factor adaptativo (Momentum, Tendencia FIP, Estabilidad y Timing) "
            "con aprendizaje IC trimestral, vol-targeting y stop dinámico."
        ),
        top_k=8,
        rebalance_days=21,
        stop_loss_pct=0.25,
        use_stop_loss=True,
        use_learner=True,
        color="#3b82f6",
    ),
    "pure_momentum": StrategyProfile(
        strategy_id="pure_momentum",
        name="Concentrated Momentum Leaders",
        short_name="Pure Momentum",
        badge="Agresiva",
        description=(
            "Top-6 líderes de momentum 12-1/6-1 y tendencia FIP con buffer de salida "
            "top-12 sobre SMA150 y pesos por convicción."
        ),
        top_k=6,
        rebalance_days=21,
        stop_loss_pct=0.28,
        use_stop_loss=True,
        use_learner=False,
        color="#f97316",
    ),
    "quality_reversion": StrategyProfile(
        strategy_id="quality_reversion",
        name="Quality Dip / Mean-Reversion",
        short_name="Quality Dip",
        badge="Defensiva / Alto Sharpe",
        description=(
            "Top-10 acciones de alta estabilidad bajista en retrocesos de corto plazo "
            "sobre SMA200 con ponderación inversa a la volatilidad."
        ),
        top_k=10,
        rebalance_days=15,
        stop_loss_pct=0.25,
        use_stop_loss=True,
        use_learner=False,
        color="#10b981",
    ),
    "sector_rotation": StrategyProfile(
        strategy_id="sector_rotation",
        name="Sector Rotation Leaders",
        short_name="Sector Rotation",
        badge="Rotación Sectorial",
        description=(
            "Rota hacia los 4 sectores más fuertes por retorno 6M y amplitud SMA200, "
            "seleccionando los 2 líderes por sector."
        ),
        top_k=8,
        rebalance_days=21,
        stop_loss_pct=0.26,
        use_stop_loss=True,
        use_learner=False,
        color="#a855f7",
    ),
    "equal_weight_15": StrategyProfile(
        strategy_id="equal_weight_15",
        name="Equal-Weight Diversified Core (15)",
        short_name="Equal-Weight 15",
        badge="Core 15 Acciones",
        description=(
            "Portafolio core equiponderado de 15 acciones líquidas cubriendo los 9 sectores "
            "(máx. 2 por sector) con rebalanceo trimestral."
        ),
        top_k=15,
        rebalance_days=63,
        stop_loss_pct=0.0,
        use_stop_loss=False,
        use_learner=False,
        color="#eab308",
    ),
    "macro_orderflow_gamma": StrategyProfile(
        strategy_id="macro_orderflow_gamma",
        name="Macro + Orderflow + Gamma & Pivots",
        short_name="Macro/OF/GEX",
        badge="Institucional",
        description=(
            "Combina régimen macro (VIX/VIX3M, curva 10Y-3M, DXY, Cobre/Oro), "
            "flujo de órdenes (OFI/VPIN/VWAP), niveles numéricos (Pivotes/VPOC/S&R) "
            "y Dealer Gamma GEX en vivo."
        ),
        top_k=8,
        rebalance_days=21,
        stop_loss_pct=0.26,
        use_stop_loss=True,
        use_learner=False,
        color="#06b6d4",
        uses_macro_budget=True,
    ),
}


CONTROL_STRATEGY_PROFILES: dict[str, StrategyProfile] = {
    "ew_universe_unscaled": StrategyProfile(
        strategy_id="ew_universe_unscaled",
        name="Control A: Equal-Weight Universe (Unscaled)",
        short_name="EW Univ (100%)",
        badge="Control A",
        description=(
            "Cartera equiponderada sobre el universo elegible de acciones individuales "
            "sin escalado macro (100% objetivo invertido; distinto de equal_weight_15)."
        ),
        top_k=0,
        rebalance_days=21,
        stop_loss_pct=0.0,
        use_stop_loss=False,
        use_learner=False,
        color="#94a3b8",
        is_control=True,
        uses_macro_budget=False,
        use_news_exit=False,
        min_trade_dollars_override=1.0,
        rebalance_band_override=0.0,
    ),
    "ew_universe_macro_scaled": StrategyProfile(
        strategy_id="ew_universe_macro_scaled",
        name="Control B: Equal-Weight Universe (Macro Scaled)",
        short_name="EW Univ (Macro)",
        badge="Control B",
        description=(
            "Cartera equiponderada sobre el mismo universo elegible que Control A, "
            "escalada con el mismo presupuesto de riesgo macro que macro_orderflow_gamma "
            "(el resto queda en efectivo; distinto de equal_weight_15)."
        ),
        top_k=0,
        rebalance_days=21,
        stop_loss_pct=0.0,
        use_stop_loss=False,
        use_learner=False,
        color="#38bdf8",
        is_control=True,
        uses_macro_budget=True,
        use_news_exit=False,
        min_trade_dollars_override=1.0,
        rebalance_band_override=0.0,
    ),
}


def get_strategy_profiles(include_controls: bool = False) -> dict[str, StrategyProfile]:
    """Return active strategy profiles, optionally appending prospective EW controls."""
    if include_controls:
        return {**STRATEGY_PROFILES, **CONTROL_STRATEGY_PROFILES}
    return dict(STRATEGY_PROFILES)


def compute_equal_weight_eligible_weights(
    as_of_date: pd.Timestamp | str,
    panel: dict[str, pd.DataFrame],
    *,
    min_price: float = 5.0,
    target_gross: float = 1.0,
    exact_date_only: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute equal weights across eligible individual equities leaving (1 - gross) in cash."""
    for sym in panel:
        assert_tradable_equity(sym)

    as_of_ts = pd.Timestamp(as_of_date)
    eligible_closes: dict[str, float] = {}

    for sym in sorted(panel.keys()):
        df = panel[sym]
        if df is None or df.empty:
            continue

        close_px: float | None = None
        if exact_date_only:
            if as_of_ts in df.index:
                raw_val = _get_column(df, "close").loc[as_of_ts]
                if isinstance(raw_val, pd.Series):
                    raw_val = raw_val.iloc[-1]
                fval = float(raw_val)
                if np.isfinite(fval) and fval > 0.0:
                    close_px = fval
        else:
            df_slice = _slice_as_of(df, as_of_ts)
            if not df_slice.empty:
                close_s = _get_column(df_slice, "close").astype(float)
                close_s = close_s[np.isfinite(close_s.to_numpy(dtype=float)) & (close_s > 0.0)]
                if not close_s.empty:
                    close_px = float(close_s.iloc[-1])

        if close_px is not None and close_px >= float(min_price):
            eligible_closes[sym] = float(close_px)

    eff_gross = min(1.0, max(0.0, float(target_gross)))
    if not eligible_closes or eff_gross <= 0.0:
        return {}, eligible_closes

    weight = eff_gross / float(len(eligible_closes))
    return {sym: float(weight) for sym in eligible_closes}, eligible_closes


def _compute_common_metrics(
    symbol: str,
    sector: str,
    df_slice: pd.DataFrame,
    as_of_str: str,
    config: StrategyConfig,
) -> dict[str, Any] | None:
    """Compute causal OHLCV metrics for one symbol strictly from df_slice <= as_of_date."""
    if df_slice.empty or len(df_slice) < config.min_history_days or len(df_slice) < 252:
        return None

    close_s = _get_column(df_slice, "close").astype(float)
    high_s = _get_column(df_slice, "high").astype(float)
    low_s = _get_column(df_slice, "low").astype(float)
    vol_s = _get_column(df_slice, "volume").astype(float)

    close = close_s.to_numpy(dtype=float)
    high = high_s.to_numpy(dtype=float)
    low = low_s.to_numpy(dtype=float)
    volume = vol_s.to_numpy(dtype=float)

    current_close = float(close[-1])
    if not np.isfinite(current_close) or current_close < config.min_price:
        return None

    dvol_20 = float(np.nanmean(close[-20:] * volume[-20:]))
    if not np.isfinite(dvol_20) or dvol_20 < config.min_dollar_vol_20d:
        return None

    close_21 = float(close[-21])
    close_22 = float(close[-22])
    close_126 = float(close[-126])
    close_252 = float(close[-252])
    if not (
        np.isfinite(close_21)
        and np.isfinite(close_22)
        and np.isfinite(close_126)
        and np.isfinite(close_252)
    ):
        return None

    ret_12_1 = (close_22 / close_252 - 1.0) if close_252 > 0.0 else 0.0
    ret_6_1 = (close_22 / close_126 - 1.0) if close_126 > 0.0 else 0.0
    ret_6m = (current_close / close_126 - 1.0) if close_126 > 0.0 else 0.0

    daily_rets_s = close_s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(daily_rets_s) < 126:
        return None
    daily_rets = daily_rets_s.to_numpy(dtype=float)

    std_126 = float(np.std(daily_rets[-126:], ddof=1))
    std_63 = float(np.std(daily_rets[-63:], ddof=1))
    vol_126 = max(1e-4, std_126 * math.sqrt(252.0)) if np.isfinite(std_126) else 1e-4
    vol_63 = max(1e-4, std_63 * math.sqrt(252.0)) if np.isfinite(std_63) else 1e-4

    mom_raw = 0.55 * ret_12_1 + 0.45 * ret_6_1

    rets_126 = daily_rets[-126:]
    sign_126 = 1.0 if ret_6m > 0.0 else (-1.0 if ret_6m < 0.0 else 0.0)
    pct_pos = float(np.mean(rets_126 > 0.0))
    pct_neg = float(np.mean(rets_126 < 0.0))
    fip_126 = sign_126 * (pct_pos - pct_neg)
    trend_raw = 0.6 * (ret_12_1 / max(0.12, vol_126)) + 0.4 * fip_126

    neg_rets = np.minimum(0.0, rets_126)
    downside_vol = float(np.sqrt(np.mean(neg_rets * neg_rets) * 252.0))
    c_126 = close[-126:]
    running_max = np.maximum.accumulate(c_126)
    max_dd_126 = abs(float(np.min(c_126 / np.maximum(running_max, 1e-9) - 1.0)))
    stability_raw = -(0.6 * downside_vol + 0.4 * max_dd_126)

    sma_100 = float(np.mean(close[-100:]))
    sma_150 = float(np.mean(close[-150:]))
    sma_200 = float(np.mean(close[-200:]))

    ret_20d = (current_close / close_21 - 1.0) if close_21 > 0.0 else 0.0
    vol_20d = max(1e-4, std_63 * math.sqrt(20.0)) if np.isfinite(std_63) else 1e-4
    z_20d = float(np.clip(ret_20d / vol_20d, -3.0, 3.0))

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
        "dvol_20": dvol_20,
        "ret_12_1": ret_12_1,
        "ret_6_1": ret_6_1,
        "ret_6m": ret_6m,
        "vol_63": vol_63,
        "vol_126": vol_126,
        "atr_20": atr_20,
        "sma_100": sma_100,
        "sma_150": sma_150,
        "sma_200": sma_200,
        "above_sma100": current_close > sma_100,
        "above_sma150": current_close > sma_150,
        "above_sma200": current_close > sma_200,
        "mom_raw": mom_raw,
        "trend_raw": trend_raw,
        "stability_raw": stability_raw,
        "z_20d": z_20d,
    }


def _collect_universe_metrics(
    as_of_date: pd.Timestamp | str,
    panel: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    news_risks: dict[str, NewsRiskSummary] | None,
    config: StrategyConfig,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Validate symbols, slice causally <= as_of_date, and compute eligible universe rows."""
    for sym in panel:
        assert_tradable_equity(sym)

    as_of_ts = pd.Timestamp(as_of_date)
    as_of_str = as_of_ts.strftime("%Y-%m-%d")

    metrics_rows: list[dict[str, Any]] = []
    blocked_by_news: list[str] = []

    for sym in sorted(panel.keys()):
        df_slice = _slice_as_of(panel[sym], as_of_ts)
        row = _compute_common_metrics(
            symbol=sym,
            sector=sector_map.get(sym, "Unknown"),
            df_slice=df_slice,
            as_of_str=as_of_str,
            config=config,
        )
        if row is None:
            continue

        news_adj = 0.0
        red_flag = False
        if news_risks is not None and sym in news_risks:
            risk = news_risks[sym]
            news_adj = float(np.clip(risk.score * 0.10, -0.10, 0.10))
            if risk.red_flag:
                red_flag = True
                blocked_by_news.append(sym)

        row["news_adjustment"] = news_adj
        row["red_flag"] = red_flag
        metrics_rows.append(row)

    return as_of_str, metrics_rows, blocked_by_news


def _ensure_lowercase_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with lowercase 'high', 'low', 'close', 'volume' columns."""
    req = ("high", "low", "close", "volume")
    if all(col in df.columns for col in req):
        return df
    return pd.DataFrame(
        {col: _get_column(df, col) for col in req},
        index=df.index,
    )


def _empty_portfolio(as_of_str: str) -> TargetPortfolio:
    return TargetPortfolio(
        date=as_of_str,
        regime_breadth=0.0,
        gross_exposure=0.0,
        weights={},
        signals=[],
        blocked_by_news=[],
    )


def _build_stock_signals(
    metrics_rows: list[dict[str, Any]],
    weights: dict[str, float],
    holdings: set[str],
    reason_fn: Any,
) -> list[StockSignal]:
    signals: list[StockSignal] = []
    for row in metrics_rows:
        sym = row["symbol"]
        if sym in weights:
            reason = "SELECTED_HOLD" if sym in holdings else "SELECTED_NEW"
        elif row["red_flag"]:
            reason = "BLOCKED_NEWS"
        else:
            reason = str(reason_fn(row))

        signals.append(
            StockSignal(
                symbol=sym,
                sector=row["sector"],
                date=row["date"],
                composite_score=float(row.get("composite_score", 0.0)),
                mom_score=float(row.get("mom_score", 0.0)),
                trend_score=float(row.get("trend_score", 0.0)),
                stability_score=float(row.get("stability_score", 0.0)),
                timing_score=float(row.get("timing_score", 0.0)),
                news_adjustment=float(row.get("news_adjustment", 0.0)),
                annualized_vol=float(row["vol_63"]),
                atr_20=float(row["atr_20"]),
                close=float(row["close"]),
                above_sma100=bool(row["above_sma100"]),
                eligible=bool(row.get("eligible_entry", False)),
                rank=int(row.get("rank", 0)),
                reason=reason,
            )
        )
    return signals


class PureMomentumStrategy:
    """Concentrated top-6 momentum & FIP leaders with conviction weighting."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
    ) -> TargetPortfolio:
        del learner_state  # Fixed rule-based strategy
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str, metrics_rows, blocked_by_news = _collect_universe_metrics(
            as_of_date=as_of_date,
            panel=panel,
            sector_map=sector_map,
            news_risks=news_risks,
            config=self.config,
        )
        if not metrics_rows:
            return _empty_portfolio(as_of_str)

        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])
        trend_ranks = _centered_percentile_rank([r["trend_raw"] for r in metrics_rows])
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])

        for idx, row in enumerate(metrics_rows):
            score = 0.70 * mom_ranks[idx] + 0.30 * trend_ranks[idx]
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(trend_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = 0.0
            row["composite_score"] = float(score)
            row["eligible_entry"] = bool(
                not row["red_flag"] and row["above_sma100"] and row["ret_12_1"] > 0.0
            )

        metrics_rows.sort(key=lambda r: (-r["composite_score"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))
        gross = 1.0 if breadth >= 0.30 else 0.50

        selected_rows: list[dict[str, Any]] = []
        selected_syms: set[str] = set()
        top_k = 6

        for row in metrics_rows:
            if (
                row["symbol"] in holdings
                and row["rank"] <= 12
                and row["above_sma150"]
                and not row["red_flag"]
            ):
                selected_rows.append(row)
                selected_syms.add(row["symbol"])
                if len(selected_rows) >= top_k:
                    break

        if len(selected_rows) < top_k:
            for row in metrics_rows:
                if row["symbol"] in selected_syms:
                    continue
                if row["eligible_entry"]:
                    selected_rows.append(row)
                    selected_syms.add(row["symbol"])
                    if len(selected_rows) >= top_k:
                        break

        weights: dict[str, float] = {}
        if selected_rows:
            raw_weights = {
                r["symbol"]: 1.0 + 0.6 * max(0.0, float(r["composite_score"]))
                for r in selected_rows
            }
            projected = _project_constrained_weights(
                raw_weights=raw_weights,
                sector_map=sector_map,
                max_single=0.25,
                max_sector=0.45,
            )
            total_w = sum(projected.values())
            if total_w > 0.0:
                scale = min(1.0, gross / total_w)
                weights = {s: float(val * scale) for s, val in projected.items()}

        def _reason(r: dict[str, Any]) -> str:
            if not r["above_sma100"]:
                return "BELOW_SMA100"
            if r["ret_12_1"] <= 0.0:
                return "NEG_MOMENTUM"
            return "RANK_OUTSIDE_TOP_K"

        signals = _build_stock_signals(metrics_rows, weights, holdings, _reason)
        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )


class QualityReversionStrategy:
    """Defensive top-10 stability & short-term pullback strategy above SMA200."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
    ) -> TargetPortfolio:
        del learner_state
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str, metrics_rows, blocked_by_news = _collect_universe_metrics(
            as_of_date=as_of_date,
            panel=panel,
            sector_map=sector_map,
            news_risks=news_risks,
            config=self.config,
        )
        if not metrics_rows:
            return _empty_portfolio(as_of_str)

        reversion_raw = [
            (-r["z_20d"] if r["above_sma200"] else -3.5) for r in metrics_rows
        ]
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])
        rev_ranks = _centered_percentile_rank(reversion_raw)
        trend_ranks = _centered_percentile_rank([r["trend_raw"] for r in metrics_rows])
        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])

        for idx, row in enumerate(metrics_rows):
            score = (
                0.45 * stab_ranks[idx]
                + 0.35 * rev_ranks[idx]
                + 0.20 * trend_ranks[idx]
            )
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(trend_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = float(rev_ranks[idx])
            row["composite_score"] = float(score)
            row["eligible_entry"] = bool(not row["red_flag"] and row["above_sma200"])

        metrics_rows.sort(key=lambda r: (-r["composite_score"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))
        gross = 1.0 if breadth >= 0.40 else 0.50

        selected_rows: list[dict[str, Any]] = []
        selected_syms: set[str] = set()
        top_k = 10

        for row in metrics_rows:
            if (
                row["symbol"] in holdings
                and row["rank"] <= 18
                and row["above_sma200"]
                and not row["red_flag"]
            ):
                selected_rows.append(row)
                selected_syms.add(row["symbol"])
                if len(selected_rows) >= top_k:
                    break

        if len(selected_rows) < top_k:
            for row in metrics_rows:
                if row["symbol"] in selected_syms:
                    continue
                if row["eligible_entry"]:
                    selected_rows.append(row)
                    selected_syms.add(row["symbol"])
                    if len(selected_rows) >= top_k:
                        break

        weights: dict[str, float] = {}
        if selected_rows:
            raw_weights = {
                r["symbol"]: 1.0 / math.sqrt(max(0.12, float(r["vol_63"])))
                for r in selected_rows
            }
            projected = _project_constrained_weights(
                raw_weights=raw_weights,
                sector_map=sector_map,
                max_single=0.16,
                max_sector=0.35,
            )
            total_w = sum(projected.values())
            if total_w > 0.0:
                scale = min(1.0, gross / total_w)
                weights = {s: float(val * scale) for s, val in projected.items()}

        signals = _build_stock_signals(
            metrics_rows,
            weights,
            holdings,
            lambda r: "BELOW_SMA200" if not r["above_sma200"] else "RANK_OUTSIDE_TOP_K",
        )
        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )


class SectorRotationStrategy:
    """Rotates into top-4 sectors and selects top-2 momentum leaders per sector."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
    ) -> TargetPortfolio:
        del learner_state
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str, metrics_rows, blocked_by_news = _collect_universe_metrics(
            as_of_date=as_of_date,
            panel=panel,
            sector_map=sector_map,
            news_risks=news_risks,
            config=self.config,
        )
        if not metrics_rows:
            return _empty_portfolio(as_of_str)

        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])
        trend_ranks = _centered_percentile_rank([r["trend_raw"] for r in metrics_rows])
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])

        by_sector: dict[str, list[dict[str, Any]]] = {}
        for idx, row in enumerate(metrics_rows):
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(trend_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = 0.0
            row["composite_score"] = float(row["mom_raw"])
            row["eligible_entry"] = bool(
                not row["red_flag"] and row["above_sma100"] and row["ret_12_1"] > 0.0
            )
            by_sector.setdefault(row["sector"], []).append(row)

        metrics_rows.sort(key=lambda r: (-r["composite_score"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        sector_scores: list[tuple[float, str]] = []
        for sec, sec_rows in by_sector.items():
            mean_ret_6m = sum(float(r["ret_6m"]) for r in sec_rows) / float(len(sec_rows))
            sec_breadth = sum(1 for r in sec_rows if r["above_sma200"]) / float(len(sec_rows))
            sec_score = 0.65 * mean_ret_6m + 0.35 * (sec_breadth - 0.5)
            sector_scores.append((sec_score, sec))

        sector_scores.sort(key=lambda item: (-item[0], item[1]))
        top_sectors = [sec for _, sec in sector_scores[:4]]
        top_sector_set = set(top_sectors)

        selected_rows: list[dict[str, Any]] = []
        for sec in top_sectors:
            candidates = [r for r in by_sector.get(sec, []) if r["eligible_entry"]]
            candidates.sort(key=lambda r: (-r["mom_raw"], r["symbol"]))
            for row in candidates[:2]:
                selected_rows.append(row)
                if len(selected_rows) >= 8:
                    break
            if len(selected_rows) >= 8:
                break

        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))
        gross = 1.0 if breadth >= 0.40 else 0.45

        weights: dict[str, float] = {}
        if selected_rows:
            raw_weights = {
                r["symbol"]: 1.0 / math.sqrt(max(0.12, float(r["vol_63"])))
                for r in selected_rows
            }
            total_raw = sum(raw_weights.values())
            if total_raw > 0.0:
                weights = {
                    s: float((val / total_raw) * gross) for s, val in raw_weights.items()
                }

        def _reason(r: dict[str, Any]) -> str:
            if r["sector"] not in top_sector_set:
                return "SECTOR_NOT_TOP4"
            if not r["above_sma100"]:
                return "BELOW_SMA100"
            if r["ret_12_1"] <= 0.0:
                return "NEG_MOMENTUM"
            return "RANK_OUTSIDE_TOP_2_SECTOR"

        signals = _build_stock_signals(metrics_rows, weights, holdings, _reason)
        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )


class EqualWeight15Strategy:
    """Diversified 15-stock equal-weight core covering all 9 sectors (max 2/sector)."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
    ) -> TargetPortfolio:
        del learner_state
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str, metrics_rows, blocked_by_news = _collect_universe_metrics(
            as_of_date=as_of_date,
            panel=panel,
            sector_map=sector_map,
            news_risks=news_risks,
            config=self.config,
        )
        if not metrics_rows:
            return _empty_portfolio(as_of_str)

        dvol_ranks = _centered_percentile_rank([r["dvol_20"] for r in metrics_rows])
        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])
        trend_ranks = _centered_percentile_rank([r["trend_raw"] for r in metrics_rows])
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])

        for idx, row in enumerate(metrics_rows):
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(trend_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = 0.0
            row["composite_score"] = float(dvol_ranks[idx])
            row["eligible_entry"] = bool(not row["red_flag"])

        metrics_rows.sort(key=lambda r: (-r["dvol_20"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        eligible_rows = [r for r in metrics_rows if not r["red_flag"]]
        selected_rows: list[dict[str, Any]] = []
        selected_syms: set[str] = set()
        sector_counts: dict[str, int] = {}

        # Step 1: Pick top dollar-volume stock from each sector
        sectors_seen: set[str] = set()
        for row in eligible_rows:
            sec = row["sector"]
            if sec not in sectors_seen:
                sectors_seen.add(sec)
                selected_rows.append(row)
                selected_syms.add(row["symbol"])
                sector_counts[sec] = 1

        # Step 2: Fill up to 15 with highest dollar-volume remaining stocks (<= 2 per sector)
        for row in eligible_rows:
            if len(selected_rows) >= 15:
                break
            sym = row["symbol"]
            sec = row["sector"]
            if sym in selected_syms:
                continue
            if sector_counts.get(sec, 0) >= 2:
                continue
            selected_rows.append(row)
            selected_syms.add(sym)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

        weights: dict[str, float] = {}
        if selected_rows:
            w = 1.0 / float(len(selected_rows))
            weights = {r["symbol"]: float(w) for r in selected_rows}

        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))
        signals = _build_stock_signals(
            metrics_rows,
            weights,
            holdings,
            lambda _r: "SECTOR_CAP_OR_RANK",
        )
        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )


class EqualWeightUniverseControlStrategy:
    """Prospective control portfolio: equal-weight across all eligible individual equities."""

    def __init__(
        self,
        config: StrategyConfig | None = None,
        *,
        use_macro_budget: bool = False,
    ) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()
        self.use_macro_budget: bool = bool(use_macro_budget)

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
        macro_panel: dict[str, pd.Series] | None = None,
        macro_snapshot: MacroSnapshot | None = None,
        macro_budget_override: float | None = None,
    ) -> TargetPortfolio:
        del news_risks, learner_state  # Controls never filter on RSS news or learner state
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str = pd.Timestamp(as_of_date).strftime("%Y-%m-%d")

        if not self.use_macro_budget:
            target_gross = 1.0
        elif macro_budget_override is not None:
            target_gross = float(macro_budget_override)
        elif macro_snapshot is not None:
            target_gross = float(macro_snapshot.risk_budget_mult)
        elif macro_panel is not None:
            target_gross = float(evaluate_macro_regime(macro_panel, as_of_date).risk_budget_mult)
        else:
            target_gross = 1.0

        weights, eligible_closes = compute_equal_weight_eligible_weights(
            as_of_date=as_of_date,
            panel=panel,
            min_price=self.config.min_price,
            target_gross=target_gross,
            exact_date_only=False,
        )
        if not eligible_closes:
            return _empty_portfolio(as_of_str)

        signals: list[StockSignal] = []
        for rank_idx, (sym, close_px) in enumerate(eligible_closes.items(), start=1):
            if sym in weights:
                reason = "SELECTED_HOLD" if sym in holdings else "SELECTED_NEW"
            elif target_gross <= 0.0:
                reason = "ZERO_MACRO_BUDGET"
            else:
                reason = "UNSELECTED"
            signals.append(
                StockSignal(
                    symbol=sym,
                    sector=sector_map.get(sym, "Unknown"),
                    date=as_of_str,
                    composite_score=0.0,
                    mom_score=0.0,
                    trend_score=0.0,
                    stability_score=0.0,
                    timing_score=0.0,
                    news_adjustment=0.0,
                    annualized_vol=0.0,
                    atr_20=0.0,
                    close=float(close_px),
                    above_sma100=True,
                    eligible=True,
                    rank=rank_idx,
                    reason=reason,
                )
            )

        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=1.0,
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=[],
        )


class MacroOrderflowGammaStrategy:
    """Institutional strategy combining causal macro regime, orderflow, S/R pivots, and live GEX."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config: StrategyConfig = config if config is not None else StrategyConfig()

    def compute_signals(
        self,
        as_of_date: pd.Timestamp | str,
        panel: dict[str, pd.DataFrame],
        sector_map: dict[str, str],
        current_holdings: set[str] | None = None,
        news_risks: dict[str, NewsRiskSummary] | None = None,
        learner_state: LearnerState | None = None,
        macro_panel: dict[str, pd.Series] | None = None,
        macro_snapshot: MacroSnapshot | None = None,
        macro_budget_override: float | None = None,
        gamma_profiles: dict[str, GammaProfile] | None = None,
        intraday_5m: dict[str, pd.DataFrame] | None = None,
    ) -> TargetPortfolio:
        del learner_state
        holdings = current_holdings if current_holdings is not None else set()
        as_of_str, metrics_rows, blocked_by_news = _collect_universe_metrics(
            as_of_date=as_of_date,
            panel=panel,
            sector_map=sector_map,
            news_risks=news_risks,
            config=self.config,
        )
        if not metrics_rows:
            return _empty_portfolio(as_of_str)

        if macro_snapshot is not None:
            risk_budget_mult = float(macro_snapshot.risk_budget_mult)
            sector_tilts = dict(macro_snapshot.sector_tilts)
        elif macro_panel is not None:
            macro_snap = evaluate_macro_regime(macro_panel, as_of_date)
            risk_budget_mult = float(macro_snap.risk_budget_mult)
            sector_tilts = dict(macro_snap.sector_tilts)
        else:
            risk_budget_mult = 1.0
            sector_tilts = {}

        if macro_budget_override is not None:
            risk_budget_mult = float(macro_budget_override)

        if macro_panel:
            commodity_tilts = compute_commodity_sector_tilts(macro_panel, as_of_date)
            for sec, delta in commodity_tilts.items():
                merged = float(sector_tilts.get(sec, 0.0)) + float(delta)
                sector_tilts[sec] = float(np.clip(merged, -0.25, 0.25))

        as_of_ts = pd.Timestamp(as_of_date)
        intra_map = intraday_5m or {}
        gamma_map = gamma_profiles or {}

        for row in metrics_rows:
            sym = row["symbol"]
            df_slice = _ensure_lowercase_ohlcv(_slice_as_of(panel[sym], as_of_ts))
            df_of = df_slice.iloc[-126:] if len(df_slice) > 126 else df_slice
            df_st = df_slice.iloc[-504:] if len(df_slice) > 504 else df_slice

            of_metrics = compute_orderflow_metrics(
                sym,
                df_of,
                intraday_5m_df=intra_map.get(sym),
            )
            struct_levels = compute_structural_levels(sym, df_st)

            row["orderflow_score"] = float(of_metrics.orderflow_score)
            row["ofi_20"] = float(of_metrics.ofi_20)
            row["structure_score"] = float(struct_levels.structure_score)
            row["nearest_resistance"] = float(struct_levels.nearest_resistance)
            row["nearest_support"] = float(struct_levels.nearest_support)
            row["pivot_pp"] = float(struct_levels.pivot_pp)

            gamma_adj = 0.0
            gp = gamma_map.get(sym)
            if gp is not None and gp.source != "unavailable":
                spot = float(gp.spot) if gp.spot > 0.0 else float(row["close"])
                if spot > 0.0:
                    if gp.gamma_regime == "POSITIVE_GAMMA" and gp.call_wall is not None:
                        if abs(spot - gp.call_wall) / spot <= 0.01:
                            gamma_adj -= 0.12
                        elif (gp.call_wall - spot) / spot > 0.02:
                            gamma_adj += 0.08
                    elif gp.gamma_regime == "NEGATIVE_GAMMA" and gp.gamma_flip is not None:
                        if spot < gp.gamma_flip:
                            gamma_adj -= 0.10
            row["gamma_adj"] = gamma_adj

        mom_ranks = _centered_percentile_rank([r["mom_raw"] for r in metrics_rows])
        of_ranks = _centered_percentile_rank([r["orderflow_score"] for r in metrics_rows])
        struct_ranks = _centered_percentile_rank([r["structure_score"] for r in metrics_rows])
        stab_ranks = _centered_percentile_rank([r["stability_raw"] for r in metrics_rows])

        for idx, row in enumerate(metrics_rows):
            base_score = (
                0.40 * mom_ranks[idx]
                + 0.35 * of_ranks[idx]
                + 0.25 * struct_ranks[idx]
                + float(sector_tilts.get(row["sector"], 0.0))
                + float(row["gamma_adj"])
            )
            composite = float(base_score + float(row["news_adjustment"]))
            row["mom_score"] = float(mom_ranks[idx])
            row["trend_score"] = float(struct_ranks[idx])
            row["stability_score"] = float(stab_ranks[idx])
            row["timing_score"] = float(of_ranks[idx])
            row["composite_score"] = composite
            row["eligible_entry"] = bool(
                not row["red_flag"] and row["above_sma100"] and row["ofi_20"] > -0.05
            )

        metrics_rows.sort(key=lambda r: (-r["composite_score"], r["symbol"]))
        for rank_idx, row in enumerate(metrics_rows, start=1):
            row["rank"] = rank_idx

        breadth = sum(1 for r in metrics_rows if r["above_sma200"]) / float(len(metrics_rows))

        selected_rows: list[dict[str, Any]] = []
        selected_syms: set[str] = set()
        top_k = 8

        for row in metrics_rows:
            if (
                row["symbol"] in holdings
                and row["rank"] <= 16
                and row["above_sma200"]
                and not row["red_flag"]
            ):
                selected_rows.append(row)
                selected_syms.add(row["symbol"])
                if len(selected_rows) >= top_k:
                    break

        if len(selected_rows) < top_k:
            for row in metrics_rows:
                if row["symbol"] in selected_syms:
                    continue
                if row["eligible_entry"]:
                    selected_rows.append(row)
                    selected_syms.add(row["symbol"])
                    if len(selected_rows) >= top_k:
                        break

        weights: dict[str, float] = {}
        if selected_rows:
            raw_weights = {
                r["symbol"]: (1.0 / math.sqrt(max(0.12, float(r["vol_63"]))))
                * (1.0 + 0.45 * max(0.0, float(r["composite_score"])))
                for r in selected_rows
            }
            projected = _project_constrained_weights(
                raw_weights=raw_weights,
                sector_map=sector_map,
                max_single=0.20,
                max_sector=0.40,
            )
            total_w = sum(projected.values())
            if total_w > 0.0:
                target_gross = min(1.0, max(0.0, risk_budget_mult))
                scale = min(1.0, target_gross / total_w)
                weights = {s: float(val * scale) for s, val in projected.items()}

        def _reason(r: dict[str, Any]) -> str:
            if not r["above_sma100"]:
                return "BELOW_SMA100"
            if r["ofi_20"] <= -0.05:
                return "NEG_ORDERFLOW"
            return "RANK_OUTSIDE_TOP_K"

        signals = _build_stock_signals(metrics_rows, weights, holdings, _reason)
        return TargetPortfolio(
            date=as_of_str,
            regime_breadth=float(breadth),
            gross_exposure=float(sum(weights.values())),
            weights=weights,
            signals=signals,
            blocked_by_news=blocked_by_news,
        )


def create_strategy(strategy_id: str, config: StrategyConfig | None = None) -> Any:
    """Instantiate the strategy class corresponding to strategy_id."""
    cfg = config if config is not None else StrategyConfig()
    if strategy_id == "hybrid_alpha":
        return HybridEquityAlphaStrategy(cfg)
    if strategy_id == "pure_momentum":
        return PureMomentumStrategy(cfg)
    if strategy_id == "quality_reversion":
        return QualityReversionStrategy(cfg)
    if strategy_id == "sector_rotation":
        return SectorRotationStrategy(cfg)
    if strategy_id == "equal_weight_15":
        return EqualWeight15Strategy(cfg)
    if strategy_id == "macro_orderflow_gamma":
        return MacroOrderflowGammaStrategy(cfg)
    if strategy_id == "ew_universe_unscaled":
        return EqualWeightUniverseControlStrategy(cfg, use_macro_budget=False)
    if strategy_id == "ew_universe_macro_scaled":
        return EqualWeightUniverseControlStrategy(cfg, use_macro_budget=True)
    raise ValueError(f"Unknown strategy_id: {strategy_id!r}")


def strategy_db_path(config: StrategyConfig, strategy_id: str) -> Path:
    """Return the SQLite paper-trading database path for a given strategy_id."""
    all_profiles = get_strategy_profiles(include_controls=True)
    if strategy_id not in all_profiles:
        raise ValueError(f"Unknown strategy_id: {strategy_id!r}")
    if strategy_id == "hybrid_alpha":
        return config.paper_db_path
    return config.data_dir / f"paper_{strategy_id}.db"
