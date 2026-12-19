"""6-strategy QuantBot Arena backtester, parallel paper-trading daemon, and live status reader."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from datetime import date, datetime, timezone
import hashlib
import inspect
import json
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any

import pandas as pd

from quantbot.backtest import (
    MissingOpenPolicy,
    RebalanceOrderPolicy,
    StopLossPolicy,
    _get_git_commit,
    _normalize_df,
    _serialize_effective_config,
    build_artifact_metadata,
    compute_metrics,
    run_backtest,
    run_benchmark_series,
    run_portfolio_simulation,
)
from quantbot.broker import LocalPaperBroker, get_process_ram_mb
from quantbot.calendar_us import last_trading_day
from quantbot.config import (
    SECTOR_MAP,
    TARGET_HURDLE_CAGR,
    StrategyConfig,
    assert_tradable_equity,
)
from quantbot.daemon import (
    _call_fetch_universe_panel,
    _compute_symbol_risk_metrics,
    _count_trading_days_elapsed,
    _extract_symbol_df,
    _select_candidate_symbols,
)
from quantbot.macro import (
    MacroDataProvider,
    MacroEvaluationResult,
    evaluate_macro_regime,
    evaluate_macro_regime_with_status,
)
from quantbot.microstructure import (
    GammaProfile,
    OptionsGammaAnalyzer,
    build_quant_microstructure_snapshot,
)
from quantbot.models import (
    NewsRiskSummary,
    NonEquityInstrumentError,
    Order,
    Position,
    Quote,
    TargetPortfolio,
)
from quantbot.strategies import (
    STRATEGY_PROFILES,
    StrategyProfile,
    _ensure_lowercase_ohlcv,
    create_strategy,
    get_strategy_profiles,
    strategy_db_path,
)

DAILY_SNAPSHOT_CUTOFF_POLICY = "nyse_16_00_et_close_eod_final_else_intraday"
VALID_MACRO_MISSING_POLICIES: tuple[str, ...] = ("neutral_fallback", "skip_rebalance")
CONTROL_DELIBERATE_DIFFS_VS_ACTIVE: dict[str, list[str]] = {
    "ew_universe_unscaled": [
        "No macro risk-budget scaling (always targets 100% gross across eligible equities).",
        "No active ranking/selection (no momentum, orderflow/OFI, pivots, GEX, or sector tilts).",
        "No stop-loss exits and no RSS news red-flag filter/exit.",
        "Distinct from equal_weight_15 (uses all eligible equities passing min_price, not top-15 sector-capped).",
    ],
    "ew_universe_macro_scaled": [
        "Shares the exact single-cycle macro budget target with macro_orderflow_gamma (uninvested weight stays in cash).",
        "No active ranking/selection (no momentum, orderflow/OFI, pivots, GEX, or sector tilts).",
        "No stop-loss exits and no RSS news red-flag filter/exit.",
        "Distinct from equal_weight_15 (uses all eligible equities passing min_price, not top-15 sector-capped).",
        "Comparing Control B vs macro_orderflow_gamma tests the bundle of active rules, not GEX in isolation.",
    ],
}


def _compute_config_hash(
    strat_cfg: StrategyConfig,
    profile: StrategyProfile,
    run_mode: str,
    macro_missing_policy: str,
) -> str:
    payload = {
        "effective_config": _serialize_effective_config(strat_cfg),
        "profile": asdict(profile),
        "run_mode": run_mode,
        "macro_missing_policy": macro_missing_policy,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
from quantbot.strategy import _slice_as_of


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _setup_arena_logger(log_path: Path) -> logging.Logger:
    """Configure rotating file + stdout logger for ArenaDaemon without duplicate handlers."""
    logger = logging.getLogger("quantbot.arena")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    arena_log = log_path.parent / "arena_daemon.log"
    arena_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        str(arena_log),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def _load_macro_panel_safe(config: StrategyConfig) -> dict[str, pd.Series]:
    """Load cached or live macro panel with graceful offline fallback to empty dict."""
    try:
        return MacroDataProvider(config.cache_db_path).fetch_macro_panel()
    except Exception:
        return {}


def compute_and_save_quant_intel(
    config: StrategyConfig,
    panel: dict[str, pd.DataFrame],
    macro_panel: dict[str, pd.Series],
    target_symbols: list[str],
    gamma_analyzer: OptionsGammaAnalyzer | None = None,
    fetch_live_options: bool = True,
    gamma_profiles: dict[str, GammaProfile] | None = None,
    intraday_5m: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Evaluate current macro regime and per-symbol microstructure intel, saving reports/quant_intel.json."""
    config.ensure_dirs()

    latest_dates: list[pd.Timestamp] = []
    if isinstance(panel, dict):
        for df in panel.values():
            if df is not None and not df.empty:
                ts = pd.Timestamp(df.index.max())
                if ts.tzinfo is not None:
                    ts = ts.tz_localize(None)
                latest_dates.append(ts)
    elif isinstance(panel, pd.DataFrame) and not panel.empty:
        ts = pd.Timestamp(panel.index.max())
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        latest_dates.append(ts)

    if not latest_dates:
        for series in macro_panel.values():
            if series is not None and not series.empty:
                ts = pd.Timestamp(series.index.max())
                if ts.tzinfo is not None:
                    ts = ts.tz_localize(None)
                latest_dates.append(ts)

    as_of_ts = max(latest_dates) if latest_dates else pd.Timestamp(last_trading_day())
    macro_snap = evaluate_macro_regime(macro_panel, as_of_ts)

    dedup_syms: list[str] = []
    seen: set[str] = set()
    norm_dfs: dict[str, pd.DataFrame] = {}
    for raw_sym in target_symbols:
        norm = raw_sym.strip().upper()
        assert_tradable_equity(norm)
        if norm in seen:
            continue
        df_raw = _extract_symbol_df(panel, norm)
        if df_raw is None or df_raw.empty:
            continue
        df_norm = _ensure_lowercase_ohlcv(_normalize_df(df_raw))
        df_slice = _slice_as_of(df_norm, as_of_ts)
        if df_slice.empty:
            continue
        seen.add(norm)
        dedup_syms.append(norm)
        norm_dfs[norm] = df_slice
        if len(dedup_syms) >= 20:
            break

    gamma_map: dict[str, GammaProfile] = dict(gamma_profiles) if gamma_profiles is not None else {}
    intra_map: dict[str, pd.DataFrame] = dict(intraday_5m) if intraday_5m is not None else {}

    if fetch_live_options and dedup_syms:
        analyzer = (
            gamma_analyzer
            if gamma_analyzer is not None
            else OptionsGammaAnalyzer(config.cache_db_path)
        )
        missing_gamma = [s for s in dedup_syms if s not in gamma_map]
        if missing_gamma:
            spot_map = {
                s: float(norm_dfs[s]["close"].iloc[-1])
                for s in missing_gamma
                if not norm_dfs[s].empty
            }
            try:
                fetched_gamma = analyzer.fetch_batch_gamma(missing_gamma, spot_map=spot_map)
                gamma_map.update(fetched_gamma)
            except NonEquityInstrumentError:
                raise
            except Exception:
                pass

        for sym in dedup_syms[:12]:
            if sym in intra_map:
                continue
            try:
                df_5m = analyzer.fetch_intraday_5m(sym)
                if df_5m is not None and not df_5m.empty:
                    intra_map[sym] = df_5m
            except NonEquityInstrumentError:
                raise
            except Exception:
                continue

    symbols_payload: dict[str, dict[str, Any]] = {}
    score_pairs: list[tuple[float, str]] = []
    for sym in dedup_syms:
        df_sym = norm_dfs[sym]
        df_intel = df_sym.iloc[-504:] if len(df_sym) > 504 else df_sym
        snap = build_quant_microstructure_snapshot(
            symbol=sym,
            df_slice=df_intel,
            intraday_5m_df=intra_map.get(sym),
            gamma_profile=gamma_map.get(sym),
        )
        symbols_payload[sym] = asdict(snap)
        score_pairs.append((float(snap.combined_score), sym))

    score_pairs.sort(key=lambda item: (-item[0], item[1]))
    radar_order = [sym for _, sym in score_pairs]

    payload: dict[str, Any] = {
        "generated_at": _utc_now_iso(),
        "macro": asdict(macro_snap),
        "symbols": symbols_payload,
        "radar_order": radar_order,
    }

    intel_path = config.reports_dir / "quant_intel.json"
    with intel_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


def effective_strategy_config(config: StrategyConfig, strategy_id: str) -> StrategyConfig:
    """Resolve effective StrategyConfig per strategy; preserve user overrides for hybrid_alpha."""
    all_profiles = get_strategy_profiles(include_controls=True)
    if strategy_id not in all_profiles:
        raise ValueError(f"Unknown strategy_id: {strategy_id!r}")
    profile = all_profiles[strategy_id]
    db_path = strategy_db_path(config, strategy_id)
    if strategy_id == "hybrid_alpha":
        # Preserve caller/env top_k, rebalance_every_n_days, and stop_loss_min_pct
        return replace(config, paper_db_path=db_path)
    return replace(
        config,
        paper_db_path=db_path,
        top_k=profile.top_k,
        rebalance_every_n_days=profile.rebalance_days,
        stop_loss_min_pct=(
            profile.stop_loss_pct
            if profile.use_stop_loss
            else config.stop_loss_min_pct
        ),
    )


def inspect_hybrid_backtest_vs_arena_paper_diff(config: StrategyConfig) -> dict[str, Any]:
    """Compare Hybrid config and execution semantics between backtest.run_backtest and ArenaDaemon."""
    profile = STRATEGY_PROFILES["hybrid_alpha"]
    legacy_arena_cfg = replace(
        config,
        paper_db_path=strategy_db_path(config, "hybrid_alpha"),
        top_k=profile.top_k,
        rebalance_every_n_days=profile.rebalance_days,
        stop_loss_min_pct=profile.stop_loss_pct,
    )
    aligned_arena_cfg = effective_strategy_config(config, "hybrid_alpha")

    legacy_diffs: dict[str, dict[str, Any]] = {}
    config_fields_diff: dict[str, dict[str, Any]] = {}
    for f in fields(StrategyConfig):
        if f.name in ("paper_db_path",):
            continue
        bt_val = getattr(config, f.name)
        leg_val = getattr(legacy_arena_cfg, f.name)
        al_val = getattr(aligned_arena_cfg, f.name)
        if bt_val != leg_val:
            legacy_diffs[f.name] = {"backtest": bt_val, "legacy_arena_paper": leg_val}
        if bt_val != al_val:
            config_fields_diff[f.name] = {"backtest": bt_val, "arena_paper": al_val}

    return {
        "strategy_id": "hybrid_alpha",
        "legacy_config_diffs_fixed": legacy_diffs,
        "config_fields_diff": config_fields_diff,
        "execution_and_signal_diffs": [
            {
                "aspect": "slippage_model",
                "backtest": "flat config.base_slippage_bps",
                "arena_paper": "max(config.base_slippage_bps, 0.02 * daily_vol_bps)",
                "status": "intentional_difference_kept_explicit",
            },
            {
                "aspect": "stop_evaluation_timing",
                "backtest": "close_trigger_next_open_fill (NOT intraday)",
                "arena_paper": "live_quote_immediate_market_fill",
                "status": "intentional_difference_kept_explicit",
            },
            {
                "aspect": "stop_cooldown",
                "backtest": f"{config.cooldown_days} trading sessions persistent",
                "arena_paper": "stopped_today in-memory only (not persisted across restarts)",
                "status": "known_divergence_to_address_separately",
            },
            {
                "aspect": "news_sentiment_filter",
                "backtest": "None (not historically available)",
                "arena_paper": "Yahoo RSS red_flag block + -4% defensive exit",
                "status": "live_only_data",
            },
            {
                "aspect": "buy_sizing_and_rounding",
                "backtest": "exact float up to available cash",
                "arena_paper": "0.995 cash buffer + floor to 6 decimals",
                "status": "intentional_live_safety_margin",
            },
            {
                "aspect": "quarterly_ic_cadence",
                "backtest": "loop i >= learning_horizon_days and i % learning_horizon_days == 0",
                "arena_paper": "per-cycle trading_days_since_last >= learning_horizon_days",
                "status": "known_cadence_difference",
            },
        ],
    }


def run_strategy_backtest(
    strategy_id: str,
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    sector_map: dict[str, str],
    config: StrategyConfig,
    slippage_bps: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    macro_panel: dict[str, pd.Series] | None = None,
    missing_open_policy: MissingOpenPolicy = "expire",
) -> dict[str, Any]:
    """Run causal next-day-open backtest for any registered arena strategy via canonical engine."""
    if strategy_id not in STRATEGY_PROFILES:
        raise ValueError(f"Unknown strategy_id: {strategy_id!r}")
    for sym in panel:
        assert_tradable_equity(sym)

    profile = STRATEGY_PROFILES[strategy_id]
    if strategy_id == "hybrid_alpha":
        return run_backtest(
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=config,
            slippage_bps=slippage_bps,
            start_date=start_date,
            end_date=end_date,
            name=profile.name,
            enable_learning=True,
            missing_open_policy=missing_open_policy,
        )

    strategy = create_strategy(strategy_id, config)
    eff_macro_panel = macro_panel
    if eff_macro_panel is None and strategy_id == "macro_orderflow_gamma":
        eff_macro_panel = _load_macro_panel_safe(config)
    sig_params = inspect.signature(strategy.compute_signals).parameters
    compute_kwargs: dict[str, Any] = {}
    if eff_macro_panel is not None and "macro_panel" in sig_params:
        compute_kwargs["macro_panel"] = eff_macro_panel

    def _target_fn(
        dt: pd.Timestamp,
        _day_idx: int,
        clean_panel: dict[str, pd.DataFrame],
        active_holdings: set[str],
        _learner: Any,
    ) -> tuple[dict[str, float], dict[str, float] | None, dict[str, bool] | None]:
        target: TargetPortfolio = strategy.compute_signals(
            as_of_date=dt,
            panel=clean_panel,
            sector_map=sector_map,
            current_holdings=active_holdings,
            **compute_kwargs,
        )
        return target.weights, None, None

    return run_portfolio_simulation(
        panel=panel,
        benchmark_df=benchmark_df,
        sector_map=sector_map,
        config=config,
        target_weights_fn=_target_fn,
        name=profile.name,
        rebalance_mode="every_n_days",
        rebalance_every_n_days=profile.rebalance_days,
        use_warmup=True,
        stop_policy=StopLossPolicy(
            enabled=profile.use_stop_loss,
            stop_loss_pct=profile.stop_loss_pct,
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
        annual_drag=0.0,
        start_date=start_date,
        end_date=end_date,
        enable_learning=False,
        missing_open_policy=missing_open_policy,
    )


def _align_curve_payload(
    eq: pd.Series,
    dd: pd.Series,
    base_index: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Align equity and drawdown series onto base_index for JSON serialization."""
    if base_index.empty or eq.empty:
        return {"dates": [], "equity": [], "drawdown": []}
    if not eq.index.equals(base_index):
        aligned_eq = eq.reindex(base_index).ffill().bfill()
        aligned_dd = aligned_eq / aligned_eq.cummax() - 1.0
    else:
        aligned_eq = eq
        aligned_dd = dd
    return {
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in base_index],
        "equity": [round(float(v), 2) for v in aligned_eq.to_numpy(dtype=float)],
        "drawdown": [round(float(v), 6) for v in aligned_dd.to_numpy(dtype=float)],
    }


def run_arena_backtest(
    panel: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    sector_map: dict[str, str],
    config: StrategyConfig,
    macro_panel: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    """Run all 6 arena strategies, walk-forward splits, 20bps stress, S&P 500, and 10% hurdle."""
    config.ensure_dirs()

    eff_macro_panel = macro_panel
    if eff_macro_panel is None and "macro_orderflow_gamma" in STRATEGY_PROFILES:
        eff_macro_panel = _load_macro_panel_safe(config)

    full_results: dict[str, dict[str, Any]] = {}
    for sid in STRATEGY_PROFILES:
        full_results[sid] = run_strategy_backtest(
            strategy_id=sid,
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=config,
            slippage_bps=config.base_slippage_bps,
            macro_panel=eff_macro_panel,
        )

    primary = full_results["hybrid_alpha"]
    base_start = primary["metrics"].start_date
    base_end = primary["metrics"].end_date
    base_index: pd.DatetimeIndex = primary["equity_curve"].index

    if base_index.empty:
        for res in full_results.values():
            if not res["equity_curve"].empty:
                base_start = res["metrics"].start_date
                base_end = res["metrics"].end_date
                base_index = res["equity_curve"].index
                break

    wf_2018_2021: dict[str, dict[str, Any]] = {}
    wf_2022_2026: dict[str, dict[str, Any]] = {}
    stress_20bps: dict[str, dict[str, Any]] = {}

    for sid in STRATEGY_PROFILES:
        wf_2018_2021[sid] = run_strategy_backtest(
            strategy_id=sid,
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=config,
            slippage_bps=config.base_slippage_bps,
            start_date=base_start or None,
            end_date="2021-12-31",
            macro_panel=eff_macro_panel,
        )
        wf_2022_2026[sid] = run_strategy_backtest(
            strategy_id=sid,
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=config,
            slippage_bps=config.base_slippage_bps,
            start_date="2022-01-01",
            end_date=base_end or None,
            macro_panel=eff_macro_panel,
        )
        stress_20bps[sid] = run_strategy_backtest(
            strategy_id=sid,
            panel=panel,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            config=config,
            slippage_bps=config.stress_slippage_bps,
            start_date=base_start or None,
            end_date=base_end or None,
            macro_panel=eff_macro_panel,
        )

    if benchmark_df is not None and not benchmark_df.empty and base_start and base_end:
        benchmark_sp500 = run_benchmark_series(
            benchmark_df=benchmark_df,
            start_date=base_start,
            end_date=base_end,
            initial_capital=config.initial_capital,
        )
    else:
        empty_s = pd.Series(dtype=float)
        benchmark_sp500 = {
            "metrics": compute_metrics("S&P 500 (^GSPC)", empty_s, [], 0.0),
            "equity_curve": empty_s,
            "drawdown_curve": empty_s,
            "trades": [],
        }

    if len(base_index) > 0:
        hurdle_vals = [
            float(config.initial_capital) * ((1.0 + TARGET_HURDLE_CAGR) ** (i / 252.0))
            for i in range(len(base_index))
        ]
        hurdle_eq = pd.Series(hurdle_vals, index=base_index, dtype=float)
        hurdle_dd = hurdle_eq / hurdle_eq.cummax() - 1.0
    else:
        hurdle_eq = pd.Series(dtype=float)
        hurdle_dd = pd.Series(dtype=float)

    hurdle_10pct = {
        "metrics": compute_metrics("10% Annual Hurdle", hurdle_eq, [], 0.0),
        "equity_curve": hurdle_eq,
        "drawdown_curve": hurdle_dd,
        "trades": [],
    }

    all_curves_src: dict[str, dict[str, Any]] = {
        **full_results,
        "benchmark_sp500": benchmark_sp500,
        "hurdle_10pct": hurdle_10pct,
    }

    metadata = build_artifact_metadata(
        config=config,
        panel=panel,
        benchmark_df=benchmark_df,
        start_date=base_start,
        end_date=base_end,
        n_sessions=len(base_index),
        run_prefix="arena",
        macro_panel=eff_macro_panel,
        missing_open_policy=str(primary.get("missing_open_policy", "expire")),  # type: ignore[arg-type]
        live_only_signals_not_used=["options_gamma_gex", "intraday_5m_vwap_cvd", "rss_news_sentiment"],
    )
    payload: dict[str, Any] = {
        **metadata,
        "initial_capital": float(config.initial_capital),
        "profiles": {sid: asdict(profile) for sid, profile in STRATEGY_PROFILES.items()},
        "metrics": {key: asdict(res["metrics"]) for key, res in all_curves_src.items()},
        "walk_forward": {
            "2018_2021": {sid: asdict(res["metrics"]) for sid, res in wf_2018_2021.items()},
            "2022_2026": {sid: asdict(res["metrics"]) for sid, res in wf_2022_2026.items()},
        },
        "stress_20bps": {sid: asdict(res["metrics"]) for sid, res in stress_20bps.items()},
        "curves": {
            key: _align_curve_payload(res["equity_curve"], res["drawdown_curve"], base_index)
            for key, res in all_curves_src.items()
        },
    }

    report_path = config.reports_dir / "arena_metrics.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return {
        "strategies": full_results,
        "walk_forward": {"2018_2021": wf_2018_2021, "2022_2026": wf_2022_2026},
        "stress_20bps": stress_20bps,
        "benchmark_sp500": benchmark_sp500,
        "hurdle_10pct": hurdle_10pct,
        "report_path": str(report_path),
        "payload": payload,
    }


class ArenaDaemon:
    """Autonomous multi-strategy paper-trading daemon running the 6 arena strategies (plus optional EW controls)."""

    def __init__(
        self,
        config: StrategyConfig,
        provider: Any | None = None,
        news_analyzer: Any | None = None,
        sector_map: dict[str, str] | None = None,
        macro_provider: MacroDataProvider | None = None,
        gamma_analyzer: OptionsGammaAnalyzer | None = None,
        *,
        include_controls: bool = False,
        run_id: str | None = None,
        run_mode: str = "pilot",
        macro_missing_policy: str = "neutral_fallback",
    ) -> None:
        if run_mode not in ("pilot", "formal"):
            raise ValueError(f"Invalid run_mode {run_mode!r}; expected 'pilot' or 'formal'.")
        if macro_missing_policy not in VALID_MACRO_MISSING_POLICIES:
            raise ValueError(
                f"Invalid macro_missing_policy {macro_missing_policy!r}; "
                f"expected one of {VALID_MACRO_MISSING_POLICIES}."
            )

        self.config = config
        self.config.ensure_dirs()
        self.sector_map = dict(sector_map) if sector_map is not None else dict(SECTOR_MAP)
        self.include_controls = bool(include_controls)
        self.run_mode = str(run_mode)
        self.run_id = run_id.strip() if (run_id and run_id.strip()) else f"{self.run_mode}-default"
        self.macro_missing_policy = str(macro_missing_policy)
        self.profiles: dict[str, StrategyProfile] = get_strategy_profiles(
            include_controls=self.include_controls
        )
        self.logger = _setup_arena_logger(self.config.log_path)

        if provider is not None:
            self.provider = provider
        else:
            from quantbot.data_provider import YahooDataProvider

            self.provider = YahooDataProvider(self.config.cache_db_path)

        if news_analyzer is not None:
            self.news_analyzer = news_analyzer
        else:
            from quantbot.news_sentiment import YahooRSSNewsAnalyzer

            self.news_analyzer = YahooRSSNewsAnalyzer()

        self.macro_provider = (
            macro_provider
            if macro_provider is not None
            else MacroDataProvider(self.config.cache_db_path)
        )
        self.gamma_analyzer = (
            gamma_analyzer
            if gamma_analyzer is not None
            else OptionsGammaAnalyzer(self.config.cache_db_path)
        )

        self.configs: dict[str, StrategyConfig] = {}
        self.config_hashes: dict[str, str] = {}
        self.brokers: dict[str, LocalPaperBroker] = {}
        self.strategies: dict[str, Any] = {}

        for sid, profile in self.profiles.items():
            strat_cfg = effective_strategy_config(self.config, sid)
            self.configs[sid] = strat_cfg
            self.config_hashes[sid] = _compute_config_hash(
                strat_cfg,
                profile,
                self.run_mode,
                self.macro_missing_policy,
            )
            self.brokers[sid] = LocalPaperBroker(strat_cfg, sector_map=self.sector_map)
            self.strategies[sid] = create_strategy(sid, strat_cfg)

        self._stop_requested: bool = False
        self._register_signals()

    def _register_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle_stop(signum: int, _frame: Any) -> None:
            self.logger.info("ArenaDaemon received signal %s; requesting graceful shutdown.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

    def _init_learner(
        self,
        broker: LocalPaperBroker,
        strat_cfg: StrategyConfig,
        panel: Any,
    ) -> Any:
        """Load persisted AdaptiveQuantLearner state or bootstrap from panel."""
        try:
            from quantbot.learner import AdaptiveQuantLearner
        except Exception as exc:
            self.logger.warning("AdaptiveQuantLearner unavailable: %s", exc)
            return None

        loaded_state = broker.load_learner_state()
        if loaded_state is not None:
            return AdaptiveQuantLearner(strat_cfg, state=loaded_state)

        learner = AdaptiveQuantLearner(strat_cfg)
        try:
            boot_state, boot_pms, boot_events = learner.bootstrap_from_history(panel, self.sector_map)
            learner = AdaptiveQuantLearner(strat_cfg, state=boot_state)
            broker.save_learner_state(learner.state)
            for pm in boot_pms:
                broker.record_postmortem(pm)
            for ev in boot_events:
                broker.record_learning_event(ev)
            return learner
        except Exception as exc:
            self.logger.warning("Learner bootstrap_from_history failed (%s); using default_state.", exc)
            default_state = AdaptiveQuantLearner.default_state(strat_cfg)
            learner = AdaptiveQuantLearner(strat_cfg, state=default_state)
            try:
                broker.save_learner_state(learner.state)
            except Exception:
                pass
            return learner

    def _record_closed_trade_postmortem(
        self,
        broker: LocalPaperBroker,
        learner: Any,
        trade_id: str,
        symbol: str,
        exit_date: str,
        exit_reason: str,
        fill_price: float,
        quantity: float,
        fee: float,
        avg_cost: float,
    ) -> None:
        if learner is None:
            return
        pnl = (fill_price - avg_cost) * quantity - fee
        return_pct = (fill_price / avg_cost - 1.0) if avg_cost > 0.0 else 0.0
        try:
            pm = learner.record_closed_trade(
                trade_id=trade_id,
                symbol=symbol,
                exit_date=exit_date,
                exit_reason=exit_reason,
                pnl=pnl,
                return_pct=return_pct,
            )
            broker.record_postmortem(pm)
        except Exception as exc:
            self.logger.warning("Failed recording closed-trade postmortem for %s: %s", symbol, exc)

    def _run_strategy_cycle(
        self,
        strategy_id: str,
        panel: Any,
        quotes: dict[str, Quote],
        news_risks: dict[str, NewsRiskSummary],
        as_of_date: str,
        now_iso: str,
        market_open: bool,
        force_rebalance: bool,
        macro_panel: dict[str, pd.Series] | None = None,
        gamma_profiles: dict[str, GammaProfile] | None = None,
        intraday_5m: dict[str, pd.DataFrame] | None = None,
        *,
        macro_eval: MacroEvaluationResult | None = None,
        shared_macro_budget: float | None = None,
        macro_budget_note: str | None = None,
        skip_rebalance_due_to_macro: bool = False,
        git_commit: str | None = None,
        news_data_status: str = "unknown",
        gamma_data_status: str = "unknown",
        intraday_data_status: str = "unknown",
        persist_snapshot: bool = True,
    ) -> dict[str, Any]:
        profile = self.profiles.get(strategy_id) or get_strategy_profiles(include_controls=True)[strategy_id]
        strat_cfg = self.configs[strategy_id]
        broker = self.brokers[strategy_id]
        strategy = self.strategies[strategy_id]

        if profile.use_news_exit:
            broker.record_news_alerts(news_risks)
        snapshot = broker.mark_to_market(quotes)
        positions: dict[str, Position] = broker.get_positions()

        learner = (
            self._init_learner(broker, strat_cfg, panel)
            if profile.use_learner
            else None
        )
        if learner is not None:
            pending_stops = broker.get_pending_stop_evals()
            if pending_stops:
                try:
                    matured_pms, matured_evs = learner.evaluate_matured_stops(
                        as_of_date, pending_stops, panel
                    )
                    for pm in matured_pms:
                        broker.record_postmortem(pm)
                    for ev in matured_evs:
                        broker.record_learning_event(ev)
                    if matured_pms or matured_evs:
                        broker.save_learner_state(learner.state)
                except Exception as exc:
                    self.logger.warning("[%s] Failed evaluating matured stops: %s", strategy_id, exc)

            try:
                ic_event = learner.update_quarterly_ic(as_of_date, panel, self.sector_map)
                if ic_event is not None:
                    broker.record_learning_event(ic_event)
            except Exception as exc:
                self.logger.warning("[%s] Quarterly IC update failed: %s", strategy_id, exc)

        eff_stop_pct = (
            float(learner.state.dynamic_stop_pct)
            if learner is not None
            else float(profile.stop_loss_pct)
        )

        fills_summary: list[dict[str, Any]] = []
        stops_triggered: list[str] = []
        stopped_today: set[str] = set()

        # 1. Defensive trailing stops & news red-flag exits
        for sym, pos in list(positions.items()):
            quote = quotes.get(sym)
            ref_price = quote.price if (quote and quote.price > 0) else pos.last_price
            inst_type = quote.instrument_type if quote else "EQUITY"
            sym_df = _extract_symbol_df(panel, sym)
            atr_20, daily_vol_bps, last_day_ret = _compute_symbol_risk_metrics(sym_df, ref_price)

            trailing_hit = False
            if profile.use_stop_loss:
                stop_dist = max(
                    strat_cfg.stop_loss_atr_mult * atr_20,
                    eff_stop_pct * pos.peak_price,
                )
                trailing_hit = ref_price < (pos.peak_price - stop_dist)

            nr = news_risks.get(sym)
            news_hit = bool(
                profile.use_news_exit and nr is not None and nr.red_flag and last_day_ret <= -0.04
            )

            if trailing_hit or news_hit:
                reason = "trailing_stop" if trailing_hit else "news_red_flag_drop"
                cid = f"{strategy_id}-{'stop' if trailing_hit else 'news'}-{as_of_date}-{sym}"
                order = Order(
                    client_order_id=cid,
                    symbol=sym,
                    side="SELL",
                    quantity=pos.quantity,
                    order_type="MARKET",
                    ref_price=ref_price,
                    reason=reason,
                    created_at=now_iso,
                )
                try:
                    fill = broker.submit_order(
                        order,
                        daily_vol_bps=daily_vol_bps,
                        instrument_type=inst_type,
                    )
                    stops_triggered.append(sym)
                    stopped_today.add(sym)
                    fills_summary.append(
                        {
                            "client_order_id": fill.client_order_id,
                            "symbol": fill.symbol,
                            "side": fill.side,
                            "quantity": fill.quantity,
                            "fill_price": fill.fill_price,
                            "reason": reason,
                        }
                    )
                    self._record_closed_trade_postmortem(
                        broker=broker,
                        learner=learner,
                        trade_id=fill.client_order_id,
                        symbol=fill.symbol,
                        exit_date=as_of_date,
                        exit_reason=reason,
                        fill_price=fill.fill_price,
                        quantity=fill.quantity,
                        fee=fill.fee,
                        avg_cost=pos.avg_cost,
                    )
                except Exception as exc:
                    self.logger.error("[%s] Defensive exit failed for %s: %s", strategy_id, sym, exc)

        # 2. Scheduled or forced rebalance
        last_rebal = broker.get_last_rebalance_date()
        days_elapsed = (
            _count_trading_days_elapsed(panel, last_rebal, as_of_date)
            if last_rebal is not None
            else profile.rebalance_days
        )
        should_rebalance = (
            force_rebalance
            or last_rebal is None
            or days_elapsed >= profile.rebalance_days
        )

        rebalanced = False
        rebalance_status = "not_due"
        target_gross_exposure: float | None = None
        if should_rebalance and skip_rebalance_due_to_macro and profile.uses_macro_budget:
            rebalance_status = "skipped_missing_macro"
            self.logger.warning(
                "[%s] Skipping rebalance on %s due to missing macro data (policy=skip_rebalance).",
                strategy_id,
                as_of_date,
            )
        elif should_rebalance:
            positions = broker.get_positions()
            snapshot = broker.get_snapshot()
            sig_params = inspect.signature(strategy.compute_signals).parameters
            compute_kwargs: dict[str, Any] = {}
            if learner is not None and "learner_state" in sig_params:
                compute_kwargs["learner_state"] = learner.state
            if macro_panel is not None and "macro_panel" in sig_params:
                compute_kwargs["macro_panel"] = macro_panel
            if macro_eval is not None and "macro_snapshot" in sig_params:
                compute_kwargs["macro_snapshot"] = macro_eval.snapshot
            if (
                profile.uses_macro_budget
                and shared_macro_budget is not None
                and "macro_budget_override" in sig_params
            ):
                compute_kwargs["macro_budget_override"] = float(shared_macro_budget)
            if gamma_profiles is not None and "gamma_profiles" in sig_params:
                compute_kwargs["gamma_profiles"] = gamma_profiles
            if intraday_5m is not None and "intraday_5m" in sig_params:
                compute_kwargs["intraday_5m"] = intraday_5m

            target: TargetPortfolio = strategy.compute_signals(
                as_of_date,
                panel,
                self.sector_map,
                set(positions.keys()),
                news_risks if profile.use_news_exit else None,
                **compute_kwargs,
            )

            target_weights = {
                sym: w
                for sym, w in target.weights.items()
                if sym not in stopped_today and w > 0.0
            }
            for sym in target_weights:
                assert_tradable_equity(sym, "EQUITY")
            target_gross_exposure = float(sum(target_weights.values()))

            missing_quote_syms = [s for s in target_weights if s not in quotes]
            if missing_quote_syms:
                extra_quotes = self.provider.fetch_live_quotes(missing_quote_syms)
                quotes.update(extra_quotes)

            signal_map = {s.symbol: s for s in target.signals}
            min_trade_dollars = (
                float(profile.min_trade_dollars_override)
                if profile.min_trade_dollars_override is not None
                else max(15.0, 0.005 * snapshot.equity)
            )
            eff_band_pct = (
                float(profile.rebalance_band_override)
                if profile.rebalance_band_override is not None
                else float(strat_cfg.rebalance_band_pct)
            )
            band_dollars = max(min_trade_dollars, eff_band_pct * snapshot.equity)

            sell_orders: list[tuple[Order, float, str | None]] = []
            buy_orders: list[tuple[Order, float, str | None]] = []

            for sym, pos in positions.items():
                target_w = target_weights.get(sym, 0.0)
                target_val = snapshot.equity * target_w
                quote = quotes.get(sym)
                ref_price = quote.price if (quote and quote.price > 0) else pos.last_price
                inst_type = quote.instrument_type if quote else "EQUITY"
                current_val = pos.quantity * ref_price
                delta_val = target_val - current_val
                threshold = min_trade_dollars if target_w <= 0.0 else band_dollars
                if delta_val < -threshold and ref_price > 0:
                    sell_qty = (
                        pos.quantity
                        if target_w <= 0.0
                        else min(pos.quantity, (-delta_val) / ref_price)
                    )
                    if sell_qty > 1e-6:
                        sig = signal_map.get(sym)
                        sym_df = _extract_symbol_df(panel, sym)
                        _, vol_bps, _ = _compute_symbol_risk_metrics(sym_df, ref_price)
                        if sig and sig.annualized_vol > 0:
                            vol_bps = max(50.0, (sig.annualized_vol / math.sqrt(252.0)) * 10_000.0)
                        sell_orders.append(
                            (
                                Order(
                                    client_order_id=f"{strategy_id}-rebal-{as_of_date}-{sym}-SELL",
                                    symbol=sym,
                                    side="SELL",
                                    quantity=round(sell_qty, 6),
                                    order_type="MARKET",
                                    ref_price=ref_price,
                                    reason="rebalance_exit" if target_w <= 0.0 else "rebalance_trim",
                                    created_at=now_iso,
                                ),
                                vol_bps,
                                inst_type,
                            )
                        )

            for order, vol_bps, inst_type in sell_orders:
                pre_pos = positions.get(order.symbol)
                try:
                    fill = broker.submit_order(
                        order,
                        daily_vol_bps=vol_bps,
                        instrument_type=inst_type,
                    )
                    fills_summary.append(
                        {
                            "client_order_id": fill.client_order_id,
                            "symbol": fill.symbol,
                            "side": fill.side,
                            "quantity": fill.quantity,
                            "fill_price": fill.fill_price,
                            "reason": order.reason,
                        }
                    )
                    if pre_pos is not None:
                        self._record_closed_trade_postmortem(
                            broker=broker,
                            learner=learner,
                            trade_id=fill.client_order_id,
                            symbol=fill.symbol,
                            exit_date=as_of_date,
                            exit_reason=order.reason,
                            fill_price=fill.fill_price,
                            quantity=fill.quantity,
                            fee=fill.fee,
                            avg_cost=pre_pos.avg_cost,
                        )
                except Exception as exc:
                    self.logger.error("[%s] Rebalance SELL failed for %s: %s", strategy_id, order.symbol, exc)

            snapshot = broker.get_snapshot()
            positions = broker.get_positions()
            available_cash = snapshot.cash

            for sym, target_w in sorted(target_weights.items()):
                target_val = snapshot.equity * target_w
                pos = positions.get(sym)
                quote = quotes.get(sym)
                sig = signal_map.get(sym)
                ref_price = (
                    quote.price
                    if (quote and quote.price > 0)
                    else (sig.close if (sig and sig.close > 0) else (pos.last_price if pos else 0.0))
                )
                if ref_price <= 0:
                    continue
                inst_type = quote.instrument_type if quote else "EQUITY"
                current_val = (pos.quantity * ref_price) if pos else 0.0
                delta_val = target_val - current_val
                buy_threshold = min_trade_dollars if pos is None else band_dollars
                if delta_val > buy_threshold:
                    spend_val = min(delta_val, available_cash * 0.995)
                    buy_qty = math.floor((spend_val / ref_price) * 1e6) / 1e6
                    if buy_qty > 1e-6:
                        sym_df = _extract_symbol_df(panel, sym)
                        _, vol_bps, _ = _compute_symbol_risk_metrics(sym_df, ref_price)
                        if sig and sig.annualized_vol > 0:
                            vol_bps = max(50.0, (sig.annualized_vol / math.sqrt(252.0)) * 10_000.0)
                        buy_orders.append(
                            (
                                Order(
                                    client_order_id=f"{strategy_id}-rebal-{as_of_date}-{sym}-BUY",
                                    symbol=sym,
                                    side="BUY",
                                    quantity=buy_qty,
                                    order_type="MARKET",
                                    ref_price=ref_price,
                                    reason="rebalance_buy",
                                    created_at=now_iso,
                                ),
                                vol_bps,
                                inst_type,
                            )
                        )
                        available_cash = max(0.0, available_cash - buy_qty * ref_price)

            for order, vol_bps, inst_type in buy_orders:
                try:
                    fill = broker.submit_order(
                        order,
                        daily_vol_bps=vol_bps,
                        instrument_type=inst_type,
                    )
                    fills_summary.append(
                        {
                            "client_order_id": fill.client_order_id,
                            "symbol": fill.symbol,
                            "side": fill.side,
                            "quantity": fill.quantity,
                            "fill_price": fill.fill_price,
                            "reason": order.reason,
                        }
                    )
                except Exception as exc:
                    self.logger.error("[%s] Rebalance BUY failed for %s: %s", strategy_id, order.symbol, exc)

            broker.set_last_rebalance_date(as_of_date)
            rebalanced = True
            rebalance_status = "rebalanced"

        # 3. Final mark-to-market, learner persistence, audit snapshot, and heartbeat
        snapshot = broker.mark_to_market(quotes)
        positions_after = broker.get_positions()
        positions_value = float(sum(p.quantity * p.last_price for p in positions_after.values()))
        nav = float(snapshot.equity)
        cash = float(snapshot.cash)

        if learner is not None:
            try:
                broker.save_learner_state(learner.state)
            except Exception as exc:
                self.logger.warning("[%s] Failed saving learner state: %s", strategy_id, exc)

        null_reasons: dict[str, str] = {}
        if target_gross_exposure is None:
            null_reasons["target_gross_exposure"] = (
                "rebalance_skipped_missing_macro"
                if rebalance_status == "skipped_missing_macro"
                else "no_rebalance_this_cycle"
            )

        realized_gross_exposure: float | None = None
        if nav > 0.0:
            realized_gross_exposure = float(positions_value / nav)
        else:
            null_reasons["realized_gross_exposure"] = "non_positive_nav"

        macro_budget_target: float | None = None
        macro_regime: str | None = None
        if not profile.uses_macro_budget:
            null_reasons["macro_budget_target"] = "not_applicable_unscaled_strategy"
            null_reasons["macro_regime"] = "not_applicable_unscaled_strategy"
        elif macro_eval is None:
            null_reasons["macro_budget_target"] = "macro_not_evaluated"
            null_reasons["macro_regime"] = "macro_not_evaluated"
        elif macro_eval.status == "MISSING_ALL":
            null_reasons["macro_regime"] = "all_macro_symbols_missing"
            if self.macro_missing_policy == "skip_rebalance":
                null_reasons["macro_budget_target"] = "all_macro_symbols_missing_skip_rebalance"
            else:
                macro_budget_target = float(shared_macro_budget if shared_macro_budget is not None else 1.0)
        else:
            macro_regime = macro_eval.snapshot.regime
            macro_budget_target = float(
                shared_macro_budget if shared_macro_budget is not None else macro_eval.snapshot.risk_budget_mult
            )

        refs = broker.get_session_order_and_fill_refs(as_of_date)
        if refs["missing_ref_price"]:
            null_reasons["simulated_slippage_usd"] = "missing_order_ref_price"
            null_reasons["simulated_total_cost_usd"] = "missing_order_ref_price"

        snapshot_kind = "INTRADAY" if market_open else "EOD_FINAL"
        data_status: dict[str, Any] = {
            "macro_status": macro_eval.status if macro_eval is not None else "NOT_EVALUATED",
            "macro_fallback_used": bool(macro_eval.fallback_used) if macro_eval is not None else False,
            "macro_available_count": len(macro_eval.available_symbols) if macro_eval is not None else 0,
            "macro_missing_symbols": list(macro_eval.missing_symbols) if macro_eval is not None else [],
            "macro_policy": self.macro_missing_policy if profile.uses_macro_budget else "not_applicable",
            "macro_note": macro_budget_note or (macro_eval.note if macro_eval is not None else "not_evaluated"),
            "news_status": news_data_status if profile.use_news_exit else "disabled_for_control",
            "gamma_status": gamma_data_status,
            "intraday_status": intraday_data_status,
            "rebalance_status": rebalance_status,
            "force_rebalance": bool(force_rebalance),
        }

        snapshot_status = "disabled"
        if persist_snapshot:
            snapshot_status = broker.upsert_daily_audit_snapshot(
                {
                    "run_id": self.run_id,
                    "run_mode": self.run_mode,
                    "strategy_id": strategy_id,
                    "session_date": as_of_date,
                    "valuation_timestamp": now_iso,
                    "snapshot_kind": snapshot_kind,
                    "cutoff_policy": DAILY_SNAPSHOT_CUTOFF_POLICY,
                    "git_commit": git_commit or _get_git_commit(),
                    "config_hash": self.config_hashes.get(
                        strategy_id,
                        _compute_config_hash(
                            strat_cfg,
                            profile,
                            self.run_mode,
                            self.macro_missing_policy,
                        ),
                    ),
                    "nav": nav,
                    "cash": cash,
                    "positions_value": positions_value,
                    "target_gross_exposure": target_gross_exposure,
                    "realized_gross_exposure": realized_gross_exposure,
                    "macro_budget_target": macro_budget_target,
                    "macro_regime": macro_regime,
                    "simulated_slippage_usd": refs["simulated_slippage_usd"],
                    "simulated_fees_usd": refs["simulated_fees_usd"],
                    "simulated_total_cost_usd": refs["simulated_total_cost_usd"],
                    "data_status": data_status,
                    "null_reasons": null_reasons,
                    "order_ids": refs["order_ids"],
                    "fill_order_ids": refs["fill_order_ids"],
                }
            )

        hb_note = (
            f"run_id={self.run_id} strategy={strategy_id} as_of={as_of_date} "
            f"rebalanced={rebalanced} rebal_status={rebalance_status} "
            f"orders={len(fills_summary)} stops={len(stops_triggered)} snap={snapshot_status}"
        )
        broker.record_heartbeat(market_open=market_open, status="OK", note=hb_note)

        init_cap = float(strat_cfg.initial_capital)
        return_pct = ((nav / init_cap) - 1.0) if init_cap > 0.0 else 0.0

        result_entry: dict[str, Any] = {
            "strategy_id": strategy_id,
            "name": profile.name,
            "short_name": profile.short_name,
            "badge": profile.badge,
            "color": profile.color,
            "is_control": bool(profile.is_control),
            "db_path": str(broker.db_path),
            "equity": nav,
            "cash": cash,
            "positions_value": positions_value,
            "return_pct": return_pct,
            "drawdown_pct": snapshot.drawdown_pct,
            "gross_exposure": snapshot.gross_exposure,
            "target_gross_exposure": target_gross_exposure,
            "realized_gross_exposure": realized_gross_exposure,
            "macro_budget_target": macro_budget_target,
            "positions_count": snapshot.positions_count,
            "rebalanced": rebalanced,
            "rebalance_status": rebalance_status,
            "snapshot_status": snapshot_status,
            "snapshot_kind": snapshot_kind,
            "orders_executed": len(fills_summary),
            "fills": fills_summary,
            "stops_triggered": stops_triggered,
            "last_rebalance_date": broker.get_last_rebalance_date(),
        }
        if strategy_id in CONTROL_DELIBERATE_DIFFS_VS_ACTIVE:
            result_entry["deliberate_diffs_vs_active"] = list(
                CONTROL_DELIBERATE_DIFFS_VS_ACTIVE[strategy_id]
            )
        return result_entry

    def run_once(self, force_rebalance: bool = False) -> dict[str, Any]:
        """Fetch market data once and execute one cycle across active strategies (and optional controls)."""
        from quantbot.calendar_us import is_market_open, last_trading_day, ny_now

        now = ny_now()
        market_open = bool(is_market_open(now))
        ltd = last_trading_day(now.date())
        as_of_date = ltd.isoformat() if isinstance(ltd, date) else str(ltd)
        now_iso = _utc_now_iso()
        git_commit = _get_git_commit()

        universe_symbols = list(self.sector_map.keys())
        panel = _call_fetch_universe_panel(self.provider, universe_symbols, refresh=False)

        all_held: set[str] = set()
        for broker in self.brokers.values():
            all_held.update(broker.get_positions().keys())

        candidate_symbols = _select_candidate_symbols(panel, all_held, universe_symbols, top_n=25)
        for sym in candidate_symbols:
            assert_tradable_equity(sym, "EQUITY")

        quotes: dict[str, Quote] = self.provider.fetch_live_quotes(candidate_symbols)
        try:
            news_risks: dict[str, NewsRiskSummary] = self.news_analyzer.fetch_batch_news_risk(
                candidate_symbols
            )
            news_data_status = "ok" if news_risks else "empty"
        except Exception as exc:
            self.logger.warning("News batch fetch failed (%s); continuing with empty news map.", exc)
            news_risks = {}
            news_data_status = "fetch_error"

        macro_fetch_error: str | None = None
        try:
            macro_panel = self.macro_provider.fetch_macro_panel()
        except Exception as exc:
            self.logger.warning("Macro panel fetch failed (%s); recording missing macro status.", exc)
            macro_panel = {}
            macro_fetch_error = str(exc)[:200]

        macro_eval = evaluate_macro_regime_with_status(macro_panel, as_of_date)
        if macro_eval.status == "MISSING_ALL":
            if self.macro_missing_policy == "skip_rebalance":
                shared_macro_budget: float | None = None
                skip_rebalance_due_to_macro = True
                macro_budget_note = (
                    f"MISSING_ALL -> skip_rebalance (no synthetic budget applied; fetch_err={macro_fetch_error or 'none'})"
                )
            else:
                shared_macro_budget = 1.0
                skip_rebalance_due_to_macro = False
                macro_budget_note = (
                    f"MISSING_ALL -> neutral_fallback (budget=1.0 explicitly flagged; fetch_err={macro_fetch_error or 'none'})"
                )
        else:
            shared_macro_budget = float(macro_eval.snapshot.risk_budget_mult)
            skip_rebalance_due_to_macro = False
            macro_budget_note = macro_eval.note

        intel_candidates = list(dict.fromkeys([*sorted(all_held), *candidate_symbols]))[:18]
        spot_map: dict[str, float] = {}
        for sym in intel_candidates:
            q = quotes.get(sym)
            if q is not None and q.price > 0:
                spot_map[sym] = float(q.price)

        try:
            gamma_profiles = self.gamma_analyzer.fetch_batch_gamma(
                intel_candidates,
                spot_map=spot_map,
            )
            gamma_data_status = "ok" if gamma_profiles else "empty"
        except NonEquityInstrumentError:
            raise
        except Exception as exc:
            self.logger.warning("Gamma batch fetch failed (%s); continuing without live gamma.", exc)
            gamma_profiles = {}
            gamma_data_status = "fetch_error"

        intraday_5m: dict[str, pd.DataFrame] = {}
        for sym in intel_candidates[:12]:
            try:
                df_5m = self.gamma_analyzer.fetch_intraday_5m(sym)
                if df_5m is not None and not df_5m.empty:
                    intraday_5m[sym] = df_5m
            except NonEquityInstrumentError:
                raise
            except Exception:
                continue
        intraday_data_status = "ok" if intraday_5m else "empty"

        per_strategy: dict[str, dict[str, Any]] = {}
        for sid in self.profiles:
            per_strategy[sid] = self._run_strategy_cycle(
                strategy_id=sid,
                panel=panel,
                quotes=quotes,
                news_risks=news_risks,
                as_of_date=as_of_date,
                now_iso=now_iso,
                market_open=market_open,
                force_rebalance=force_rebalance,
                macro_panel=macro_panel,
                gamma_profiles=gamma_profiles,
                intraday_5m=intraday_5m,
                macro_eval=macro_eval,
                shared_macro_budget=shared_macro_budget,
                macro_budget_note=macro_budget_note,
                skip_rebalance_due_to_macro=skip_rebalance_due_to_macro,
                git_commit=git_commit,
                news_data_status=news_data_status,
                gamma_data_status=gamma_data_status,
                intraday_data_status=intraday_data_status,
                persist_snapshot=True,
            )

        held_after: set[str] = set()
        for broker in self.brokers.values():
            held_after.update(broker.get_positions().keys())
        intel_targets = list(
            dict.fromkeys([*sorted(held_after), *intel_candidates, *candidate_symbols])
        )[:20]
        quant_intel = compute_and_save_quant_intel(
            config=self.config,
            panel=panel,
            macro_panel=macro_panel,
            target_symbols=intel_targets,
            gamma_analyzer=self.gamma_analyzer,
            fetch_live_options=True,
            gamma_profiles=gamma_profiles,
            intraday_5m=intraday_5m,
        )

        sorted_entries = sorted(
            per_strategy.values(),
            key=lambda item: (-float(item["return_pct"]), str(item["strategy_id"])),
        )
        leaderboard: list[dict[str, Any]] = []
        for rank_idx, entry in enumerate(sorted_entries, start=1):
            ranked_entry = dict(entry)
            ranked_entry["rank"] = rank_idx
            leaderboard.append(ranked_entry)

        ram_mb = get_process_ram_mb()
        leader_top = leaderboard[0] if leaderboard else None
        if leader_top is not None:
            self.logger.info(
                "Arena cycle done (%s, run_id=%s): #1 %s equity=$%.2f (%+.2f%%) macro=%s/%s ram=%.1fMB",
                as_of_date,
                self.run_id,
                leader_top["short_name"],
                leader_top["equity"],
                leader_top["return_pct"] * 100.0,
                quant_intel["macro"]["regime"],
                macro_eval.status,
                ram_mb,
            )

        return {
            "timestamp": now_iso,
            "as_of_date": as_of_date,
            "run_id": self.run_id,
            "run_mode": self.run_mode,
            "include_controls": self.include_controls,
            "cutoff_policy": DAILY_SNAPSHOT_CUTOFF_POLICY,
            "snapshot_kind": "INTRADAY" if market_open else "EOD_FINAL",
            "macro_missing_policy": self.macro_missing_policy,
            "macro_status": macro_eval.status,
            "macro_fallback_used": bool(macro_eval.fallback_used),
            "shared_macro_budget": shared_macro_budget,
            "market_open": market_open,
            "ram_mb": ram_mb,
            "macro_regime": None if macro_eval.status == "MISSING_ALL" else quant_intel["macro"]["regime"],
            "intel_symbols_count": len(quant_intel["symbols"]),
            "news_red_flags": [sym for sym, nr in news_risks.items() if nr.red_flag],
            "leaderboard": leaderboard,
            "strategies": per_strategy,
        }

    def _sleep_interruptible(self, seconds: int) -> None:
        remaining = max(0, int(seconds))
        while remaining > 0 and not self._stop_requested:
            time.sleep(1)
            remaining -= 1

    def run_forever(self, poll_seconds: int = 300, max_cycles: int | None = None) -> None:
        """Continuously run ArenaDaemon cycles with NYSE calendar awareness."""
        from quantbot.calendar_us import is_market_open, ny_now, seconds_until_next_check

        cycles = 0
        self.logger.info(
            "Starting ArenaDaemon (poll_seconds=%d, max_cycles=%s).",
            poll_seconds,
            max_cycles,
        )
        while not self._stop_requested:
            try:
                self.run_once(force_rebalance=False)
            except Exception as exc:
                self.logger.exception("Unhandled error during ArenaDaemon cycle: %s", exc)
                market_open_now = bool(is_market_open(ny_now()))
                for broker in self.brokers.values():
                    try:
                        broker.record_heartbeat(
                            market_open=market_open_now,
                            status="ERROR",
                            note=str(exc)[:300],
                        )
                    except Exception:
                        pass

            cycles += 1
            if self._stop_requested or (max_cycles is not None and cycles >= max_cycles):
                break

            if max_cycles is not None:
                sleep_secs = max(0, int(poll_seconds))
            else:
                now = ny_now()
                if is_market_open(now):
                    sleep_secs = max(1, int(poll_seconds))
                else:
                    sleep_secs = max(
                        1,
                        int(seconds_until_next_check(now, open_poll_seconds=poll_seconds)),
                    )
            self._sleep_interruptible(sleep_secs)

        self.logger.info("ArenaDaemon stopped cleanly after %d cycle(s).", cycles)


def get_arena_live_status(
    config: StrategyConfig,
    *,
    include_controls: bool = False,
    include_snapshots: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Read live SQLite paper-trading status across arena brokers (and optional EW controls/snapshots)."""
    initial_capital = float(config.initial_capital)
    strategies_status: dict[str, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []
    profiles = get_strategy_profiles(include_controls=include_controls)

    for sid, profile in profiles.items():
        strat_cfg = effective_strategy_config(config, sid)
        broker = LocalPaperBroker(strat_cfg, sector_map=SECTOR_MAP)
        snapshot = broker.get_snapshot()
        positions = broker.get_positions()
        recent_fills = broker.get_recent_fills(limit=25)
        equity_history = broker.get_equity_history(limit=200)
        last_rebal = broker.get_last_rebalance_date()

        return_pct = ((snapshot.equity / initial_capital) - 1.0) if initial_capital > 0.0 else 0.0
        pos_list = [asdict(pos) for pos in positions.values()]
        fills_list = [asdict(fill) for fill in recent_fills]
        history_list = [asdict(pt) for pt in equity_history]

        summary: dict[str, Any] = {
            "strategy_id": sid,
            "name": profile.name,
            "short_name": profile.short_name,
            "badge": profile.badge,
            "color": profile.color,
            "is_control": bool(profile.is_control),
            "db_path": str(broker.db_path),
            "equity": float(snapshot.equity),
            "cash": float(snapshot.cash),
            "return_pct": float(return_pct),
            "drawdown_pct": float(snapshot.drawdown_pct),
            "gross_exposure": float(snapshot.gross_exposure),
            "positions_count": int(snapshot.positions_count),
            "last_rebalance_date": last_rebal,
            "positions": pos_list,
            "recent_fills": fills_list,
            "equity_history": history_list,
            "profile": asdict(profile),
        }
        if include_snapshots:
            summary["daily_audit_snapshots"] = broker.get_daily_audit_snapshots(
                run_id=run_id, limit=100
            )
        if sid in CONTROL_DELIBERATE_DIFFS_VS_ACTIVE:
            summary["deliberate_diffs_vs_active"] = list(
                CONTROL_DELIBERATE_DIFFS_VS_ACTIVE[sid]
            )
        strategies_status[sid] = summary
        entries.append(summary)

    entries.sort(key=lambda item: (-float(item["return_pct"]), str(item["strategy_id"])))
    leaderboard: list[dict[str, Any]] = []
    for rank_idx, entry in enumerate(entries, start=1):
        ranked = dict(entry)
        ranked["rank"] = rank_idx
        leaderboard.append(ranked)

    payload: dict[str, Any] = {
        "generated_at": _utc_now_iso(),
        "initial_capital": initial_capital,
        "include_controls": bool(include_controls),
        "leaderboard": leaderboard,
        "strategies": strategies_status,
    }
    if include_snapshots:
        payload["snapshots_run_id_filter"] = run_id
    return payload
