"""Versioned catalog, canonical worked examples, and HTML renderer for Laboratorio Quant (/learn)."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.backtest import (
    ARTIFACT_SCHEMA_VERSION,
    METRICS_FORMULA_SPEC,
    STOP_EVALUATION_TIMING,
    StopLossPolicy,
    compute_metrics,
    run_portfolio_simulation,
)
from quantbot.config import StrategyConfig, compute_sell_reg_fee
from quantbot.learner import AdaptiveQuantLearner

LEARN_CATALOG_VERSION = "1.0.0"
SUPPORTED_ARTIFACT_SCHEMA_VERSION = ARTIFACT_SCHEMA_VERSION
CATALOG_METRICS_SPEC_DIGEST = "e63b285101783086"

DATA_ORIGIN_TAGS: tuple[str, ...] = ("observado", "estimado", "proxy", "no_disponible")
EXPERIMENT_TAGS: tuple[str, ...] = (
    "sintetico",
    "historico_exploratorio",
    "fuera_de_muestra",
    "paper_forward",
)
FORMULA_STATUS_TAGS: tuple[str, ...] = (
    f"implementada v{SUPPORTED_ARTIFACT_SCHEMA_VERSION}",
    "propuesta",
)

_SAFE_CONFIG_KEYS: tuple[str, ...] = (
    "initial_capital",
    "top_k",
    "keep_rank_buffer",
    "rebalance_every_n_days",
    "rebalance_band_pct",
    "max_single_weight",
    "max_sector_weight",
    "target_annual_vol",
    "min_price",
    "min_dollar_vol_20d",
    "min_history_days",
    "stop_loss_atr_mult",
    "stop_loss_min_pct",
    "cooldown_days",
    "learning_horizon_days",
    "learning_shrinkage_prior",
    "prior_factor_weights",
    "base_slippage_bps",
    "stress_slippage_bps",
    "survivorship_drag_annual",
)

_SERIES_COLORS: tuple[str, ...] = (
    "#38bdf8",
    "#f97316",
    "#22c55e",
    "#a855f7",
    "#eab308",
    "#06b6d4",
    "#ec4899",
    "#94a3b8",
    "#f59e0b",
    "#ef4444",
)

_STATUS_IMPL = f"implementada v{SUPPORTED_ARTIFACT_SCHEMA_VERSION}"


def compute_metrics_spec_digest(spec: dict[str, Any] | None = None) -> str:
    """Compute stable SHA-256 fingerprint for METRICS_FORMULA_SPEC drift detection."""
    target = METRICS_FORMULA_SPEC if spec is None else spec
    encoded = json.dumps(target, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _make_tags(data_origin: str, experiment_context: str, formula_status: str) -> dict[str, str]:
    return {
        "data_origin": data_origin,
        "experiment_context": experiment_context,
        "formula_status": formula_status,
    }


@lru_cache(maxsize=1)
def build_canonical_worked_examples() -> dict[str, dict[str, Any]]:
    """Build deterministic worked examples directly from canonical QuantBot functions."""
    # 1. NAV 100 -> 120 -> 90 via compute_metrics
    nav_dates = pd.bdate_range("2024-01-02", periods=3)
    nav_series = pd.Series([100.0, 120.0, 90.0], index=nav_dates, dtype=float)
    m_nav = compute_metrics("Ejemplo sintético NAV 100→120→90", nav_series, [], 0.0)
    example_nav = {
        "id": "example.nav_drawdown",
        "title": "NAV 100 → 120 → 90: retorno acumulado vs caída desde máximo",
        "code_ref": "src/quantbot/backtest.py :: compute_metrics",
        "inputs": {
            "dates": [d.strftime("%Y-%m-%d") for d in nav_dates],
            "nav": [100.0, 120.0, 90.0],
        },
        "outputs": {
            "total_return": m_nav.total_return,
            "max_drawdown": m_nav.max_drawdown,
            "cagr": m_nav.cagr,
            "ann_vol": m_nav.ann_vol,
            "sharpe": m_nav.sharpe,
            "sortino": m_nav.sortino,
            "calmar": m_nav.calmar,
            "metric_status": m_nav.metric_status,
            "null_reasons": dict(m_nav.null_reasons),
        },
        "explanation_es": (
            "El retorno acumulado compara NAV final con NAV inicial: (90 / 100) − 1 = −10,00 %. "
            "El drawdown máximo mide la caída desde el pico acumulado (120): (90 / 120) − 1 = −25,00 %. "
            "La caída desde máximo siempre supera en magnitud al retorno acumulado si hubo una subida previa."
        ),
        "tags": _make_tags("proxy", "sintetico", _STATUS_IMPL),
    }

    # 2. Constant $1,000 notional at 20 bps per side (slippage isolated from regulatory fees)
    qty = 10.0
    open_px = 100.0
    notional = qty * open_px
    slip_bps = 20.0
    slip = slip_bps / 10_000.0
    buy_fill_px = open_px * (1.0 + slip)
    sell_fill_px = open_px * (1.0 - slip)
    buy_slip_usd = qty * (buy_fill_px - open_px)
    sell_slip_usd = qty * (open_px - sell_fill_px)
    reg_sell_fee_info = compute_sell_reg_fee(qty, sell_fill_px)
    example_friction = {
        "id": "example.friction_20bps",
        "title": "Fricción de 20 bps por lado sobre nominal constante de 1.000 USD",
        "code_ref": "src/quantbot/config.py :: compute_sell_reg_fee",
        "inputs": {
            "quantity": qty,
            "open_price_usd": open_px,
            "notional_usd": notional,
            "slippage_bps_per_side": slip_bps,
        },
        "outputs": {
            "buy_fill_price": round(buy_fill_px, 6),
            "sell_fill_price": round(sell_fill_px, 6),
            "buy_slippage_usd": round(buy_slip_usd, 6),
            "sell_slippage_usd": round(sell_slip_usd, 6),
            "round_trip_slippage_usd": round(buy_slip_usd + sell_slip_usd, 6),
            "buy_cash_paid_usd": round(qty * buy_fill_px, 6),
            "sell_cash_received_before_reg_fee_usd": round(qty * sell_fill_px, 6),
            "other_costs_in_slippage_only_case_usd": 0.0,
            "separate_regulatory_sell_fee_info_usd": round(reg_sell_fee_info, 6),
        },
        "explanation_es": (
            "Con nominal constante de 1.000 USD y 20 bps por lado (0,20 %), la compra se llena en "
            "100,20 USD (+2,00 USD) y la venta en 99,80 USD (−2,00 USD): 4,00 USD ida y vuelta sin otros costes. "
            "En simulación real de QuantBot se añade aparte la tasa regulatoria SEC+TAF únicamente al vender "
            f"(informativo: ${reg_sell_fee_info:.4f} en este nominal)."
        ),
        "tags": _make_tags("proxy", "sintetico", _STATUS_IMPL),
    }

    # 3. Causal timeline: close[t] signal -> open[t+1] fill -> 21-session learner clock starts at exit_date (fill)
    n_days = 28
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    opens = [100.0] * n_days
    closes = [100.0] * n_days
    highs = [101.0] * n_days
    lows = [99.0] * n_days
    # Day 0: buy signal at close=100 -> fill day 1 open=100 (peak=100).
    # Day 2 (signal_date): close drops to 75 (< 80 stop trigger) -> queues STOP_LOSS.
    closes[2] = 75.0
    lows[2] = 74.0
    # Day 3 (execution_date / exit_date): SELL fills at open=78. Rebounds to 100 afterward (> +10% whipsaw).
    opens[3] = 78.0
    closes[3] = 85.0
    df_tl = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "raw_close": closes,
            "volume": [1_000_000.0] * n_days,
        },
        index=dates,
    )
    cfg = StrategyConfig(initial_capital=1_000.0, base_slippage_bps=0.0)
    sim = run_portfolio_simulation(
        panel={"AAPL": df_tl},
        benchmark_df=None,
        sector_map={"AAPL": "Technology"},
        config=cfg,
        target_weights_fn=lambda _dt, day_idx, _p, _h, _l: (({"AAPL": 1.0} if day_idx == 0 else {}), None, None),
        name="Ejemplo causal 21 sesiones",
        rebalance_every_n_days=99,
        use_warmup=False,
        stop_policy=StopLossPolicy(enabled=True, stop_loss_pct=0.20, atr_mult=0.5, cooldown_days=5),
    )
    stop_tr = next(t for t in sim["trades"] if t["reason"] == "STOP_LOSS")
    sig_date = str(stop_tr["signal_date"])
    exec_date = str(stop_tr["exit_date"])
    exit_price = float(stop_tr["exit_price"])
    pending_stop = [
        {
            "trade_id": "EX-STOP-1",
            "symbol": "AAPL",
            "exit_date": exec_date,
            "exit_price": exit_price,
            "pnl": float(stop_tr["pnl"]),
            "return_pct": float(stop_tr["return_pct"]),
        }
    ]
    exit_pos = int(dates.get_loc(pd.Timestamp(exec_date)))
    day_20_str = dates[exit_pos + 20].strftime("%Y-%m-%d")
    day_21_str = dates[exit_pos + 21].strftime("%Y-%m-%d")

    learner = AdaptiveQuantLearner(cfg)
    pms_20, _ = learner.evaluate_matured_stops(day_20_str, pending_stop, {"AAPL": df_tl})
    pms_21, _ = learner.evaluate_matured_stops(day_21_str, pending_stop, {"AAPL": df_tl})
    matured_pm = pms_21[0] if pms_21 else None

    example_timeline = {
        "id": "example.causal_timeline_21d",
        "title": "Señal al cierre → fill en apertura posterior → reloj de 21 sesiones",
        "code_ref": "src/quantbot/learner.py :: AdaptiveQuantLearner",
        "inputs": {
            "stop_evaluation_timing": STOP_EVALUATION_TIMING,
            "entry_signal_date": dates[0].strftime("%Y-%m-%d"),
            "entry_fill_date": dates[1].strftime("%Y-%m-%d"),
            "stop_signal_date": sig_date,
            "stop_execution_exit_date": exec_date,
            "stop_trigger_price": stop_tr["stop_trigger_price"],
            "stop_fill_price": exit_price,
            "clock_start_event": "exit_date (fecha del fill en apertura t+1, NO signal_date t)",
        },
        "outputs": {
            "day_20_check_date": day_20_str,
            "day_20_matured": bool(len(pms_20) > 0),
            "day_21_check_date": day_21_str,
            "day_21_matured": bool(len(pms_21) > 0),
            "category_at_day_21": matured_pm.category if matured_pm is not None else None,
            "post_21d_return": round(float(matured_pm.post_21d_return), 6)
            if (matured_pm is not None and matured_pm.post_21d_return is not None)
            else None,
        },
        "explanation_es": (
            f"El stop se dispara al cierre de {sig_date} (trigger=${stop_tr['stop_trigger_price']:.2f}) y se ejecuta "
            f"en la apertura siguiente {exec_date} (fill=${exit_price:.2f}). El reloj de 21 sesiones hábiles del "
            f"learner arranca estrictamente en exit_date ({exec_date}), usando barras posteriores (index > exit_date). "
            f"En {day_20_str} (20 sesiones) sigue inmadura; recién en {day_21_str} (21 sesiones) madura y se clasifica "
            f"como {matured_pm.category if matured_pm is not None else 'no_disponible'}."
        ),
        "tags": _make_tags("proxy", "sintetico", _STATUS_IMPL),
    }

    return {
        "example.nav_drawdown": example_nav,
        "example.friction_20bps": example_friction,
        "example.causal_timeline_21d": example_timeline,
    }


def _build_catalog_lessons() -> list[dict[str, Any]]:
    return [
        {
            "id": "lesson.returns_nav",
            "title": "Retornos diarios y curva NAV",
            "formula_implemented": METRICS_FORMULA_SPEC["daily_return"] + " | " + METRICS_FORMULA_SPEC["cagr"],
            "code_ref": "src/quantbot/backtest.py :: compute_metrics",
            "units": "Fracción decimal (0.10 = 10 %); NAV en USD",
            "frequency": "Diaria (cierre NYSE, base 252 sesiones/año)",
            "assumptions": "Sin flujos externos de efectivo (depósitos ni retiradas) durante la ventana simulada.",
            "limitations": "El CAGR linealiza el camino y oculta pérdidas intermedias; una caída de −25 % exige +33,3 % para recuperar el pico.",
            "que_mide": "La variación porcentual diaria del patrimonio neto (efectivo + posiciones valoradas al cierre) y su crecimiento anualizado compuesto.",
            "como_lo_calcula_quantbot": "Registra equity_curve al cierre de cada sesión en run_portfolio_simulation y aplica compute_metrics sobre la serie neta de slippage y tasas SEC/TAF.",
            "que_no_permite_concluir": "No demuestra que el crecimiento sea repetible fuera de muestra ni separa suerte de habilidad.",
            "example_id": "example.nav_drawdown",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "lesson.risk_ratios",
            "title": "Sharpe, Sortino y Calmar",
            "formula_implemented": (
                METRICS_FORMULA_SPEC["sharpe"]
                + " | "
                + METRICS_FORMULA_SPEC["sortino"]
                + " | "
                + METRICS_FORMULA_SPEC["calmar"]
            ),
            "code_ref": "src/quantbot/backtest.py :: compute_metrics",
            "units": "Adimensional (ratio anualizado)",
            "frequency": "Diaria anualizada con K = 252 sesiones",
            "assumptions": "rf = 0,0 (sin remuneración de efectivo ni tasa libre de riesgo), ddof = 1 en volatilidad y objetivo 0 con TODAS las observaciones en el denominador de Sortino.",
            "limitations": "Los retornos diarios presentan autocorrelación y colas pesadas; el Sharpe convencional no sirve directamente para inferencia estadística ni corrige selección múltiple.",
            "que_mide": "Retorno medio anualizado por unidad de volatilidad total (Sharpe), volatilidad bajista (Sortino) o peor caída desde pico (Calmar).",
            "como_lo_calcula_quantbot": "Devuelve valores nulos explícitos (null + null_reasons) cuando el denominador es cero (ej. serie constante o sin pérdidas) o faltan sesiones.",
            "que_no_permite_concluir": "Un Sharpe alto en histórico exploratorio no prueba alpha real ni elimina el riesgo de sobreajuste.",
            "example_id": "example.nav_drawdown",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "lesson.benchmark_tr",
            "title": "Benchmark de precio vs Total Return y meta ilustrativa del 10 %",
            "formula_implemented": "equity_t = initial_capital * (close_t / close_0); hurdle_t = initial_capital * (1.10)^(t/252)",
            "code_ref": "src/quantbot/backtest.py :: run_benchmark_series",
            "units": "USD (curva normalizada) y % anual",
            "frequency": "Diaria",
            "assumptions": "run_benchmark_series usa actualmente ^GSPC (solo precio, sin dividendos). La curva de 10 % es una línea determinista con volatilidad cero.",
            "limitations": "Comparar acciones con adjclose (que incorpora dividendos ajustados) frente a ^GSPC sin dividendos sesga la comparación a favor de las estrategias.",
            "que_mide": "La evolución pasiva del índice de referencia y una meta pedagógica fija de crecimiento compuesto.",
            "como_lo_calcula_quantbot": "Alinea ^GSPC por fecha al intervalo base; ^SP500TR (Total Return) queda marcado como propuesta pendiente de integración en Sección C.7.",
            "que_no_permite_concluir": "La línea fija del 10 % NO es un benchmark de mercado invertible ni prueba de rentabilidad esperada.",
            "example_id": None,
            "tags": _make_tags("observado", "historico_exploratorio", "propuesta"),
        },
        {
            "id": "lesson.momentum_ic",
            "title": "Momentum 12–1 / 6–1, calidad de tendencia FIP y Spearman IC",
            "formula_implemented": "mom_raw = 0.55*ret_12_1 + 0.45*ret_6_1; trend_raw = 0.6*(ret_12_1/max(0.12,vol_126)) + 0.4*fip_126",
            "code_ref": "src/quantbot/strategy.py :: compute_hybrid_raw_factors",
            "units": "Ranks transversales centrados en [-1, +1]; IC en [-1, +1]",
            "frequency": "Evaluación por rebalanceo (21d) y actualización IC cada 63 sesiones",
            "assumptions": "Se excluye el último mes (~21 sesiones) en ret_12_1 y ret_6_1 para evitar reversión de muy corto plazo; mínimo 252 sesiones de historia.",
            "limitations": "Sensible a reversiones bruscas tras mercados bajistas y a cambios de régimen; el IC con ventanas solapadas exige cautela al evaluar incertidumbre.",
            "que_mide": "Fuerza relativa pasada, continuidad de la tendencia (proporción de días positivos menos negativos) y correlación ordinal con el retorno futuro de 63 sesiones.",
            "como_lo_calcula_quantbot": "compute_hybrid_raw_factors genera los factores crudos para Hybrid y AdaptiveQuantLearner; las estrategias de Arena no-Hybrid usan _compute_common_metrics (con z_20d distinto).",
            "que_no_permite_concluir": "Un IC positivo pasado no garantiza persistencia futura ni causalidad económica.",
            "example_id": None,
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "lesson.exposure_costs",
            "title": "Exposición objetivo vs realizada, efectivo, slippage y costes",
            "formula_implemented": (
                "buy_fill = open*(1+slip); sell_fill = open*(1-slip) | "
                "fee_sell = qty*0.000166 + qty*fill*0.0000278 | "
                + METRICS_FORMULA_SPEC["annual_turnover"]
            ),
            "code_ref": "src/quantbot/config.py :: compute_sell_reg_fee",
            "units": "USD, bps (1 bp = 0,01 %) y turnover anualizado (one-way)",
            "frequency": "Por ejecución en apertura t+1 y cierre diario para exposición",
            "assumptions": "Slippage plano en backtest (base_slippage_bps o stress_slippage_bps); en paper local es max(base, 0.02*daily_vol_bps). Efectivo sin remuneración (0 %).",
            "limitations": "No modela impacto de mercado no lineal, cola de libro de órdenes ni spreads intradía reales; un fill de paper no demuestra liquidez real.",
            "que_mide": "Cuánta fracción del capital está invertida realmente (exposición realizada), cuánto permanece en efectivo y cuánto erosionan rotación y comisiones.",
            "como_lo_calcula_quantbot": "Registra por separado órdenes (orders), ejecuciones BUY/SELL (fills), realizaciones de venta (trades) y cierres totales (closed_trades), más exposure_curve y realized_costs.",
            "que_no_permite_concluir": "Un presupuesto macro objetivo (p. ej. risk_budget_mult = 0,75) NO equivale a exposición realizada porque aplican bandas, liquidez, topes y efectivo.",
            "example_id": "example.friction_20bps",
            "tags": _make_tags("proxy", "sintetico", _STATUS_IMPL),
        },
        {
            "id": "lesson.macro_of_gex",
            "title": "Macroeconomía, Orderflow (proxy), Pivotes/VPOC y Dealer Gamma (GEX)",
            "formula_implemented": "GEX = gamma_BS * OI * 100 * S^2 * 0.01 (signo dealer supuesto); OFI_w = sum(CLV * vol) / sum(vol)",
            "code_ref": "src/quantbot/microstructure.py :: compute_gamma_profile_from_chain",
            "units": "USD (GEX por movimiento del 1 %), score [-1, +1] y niveles en USD",
            "frequency": "Diaria (macro/OHLCV); snapshots en vivo (opciones y velas 5m)",
            "assumptions": "El OI por sí solo no identifica quién está largo o corto gamma: el signo (+call / −put) es una convención hipotética. OFI y VPIN diarios son proxies de velas OHLCV.",
            "limitations": "Sin cadenas históricas de opciones ni intradía 5m históricos, el backtest de macro_orderflow_gamma NO usa GEX ni VWAP/CVD 5m. El gamma flip es condicional a IV, tasa, vencimientos y supuesto de signo dealer.",
            "que_mide": "Contexto macro (VIX/VIX3M, 10Y-3M, DXY, Cobre/Oro, WTI), presión compradora/vendedora aproximada en barras, niveles numéricos y exposición gamma estimada bajo Black-Scholes.",
            "como_lo_calcula_quantbot": "evaluate_macro_regime aplica reglas de régimen y sesgos sectoriales; compute_orderflow_metrics calcula proxies CLV; compute_gamma_profile_from_chain busca el cruce cero en malla 0.80S–1.20S.",
            "que_no_permite_concluir": "No demuestra flujos institucionales de libro de órdenes ni que el gamma flip sea un soporte/resistencia exacto observado. El P&L histórico no puede atribuirse a GEX no usado.",
            "example_id": None,
            "tags": _make_tags("proxy", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "lesson.learner",
            "title": "AdaptiveQuantLearner: post-mortem a 21 sesiones e IC a 63 sesiones",
            "formula_implemented": "stop_dyn = clip(0.22 + 0.10*whip_ratio, 0.22, 0.30); w_new = shrink*prior + (1-shrink)*tilted",
            "code_ref": "src/quantbot/learner.py :: AdaptiveQuantLearner",
            "units": "Fracción decimal (pesos y stop) y correlación Spearman",
            "frequency": "Evaluación de stops tras >= 21 sesiones; IC cada 63 sesiones",
            "assumptions": "Las etiquetas solo pueden entrar cuando el resultado está disponible (index <= as_of_date). La cadencia de 63 sesiones NO garantiza causalidad por sí sola.",
            "limitations": "Con pocos stops madurados (<4) el stop permanece en el valor inicial; en backtest la cadencia usa índice del bucle (i % 63 == 0) mientras en paper usa días desde last_learn_date.",
            "que_mide": "Si un stop fue barrido prematuro (>+10 % en 21 sesiones) o caída evitada (<−5 %), rachas de pérdidas por ticker y estabilidad trimestral de factores.",
            "como_lo_calcula_quantbot": "El reloj de 21 sesiones arranca estrictamente en exit_date (fecha del fill en apertura t+1, NO signal_date t). STOP_EXIT_REASONS unifica STOP_LOSS y trailing_stop.",
            "que_no_permite_concluir": "Una adaptación en muestra o en pocos eventos no prueba que el aprendizaje mejore sistemáticamente fuera de muestra.",
            "example_id": "example.causal_timeline_21d",
            "tags": _make_tags("estimado", "sintetico", _STATUS_IMPL),
        },
        {
            "id": "lesson.validation",
            "title": "Subperiodos históricos, walk-forward validado y paper forward",
            "formula_implemented": "split actual: [inicio..2021-12-31] y [2022-01-01..fin] (subperiodos exploratorios)",
            "code_ref": "src/quantbot/arena.py :: run_arena_backtest",
            "units": "Ventanas temporales y métricas alineadas",
            "frequency": "Evaluación por ventana no solapada (propuesta)",
            "assumptions": "El universo actual de 55 compañías sobrevivientes hasta 2026 contiene sesgo de supervivencia; los subperiodos actuales son cortes fijos exploratorios.",
            "limitations": "Si el histórico 2022–2026 ya influyó en decisiones de diseño, no es un holdout intacto. El walk-forward purgado con selección interna sigue pendiente (Sección C.9).",
            "que_mide": "Diferencia entre rendimiento dentro de muestra, cortes por época, evaluación fuera de muestra real y ejecución prospectiva sin mirar el futuro.",
            "como_lo_calcula_quantbot": "Exporta bloques separados en arena_metrics.json (clave legacy walk_forward) y muestra paper forward aparte desde SQLite ?mode=ro.",
            "que_no_permite_concluir": "Paper forward reduce sesgo hacia adelante, pero no elimina por sí solo sesgo de universo fijo ni asegura fills realizables con dinero real.",
            "example_id": None,
            "tags": _make_tags("estimado", "paper_forward", "propuesta"),
        },
    ]


def _build_catalog_metrics() -> list[dict[str, Any]]:
    code_ref = "src/quantbot/backtest.py :: compute_metrics"
    tags = _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL)
    return [
        {
            "id": "metric.cagr",
            "name": "CAGR",
            "formula_implemented": METRICS_FORMULA_SPEC["cagr"],
            "code_ref": code_ref,
            "units": "% anual",
            "frequency": "Diaria (base 252 sesiones)",
            "assumptions": "NAV inicial y final estrictamente positivos, sin flujos externos.",
            "limitations": "No captura volatilidad ni secuencia de pérdidas.",
            "null_behavior": "null si n_sessions < 2 o NAV <= 0",
            "tags": tags,
        },
        {
            "id": "metric.total_return",
            "name": "Retorno Total",
            "formula_implemented": "NAV_end / NAV_start - 1",
            "code_ref": code_ref,
            "units": "% acumulado",
            "frequency": "Ventana completa",
            "assumptions": "NAV inicial > 0.",
            "limitations": "No comparable entre ventanas de distinta duración.",
            "null_behavior": "null si serie vacía o NAV_start <= 0",
            "tags": tags,
        },
        {
            "id": "metric.ann_vol",
            "name": "Volatilidad Anualizada",
            "formula_implemented": METRICS_FORMULA_SPEC["ann_vol"],
            "code_ref": code_ref,
            "units": "% anual",
            "frequency": "Diaria (ddof=1, K=252)",
            "assumptions": "Mínimo 2 retornos diarios finitos.",
            "limitations": "Trata igual subidas y bajadas.",
            "null_behavior": "null si menos de 2 retornos diarios",
            "tags": tags,
        },
        {
            "id": "metric.sharpe",
            "name": "Sharpe Convencional Diario",
            "formula_implemented": METRICS_FORMULA_SPEC["sharpe"],
            "code_ref": code_ref,
            "units": "Ratio anualizado",
            "frequency": "Diaria (rf=0, ddof=1, K=252)",
            "assumptions": "Convencional; no presupone independencia para inferencia.",
            "limitations": "Sensible a asimetría, colas y ensayos múltiples.",
            "null_behavior": "null si volatilidad == 0 o retornos < 2",
            "tags": tags,
        },
        {
            "id": "metric.sortino",
            "name": "Sortino",
            "formula_implemented": METRICS_FORMULA_SPEC["sortino"],
            "code_ref": code_ref,
            "units": "Ratio anualizado",
            "frequency": "Diaria (objetivo=0, todas las sesiones en denominador)",
            "assumptions": "Usa RMS de min(0, r_t) sobre todas las observaciones.",
            "limitations": "Se vuelve nulo si no hay retornos negativos.",
            "null_behavior": "null si desviación bajista == 0 o retornos < 1",
            "tags": tags,
        },
        {
            "id": "metric.max_drawdown",
            "name": "Max Drawdown",
            "formula_implemented": METRICS_FORMULA_SPEC["max_drawdown"],
            "code_ref": code_ref,
            "units": "% (negativo o 0)",
            "frequency": "Diaria al cierre",
            "assumptions": "Solo observa NAV al cierre; omite caídas intradía.",
            "limitations": "Una sola crisis domina el valor en muestras cortas.",
            "null_behavior": "null si serie vacía o pico <= 0",
            "tags": tags,
        },
        {
            "id": "metric.calmar",
            "name": "Calmar",
            "formula_implemented": METRICS_FORMULA_SPEC["calmar"],
            "code_ref": code_ref,
            "units": "Ratio",
            "frequency": "Ventana completa (base 252)",
            "assumptions": "max_drawdown distinto de 0 y CAGR definido.",
            "limitations": "Muy inestable cuando el drawdown es pequeño.",
            "null_behavior": "null si max_drawdown == 0 o CAGR es null",
            "tags": tags,
        },
        {
            "id": "metric.annual_turnover",
            "name": "Turnover Anualizado (one-way)",
            "formula_implemented": METRICS_FORMULA_SPEC["annual_turnover"],
            "code_ref": code_ref,
            "units": "Múltiplo anual (1.0 = 100 %)",
            "frequency": "Ventana completa (base 252)",
            "assumptions": "turnover_dollars = suma de nominales BUY + SELL.",
            "limitations": "No distingue rotación por rebalanceo vs stops.",
            "null_behavior": "null si sesiones < 2 o NAV medio <= 0",
            "tags": tags,
        },
        {
            "id": "metric.win_rate",
            "name": "Win Rate (ventas/cierres)",
            "formula_implemented": "count(pnl > 0 en trades) / len(trades)",
            "code_ref": code_ref,
            "units": "Fracción [0, 1]",
            "frequency": "Por registro de realización de venta",
            "assumptions": "len(trades) incluye trims y cierres totales; closed_trades se reporta aparte.",
            "limitations": "No refleja magnitud media de ganancia vs pérdida.",
            "null_behavior": "null si no hay operaciones de venta",
            "tags": tags,
        },
        {
            "id": "metric.profit_factor",
            "name": "Profit Factor",
            "formula_implemented": "sum(pnl > 0) / abs(sum(pnl < 0))",
            "code_ref": code_ref,
            "units": "Ratio (>= 0)",
            "frequency": "Por registro de realización de venta",
            "assumptions": "Requiere al menos una pérdida (gross_loss > 0).",
            "limitations": "Sustituye el antiguo centinela 99.99 por null explícito.",
            "null_behavior": "null si gross_loss == 0 o sin operaciones",
            "tags": tags,
        },
    ]


def _build_catalog_signals() -> list[dict[str, Any]]:
    return [
        {
            "id": "signal.mom_12_1_6_1",
            "name": "Momentum 12–1 / 6–1",
            "formula_implemented": "0.55*(close[-22]/close[-252]-1) + 0.45*(close[-22]/close[-126]-1)",
            "code_ref": "src/quantbot/strategy.py :: compute_hybrid_raw_factors",
            "units": "Retorno decimal (rank centrado [-1, 1])",
            "frequency": "Diaria al cierre",
            "assumptions": "Precios adjclose de Yahoo cacheados; >= 252 barras.",
            "limitations": "Universo fijo con sesgo de supervivencia.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.fip_trend",
            "name": "Calidad de tendencia (FIP + Sharpe-trend)",
            "formula_implemented": "0.6*(ret_12_1/max(0.12,vol_126)) + 0.4*sign(ret_126)*(pct_pos-pct_neg)",
            "code_ref": "src/quantbot/strategy.py :: compute_hybrid_raw_factors",
            "units": "Score adimensional",
            "frequency": "Diaria al cierre (ventana 126 sesiones)",
            "assumptions": "Continuidad diaria como proxy de información gradual.",
            "limitations": "Ignora gaps nocturnos y eventos corporativos puntuales.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.downside_stability",
            "name": "Estabilidad bajista",
            "formula_implemented": "-(0.6*sqrt(mean(min(0,r_126)^2)*252) + 0.4*abs(max_dd_126))",
            "code_ref": "src/quantbot/strategy.py :: compute_hybrid_raw_factors",
            "units": "Negativo anualizado",
            "frequency": "Diaria al cierre (126 sesiones)",
            "assumptions": "Penaliza semivolatilidad y drawdown reciente.",
            "limitations": "No garantiza baja caída ante shocks macro nuevos.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.pullback_timing_10d",
            "name": "Timing de retroceso 10d (Hybrid)",
            "formula_implemented": "-clip(ret_10d / (std_63*sqrt(10)), -2.5, 2.5) si close > SMA100 else -3.0",
            "code_ref": "src/quantbot/strategy.py :: compute_hybrid_raw_factors",
            "units": "Z-score invertido",
            "frequency": "Diaria al cierre",
            "assumptions": "Favorece retrocesos dentro de tendencia alcista.",
            "limitations": "Puede entrar antes de que termine una caída.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.reversion_20d",
            "name": "Reversión 20d (Quality Dip / Arena)",
            "formula_implemented": "-clip(ret_20d / (std_63*sqrt(20)), -3.0, 3.0) si close > SMA200 else -3.5",
            "code_ref": "src/quantbot/strategies.py :: _compute_common_metrics",
            "units": "Z-score invertido",
            "frequency": "Diaria al cierre",
            "assumptions": "Conservado separado de z_10d de Hybrid por diseño.",
            "limitations": "No comparte definición con timing_raw de Hybrid.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.macro_regime",
            "name": "Régimen macro y risk_budget_mult",
            "formula_implemented": "Reglas sobre ^VIX, ^VIX3M, ^TNX, ^IRX, DX-Y.NYB, GC=F, HG=F, CL=F",
            "code_ref": "src/quantbot/macro.py :: evaluate_macro_regime",
            "units": "Multiplicador [0.45, 1.00], score [-1, 1] y sesgos sectoriales",
            "frequency": "Diaria",
            "assumptions": "Usa valores por defecto silenciosos si falta una serie macro.",
            "limitations": "Futuros 24h pueden tener alineación de cierre ambigua con NYSE; el presupuesto objetivo no es la exposición realizada.",
            "backtest_parity": "proxy",
            "tags": _make_tags("proxy", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.orderflow_ohlcv",
            "name": "Orderflow OHLCV (OFI/VPIN/Amihud proxy)",
            "formula_implemented": "CLV = ((C-L)-(H-C))/max(1e-6,H-L); OFI_w = sum(CLV*V)/sum(V)",
            "code_ref": "src/quantbot/microstructure.py :: compute_orderflow_metrics",
            "units": "OFI [-1, 1], VPIN [0, 1], Amihud escalado 1e9",
            "frequency": "Diaria (velas OHLCV)",
            "assumptions": "Bulk Volume Classification lineal sobre rango diario.",
            "limitations": "NO es flujo de libro de órdenes (L2) ni trades clasificados reales.",
            "backtest_parity": "proxy",
            "tags": _make_tags("proxy", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.orderflow_intraday_5m",
            "name": "VWAP 5d y CVD intradía (velas 5m)",
            "formula_implemented": "VWAP = sum(TP*V)/sum(V); CVD_ratio = sum(CLV_5m*V)/sum(V)",
            "code_ref": "src/quantbot/microstructure.py :: compute_orderflow_metrics",
            "units": "USD (VWAP) y ratio [-1, 1]",
            "frequency": "Intradía 5 minutos (solo en vivo)",
            "assumptions": "Solo disponible cuando hay snapshot intradía reciente.",
            "limitations": "Ausente en backtest histórico; no etiquetar como CVD de cinta tick-a-tick.",
            "backtest_parity": "no_disponible",
            "tags": _make_tags("proxy", "paper_forward", _STATUS_IMPL),
        },
        {
            "id": "signal.structural_pivots_vpoc",
            "name": "Pivotes Floor/Camarilla, VPOC/VAH/VAL y swings",
            "formula_implemented": "PP=(H+L+C)/3; Camarilla H3/H4/L3/L4; histograma 28 bins volumen en dólar",
            "code_ref": "src/quantbot/microstructure.py :: compute_structural_levels",
            "units": "USD, distancia % / ATR y ratio R:R",
            "frequency": "Diaria al cierre (126d perfil, 21d pivotes)",
            "assumptions": "Asigna todo el volumen del día al precio de cierre.",
            "limitations": "No equivale a volumen real ejecutado por nivel de precio.",
            "backtest_parity": "proxy",
            "tags": _make_tags("proxy", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.options_gex",
            "name": "Dealer Gamma Exposure (Black-Scholes GEX)",
            "formula_implemented": "gamma_BS * OI * 100 * S^2 * 0.01; flip = cruce cero en malla 0.80S..1.20S",
            "code_ref": "src/quantbot/microstructure.py :: compute_gamma_profile_from_chain",
            "units": "USD por movimiento del 1 % y nivel de strike (USD)",
            "frequency": "Snapshot en vivo (<= 3 vencimientos, <= 60 DTE)",
            "assumptions": "Signo dealer hipotético (+Call / −Put), tasa fija 4,5 %, dividendo 0 %.",
            "limitations": "NO disponible en backtest histórico; el gamma flip es condicional a supuestos y el OI no identifica posiciones reales.",
            "backtest_parity": "no_disponible",
            "tags": _make_tags("estimado", "paper_forward", _STATUS_IMPL),
        },
        {
            "id": "signal.rss_news_sentiment",
            "name": "Sentimiento y banderas rojas RSS",
            "formula_implemented": "Coincidencia determinista de términos positivos/negativos/red-flag en titulares",
            "code_ref": "src/quantbot/news_sentiment.py :: score_headlines",
            "units": "Score [-1, 1] y booleano red_flag",
            "frequency": "Snapshot en vivo (últimas 72h)",
            "assumptions": "Titulares RSS disponibles en el momento de consulta.",
            "limitations": "NO disponible históricamente; no aporta al P&L del backtest.",
            "backtest_parity": "no_disponible",
            "tags": _make_tags("no_disponible", "paper_forward", _STATUS_IMPL),
        },
        {
            "id": "signal.learner_stop_21d",
            "name": "Post-mortem de stop (21 sesiones)",
            "formula_implemented": "post_ret = close[t+21+] / exit_price - 1 (desde exit_date = fill t+1)",
            "code_ref": "src/quantbot/learner.py :: AdaptiveQuantLearner",
            "units": "Retorno decimal y categoría discretizada",
            "frequency": "Evaluado tras >= 21 sesiones posteriores al fill",
            "assumptions": "Requiere exit_date (apertura t+1), NO fecha de señal.",
            "limitations": "Umbrales +10 % / −5 % son heurísticos fijos.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        {
            "id": "signal.learner_ic_63d",
            "name": "IC trimestral Bayesiano (63 sesiones)",
            "formula_implemented": "Spearman(rank_factor(t-63), retorno_63d) con contracción 0.65 al prior",
            "code_ref": "src/quantbot/learner.py :: AdaptiveQuantLearner",
            "units": "Correlación [-1, 1] y pesos acotados",
            "frequency": "Cada 63 sesiones (mín. 20 acciones válidas)",
            "assumptions": "Ambas fechas <= as_of_date; memoria de 8 trimestres.",
            "limitations": "Ventanas solapadas y contracción fija no calibrada externamente.",
            "backtest_parity": "exacto",
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
    ]


def get_learn_catalog() -> dict[str, Any]:
    """Return the versioned Laboratorio Quant catalog with canonical worked examples."""
    current_digest = compute_metrics_spec_digest(METRICS_FORMULA_SPEC)
    examples = build_canonical_worked_examples()
    return {
        "catalog_version": LEARN_CATALOG_VERSION,
        "supported_artifact_schema_version": SUPPORTED_ARTIFACT_SCHEMA_VERSION,
        "metrics_spec_digest": current_digest,
        "expected_metrics_spec_digest": CATALOG_METRICS_SPEC_DIGEST,
        "formula_spec_in_sync": bool(current_digest == CATALOG_METRICS_SPEC_DIGEST),
        "tag_taxonomy": {
            "data_origin": {
                "label": "Origen del dato",
                "values": list(DATA_ORIGIN_TAGS),
                "description": "Indica si el dato se observa directamente, se estima con un modelo, es un proxy o no está disponible.",
            },
            "experiment_context": {
                "label": "Experimento",
                "values": list(EXPERIMENT_TAGS),
                "description": "Distingue ejercicios sintéticos, histórico exploratorio, fuera de muestra validado y paper forward.",
            },
            "formula_status": {
                "label": "Estado de la fórmula",
                "values": list(FORMULA_STATUS_TAGS),
                "description": "Separa reglas realmente ejecutadas en la versión actual de mejoras aún propuestas.",
            },
            "contrast_note": (
                "Ejemplo: 'proxy · histórico exploratorio' (OFI calculado con velas OHLCV pasadas) "
                "no significa lo mismo que 'estimado · paper forward' (GEX Black-Scholes en vivo con supuestos de signo dealer)."
            ),
        },
        "lessons": _build_catalog_lessons(),
        "metrics": _build_catalog_metrics(),
        "signals": _build_catalog_signals(),
        "worked_examples": examples,
    }


def _sanitize_effective_config(raw_cfg: Any) -> dict[str, Any]:
    if not isinstance(raw_cfg, dict):
        return {}
    return {k: raw_cfg[k] for k in _SAFE_CONFIG_KEYS if k in raw_cfg}


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _downsample_indices(n: int, max_points: int = 180) -> list[int]:
    if n <= max_points or n <= 0:
        return list(range(n))
    step = (n - 1) / float(max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)})
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    return idxs


def _build_aligned_curves_no_backfill(
    series_sources: list[tuple[str, str, dict[str, Any]]],
    max_points: int = 180,
) -> dict[str, Any]:
    """Align published curves across the union of observed dates without backfilling or ffilling gaps."""
    all_dates_set: set[str] = set()
    parsed_maps: list[tuple[str, str, dict[str, float | None], str | None]] = []

    for key, label, curve_obj in series_sources:
        raw_dates = curve_obj.get("dates")
        raw_eq = curve_obj.get("equity")
        if not isinstance(raw_dates, list) or not isinstance(raw_eq, list) or not raw_dates:
            continue
        date_val_map: dict[str, float | None] = {}
        first_obs: str | None = None
        for d_raw, v_raw in zip(raw_dates, raw_eq):
            d_str = str(d_raw)[:10]
            val = _finite_float_or_none(v_raw)
            date_val_map[d_str] = val
            all_dates_set.add(d_str)
            if val is not None and (first_obs is None or d_str < first_obs):
                first_obs = d_str
        parsed_maps.append((key, label, date_val_map, first_obs))

    sorted_dates = sorted(all_dates_set)
    idxs = _downsample_indices(len(sorted_dates), max_points=max_points)
    aligned_dates = [sorted_dates[i] for i in idxs]

    series_out: list[dict[str, Any]] = []
    for idx, (key, label, date_val_map, first_obs) in enumerate(parsed_maps):
        # Strictly preserve None for missing dates and dates before first_obs (NO backfill, NO ffill)
        values = [date_val_map.get(d, None) for d in aligned_dates]
        null_count = sum(1 for v in values if v is None)
        series_out.append(
            {
                "key": key,
                "label": label,
                "color": _SERIES_COLORS[idx % len(_SERIES_COLORS)],
                "first_observed_date": first_obs,
                "null_count": null_count,
                "values": values,
            }
        )

    return {"dates": aligned_dates, "series": series_out}


def _row_tags_for_key(key: str, source_artifact: str) -> dict[str, str]:
    if key == "hurdle_10pct":
        return _make_tags("estimado", "sintetico", _STATUS_IMPL)
    if key == "benchmark_sp500":
        return _make_tags("observado", "historico_exploratorio", _STATUS_IMPL)
    if key in ("macro_orderflow_gamma",):
        return _make_tags("proxy", "historico_exploratorio", _STATUS_IMPL)
    if source_artifact == "paper_forward":
        return _make_tags("estimado", "paper_forward", _STATUS_IMPL)
    return _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL)


def _metric_row(
    key: str,
    raw_m: dict[str, Any],
    source_artifact: str,
    run_id: str | None,
) -> dict[str, Any]:
    return {
        "key": key,
        "name": str(raw_m.get("name") or key),
        "source_artifact": source_artifact,
        "run_id": run_id,
        "start_date": str(raw_m.get("start_date") or ""),
        "end_date": str(raw_m.get("end_date") or ""),
        "cagr": _finite_float_or_none(raw_m.get("cagr")),
        "total_return": _finite_float_or_none(raw_m.get("total_return")),
        "ann_vol": _finite_float_or_none(raw_m.get("ann_vol")),
        "sharpe": _finite_float_or_none(raw_m.get("sharpe")),
        "sortino": _finite_float_or_none(raw_m.get("sortino")),
        "max_drawdown": _finite_float_or_none(raw_m.get("max_drawdown")),
        "calmar": _finite_float_or_none(raw_m.get("calmar")),
        "annual_turnover": _finite_float_or_none(raw_m.get("annual_turnover")),
        "total_trades": raw_m.get("total_trades"),
        "total_orders": raw_m.get("total_orders"),
        "total_fills": raw_m.get("total_fills"),
        "closed_trades": raw_m.get("closed_trades"),
        "metric_status": raw_m.get("metric_status"),
        "null_reasons": raw_m.get("null_reasons") if isinstance(raw_m.get("null_reasons"), dict) else {},
        "tags": _row_tags_for_key(key, source_artifact),
    }


def _build_compare_section(
    backtest_data: dict[str, Any],
    arena_data: dict[str, Any],
) -> dict[str, Any]:
    warnings: list[dict[str, str]] = []

    bt_exists = bool(backtest_data.get("exists"))
    arena_metrics = arena_data.get("metrics") if isinstance(arena_data.get("metrics"), dict) else {}
    bt_metrics = backtest_data.get("metrics") if isinstance(backtest_data.get("metrics"), dict) else {}
    arena_has_metrics = bool(arena_metrics)

    arena_schema = arena_data.get("schema_version")
    bt_schema = backtest_data.get("schema_version")

    if not arena_has_metrics:
        warnings.append(
            {
                "code": "missing_arena_metrics",
                "severity": "warn",
                "message": "No existe arena_metrics.json (o está vacío): la comparativa multi-estrategia está incompleta.",
            }
        )
    if not bt_exists:
        warnings.append(
            {
                "code": "missing_backtest_metrics",
                "severity": "warn",
                "message": "No existe backtest_metrics.json: faltan el control EW del universo y escenarios base.",
            }
        )

    for artifact_label, schema_ver, present in (
        ("arena_metrics.json", arena_schema, arena_has_metrics),
        ("backtest_metrics.json", bt_schema, bt_exists),
    ):
        if present and schema_ver != SUPPORTED_ARTIFACT_SCHEMA_VERSION:
            warnings.append(
                {
                    "code": "schema_incompatible",
                    "severity": "error",
                    "message": (
                        f"{artifact_label} usa schema_version='{schema_ver}' "
                        f"(se esperaba '{SUPPORTED_ARTIFACT_SCHEMA_VERSION}'). Regenera el artefacto para paridad completa."
                    ),
                }
            )

    arena_cfg = _sanitize_effective_config(arena_data.get("effective_config"))
    bt_cfg = _sanitize_effective_config(backtest_data.get("effective_config"))
    arena_range = arena_data.get("date_range") if isinstance(arena_data.get("date_range"), dict) else {}
    bt_range = backtest_data.get("date_range") if isinstance(backtest_data.get("date_range"), dict) else {}

    if arena_has_metrics and bt_exists:
        a_start, a_end = arena_range.get("start_date"), arena_range.get("end_date")
        b_start, b_end = bt_range.get("start_date"), bt_range.get("end_date")
        if (a_start and b_start and a_start != b_start) or (a_end and b_end and a_end != b_end):
            warnings.append(
                {
                    "code": "calendar_mismatch",
                    "severity": "warn",
                    "message": f"Calendarios distintos: arena ({a_start}..{a_end}) vs backtest ({b_start}..{b_end}).",
                }
            )
        if (
            arena_cfg.get("base_slippage_bps") is not None
            and bt_cfg.get("base_slippage_bps") is not None
            and arena_cfg.get("base_slippage_bps") != bt_cfg.get("base_slippage_bps")
        ):
            warnings.append(
                {
                    "code": "cost_mismatch",
                    "severity": "warn",
                    "message": (
                        f"Costes distintos: arena={arena_cfg.get('base_slippage_bps')} bps vs "
                        f"backtest={bt_cfg.get('base_slippage_bps')} bps."
                    ),
                }
            )
        if (
            arena_cfg.get("initial_capital") is not None
            and bt_cfg.get("initial_capital") is not None
            and arena_cfg.get("initial_capital") != bt_cfg.get("initial_capital")
        ):
            warnings.append(
                {
                    "code": "capital_mismatch",
                    "severity": "warn",
                    "message": (
                        f"Capital inicial distinto: arena={arena_cfg.get('initial_capital')} vs "
                        f"backtest={bt_cfg.get('initial_capital')}."
                    ),
                }
            )

    if "benchmark_sp500" in arena_metrics or "benchmark_sp500" in bt_metrics:
        warnings.append(
            {
                "code": "benchmark_price_only",
                "severity": "info",
                "message": (
                    "El benchmark ^GSPC es solo precio (sin dividendos) mientras las acciones usan adjclose; "
                    "el control S&P 500 Total Return (^SP500TR) queda propuesto para Sección C.7."
                ),
            }
        )

    warnings.append(
        {
            "code": "survivorship_fixed_universe",
            "severity": "info",
            "message": "Universo fijo de 55 acciones sobrevivientes: los resultados históricos tienen sesgo de supervivencia.",
        }
    )

    if "equal_weight_stocks" not in bt_metrics and "equal_weight_stocks" not in arena_metrics:
        warnings.append(
            {
                "code": "missing_ew_universe_control",
                "severity": "info",
                "message": "No consta equal_weight_stocks (EW del universo) en los artefactos actuales.",
            }
        )
    if "equal_weight_macro_scaled" not in arena_metrics and "equal_weight_macro_scaled" not in bt_metrics:
        warnings.append(
            {
                "code": "missing_ew_macro_control",
                "severity": "info",
                "message": "No consta un control EW escalado por presupuesto macro (propuesta de Sección C.6).",
            }
        )

    rows: list[dict[str, Any]] = []
    arena_run_id = arena_data.get("run_id")
    bt_run_id = backtest_data.get("run_id")
    for key, raw_m in arena_metrics.items():
        if isinstance(raw_m, dict):
            rows.append(_metric_row(str(key), raw_m, "arena_metrics.json", arena_run_id))

    for key in ("equal_weight_stocks", "equal_weight_macro_scaled"):
        if key not in arena_metrics and isinstance(bt_metrics.get(key), dict):
            rows.append(_metric_row(key, bt_metrics[key], "backtest_metrics.json", bt_run_id))
    if not arena_has_metrics:
        for key, raw_m in bt_metrics.items():
            if key not in ("equal_weight_stocks", "equal_weight_macro_scaled") and isinstance(raw_m, dict):
                rows.append(_metric_row(str(key), raw_m, "backtest_metrics.json", bt_run_id))

    # Build null-preserving aligned curves (no backfill / no ffill)
    curve_sources: list[tuple[str, str, dict[str, Any]]] = []
    arena_curves = arena_data.get("curves") if isinstance(arena_data.get("curves"), dict) else {}
    bt_curves = backtest_data.get("curves") if isinstance(backtest_data.get("curves"), dict) else {}
    for key, curve_obj in arena_curves.items():
        if isinstance(curve_obj, dict):
            lbl = str((arena_metrics.get(key) or {}).get("name") or key)
            curve_sources.append((str(key), lbl, curve_obj))
    if isinstance(bt_curves.get("equal_weight_stocks"), dict) and "equal_weight_stocks" not in arena_curves:
        lbl = str((bt_metrics.get("equal_weight_stocks") or {}).get("name") or "EW Universo")
        curve_sources.append(("equal_weight_stocks", lbl, bt_curves["equal_weight_stocks"]))
    if not arena_curves:
        for key, curve_obj in bt_curves.items():
            if key != "equal_weight_stocks" and isinstance(curve_obj, dict):
                lbl = str((bt_metrics.get(key) or {}).get("name") or key)
                curve_sources.append((str(key), lbl, curve_obj))

    aligned_curves = _build_aligned_curves_no_backfill(curve_sources)

    # Explicit separation: subperiods vs validated walk-forward vs paper forward
    subperiods_raw = arena_data.get("walk_forward") if isinstance(arena_data.get("walk_forward"), dict) else {}
    paper_forward_rows: list[dict[str, Any]] = []
    for entry in (arena_data.get("leaderboard") or []):
        if not isinstance(entry, dict):
            continue
        paper_forward_rows.append(
            {
                "strategy_id": str(entry.get("strategy_id") or ""),
                "short_name": str(entry.get("short_name") or entry.get("name") or ""),
                "paper_db_exists": bool(entry.get("paper_db_exists")),
                "equity": _finite_float_or_none(entry.get("equity")),
                "cash": _finite_float_or_none(entry.get("cash")),
                "paper_return_pct": _finite_float_or_none(entry.get("paper_return_pct")),
                "gross_exposure": _finite_float_or_none(entry.get("gross_exposure")),
                "drawdown_pct": _finite_float_or_none(entry.get("drawdown_pct")),
                "positions_count": entry.get("positions_count"),
                "last_rebalance_date": entry.get("last_rebalance_date"),
                "tags": _make_tags("estimado", "paper_forward", _STATUS_IMPL),
            }
        )

    return {
        "provenance": {
            "arena": {
                "exists": arena_has_metrics,
                "schema_version": arena_schema,
                "run_id": arena_run_id,
                "git_commit": arena_data.get("git_commit"),
                "generated_at": arena_data.get("generated_at"),
                "date_range": arena_range,
                "effective_config": arena_cfg,
            },
            "backtest": {
                "exists": bt_exists,
                "schema_version": bt_schema,
                "run_id": bt_run_id,
                "git_commit": backtest_data.get("git_commit"),
                "generated_at": backtest_data.get("generated_at"),
                "date_range": bt_range,
                "effective_config": bt_cfg,
            },
        },
        "warnings": warnings,
        "rows": rows,
        "aligned_curves": aligned_curves,
        "subperiods_exploratory": {
            "label": "Subperiodos históricos exploratorios (NO walk-forward validado)",
            "available": bool(subperiods_raw),
            "windows": subperiods_raw,
            "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
        },
        "walk_forward_validated": {
            "label": "Walk-forward purgado y validado fuera de muestra",
            "available": False,
            "status": "no_disponible",
            "note": "Propuesta pendiente (Sección C.9): requiere selección interna train/validación, purga de etiquetas solapadas y ventanas test no solapadas.",
            "tags": _make_tags("no_disponible", "fuera_de_muestra", "propuesta"),
        },
        "paper_forward": {
            "label": "Paper forward en vivo (sin dinero real)",
            "available": any(r["paper_db_exists"] for r in paper_forward_rows),
            "rows": paper_forward_rows,
            "tags": _make_tags("estimado", "paper_forward", _STATUS_IMPL),
        },
    }


def _extract_raw_traces(reports_dir: Path) -> tuple[str | None, list[dict[str, Any]]]:
    """Read captured decision traces strictly from whitelisted local JSON artifacts."""
    for fname in ("decision_traces.json", "arena_metrics.json", "backtest_metrics.json"):
        fpath = reports_dir / fname
        if not fpath.is_file():
            continue
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(raw, list):
            items = [item for item in raw if isinstance(item, dict)]
            if items:
                return fname, items
        elif isinstance(raw, dict):
            traces = raw.get("decision_traces")
            if isinstance(traces, list):
                items = [item for item in traces if isinstance(item, dict)]
                if items:
                    return fname, items
    return None, []


def _normalize_stage(value: Any) -> Any:
    if value is None or value == "" or value == {}:
        return "no consta"
    return value


def _build_decision_trace_section(
    config: StrategyConfig,
    intel_data: dict[str, Any],
) -> dict[str, Any]:
    source_file, raw_traces = _extract_raw_traces(config.reports_dir)
    intel_present = bool(intel_data.get("exists"))

    if not raw_traces:
        return {
            "available": False,
            "status": "no_consta",
            "source_artifact": None,
            "quant_intel_present_but_not_substituted": intel_present,
            "message": (
                "No consta ninguna traza de decisión capturada en origen para las corridas actuales. "
                "Esta vista no reconstruye decisiones pasadas con reglas actuales ni sustituye trazas "
                "por el snapshot de quant_intel.json."
            ),
            "traces": [],
            "instrumentation_pending": [
                "Exportar decision_traces por rebalanceo desde run_portfolio_simulation (inputs, score/ranking, filtros, pesos, orden y fill o motivo de omisión).",
                "Persistir snapshots archivados de quant_intel.json por fecha para evaluar GEX/5m/RSS en forward sin usar datos actuales sobre el pasado.",
            ],
            "tags": _make_tags("no_disponible", "historico_exploratorio", "propuesta"),
        }

    normalized: list[dict[str, Any]] = []
    for idx, tr in enumerate(raw_traces[:50]):
        normalized.append(
            {
                "trace_id": str(tr.get("trace_id") or f"trace-{idx + 1}"),
                "run_id": str(tr.get("run_id") or "no consta"),
                "strategy_id": str(tr.get("strategy_id") or "no consta"),
                "date": str(tr.get("date") or "no consta"),
                "symbol": str(tr.get("symbol") or "no consta"),
                "inputs_available": _normalize_stage(tr.get("inputs_available")),
                "score_and_rank": _normalize_stage(tr.get("score_and_rank")),
                "filters": _normalize_stage(tr.get("filters")),
                "weights": _normalize_stage(tr.get("weights")),
                "order": _normalize_stage(tr.get("order")),
                "fill_or_omission": _normalize_stage(tr.get("fill_or_omission")),
                "tags": tr.get("tags")
                if isinstance(tr.get("tags"), dict)
                else _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
            }
        )

    return {
        "available": True,
        "status": "ok",
        "source_artifact": source_file,
        "quant_intel_present_but_not_substituted": intel_present,
        "message": f"Mostrando {len(normalized)} traza(s) capturada(s) en origen desde {source_file}.",
        "traces": normalized,
        "instrumentation_pending": [],
        "tags": _make_tags("estimado", "historico_exploratorio", _STATUS_IMPL),
    }


def build_learn_payload(
    config: StrategyConfig,
    *,
    backtest_data: dict[str, Any],
    arena_data: dict[str, Any],
    intel_data: dict[str, Any],
) -> dict[str, Any]:
    """Assemble strictly read-only, secret-free, path-free Laboratorio Quant payload."""
    catalog = get_learn_catalog()
    compare = _build_compare_section(backtest_data, arena_data)
    decision_trace = _build_decision_trace_section(config, intel_data)
    return {
        "catalog_version": catalog["catalog_version"],
        "supported_artifact_schema_version": catalog["supported_artifact_schema_version"],
        "formula_spec_in_sync": catalog["formula_spec_in_sync"],
        "catalog": catalog,
        "compare": compare,
        "decision_trace": decision_trace,
        "instrumentation_gaps": [
            "Trazas por decisión (strategy, date, ticker → inputs → score/rank → filtro → pesos → orden → fill/omisión) capturadas en origen.",
            "Benchmark S&P 500 Total Return (^SP500TR) y libro de acciones corporativas sin ajuste retroactivo.",
            "Control EW del universo integrado en Arena y variante EW escalado por risk_budget_mult macro.",
            "Walk-forward cronológico purgado con ventanas de test no solapadas.",
            "Snapshots históricos archivados de opciones (GEX), intradía 5m y titulares RSS para validación forward.",
        ],
    }


def _e(val: Any) -> str:
    return html.escape(str("" if val is None else val), quote=True)


def _fmt_pct(val: Any, dec: int = 2) -> str:
    f = _finite_float_or_none(val)
    if f is None:
        return "—"
    return f"{f * 100.0:.{dec}f}%"


def _fmt_num(val: Any, dec: int = 2) -> str:
    f = _finite_float_or_none(val)
    if f is None:
        return "—"
    return f"{f:.{dec}f}"


def _fmt_usd(val: Any) -> str:
    f = _finite_float_or_none(val)
    if f is None:
        return "—"
    return f"${f:,.2f}"


def _fmt_stage(val: Any) -> str:
    if isinstance(val, (dict, list)):
        return _e(json.dumps(val, ensure_ascii=False, sort_keys=True))
    return _e(val)


def _render_tags_html(tags: dict[str, Any]) -> str:
    origin = _e(tags.get("data_origin", "no_disponible"))
    exp = _e(tags.get("experiment_context", "historico_exploratorio"))
    status = _e(tags.get("formula_status", "propuesta"))
    return (
        '<div class="tag-group">'
        f'<span class="tag tag-origin">{origin}</span>'
        f'<span class="tag tag-exp">{exp}</span>'
        f'<span class="tag tag-status">{status}</span>'
        "</div>"
    )


def _render_aligned_svg(aligned_curves: dict[str, Any]) -> str:
    dates = aligned_curves.get("dates") or []
    series_list = aligned_curves.get("series") or []
    w, h = 860, 280
    pad_l, pad_r, pad_t, pad_b = 64, 20, 42, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_vals = [
        float(v)
        for s in series_list
        for v in (s.get("values") or [])
        if v is not None and math.isfinite(float(v))
    ]
    if not dates or not all_vals:
        return (
            f'<svg viewBox="0 0 {w} {h}" height="{h}" style="width:100%;height:{h}px;display:block;" '
            'role="img" aria-label="Curvas comparativas">'
            f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" fill="#7c8596" font-size="12.5" font-family="system-ui,sans-serif">'
            "Sin curvas publicadas disponibles para comparar</text></svg>"
        )

    ymin = min(all_vals) * 0.96
    ymax = max(all_vals) * 1.04
    if ymax <= ymin:
        ymax = ymin + 100.0
    span = ymax - ymin
    n = len(dates)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" height="{h}" style="width:100%;height:{h}px;display:block;" '
        'role="img" aria-label="Curvas alineadas sin backfill">'
    ]
    for step in range(5):
        frac = step / 4.0
        yv = ymin + span * frac
        yp = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            'stroke="rgba(255,255,255,0.07)" />'
        )
        parts.append(
            f'<text x="{pad_l - 9}" y="{yp + 3.5:.1f}" text-anchor="end" fill="#7c8596" '
            f'font-size="10" font-family="ui-monospace,monospace">${yv:,.0f}</text>'
        )

    if n >= 2:
        for idx, anchor in ((0, "start"), (n // 2, "middle"), (n - 1, "end")):
            xp = pad_l + (plot_w * idx / max(1, n - 1))
            parts.append(
                f'<text x="{xp:.1f}" y="{h - 10}" text-anchor="{anchor}" fill="#7c8596" '
                f'font-size="10" font-family="ui-monospace,monospace">{_e(str(dates[idx])[:10])}</text>'
            )

    # Split into separate polyline segments whenever value is None (ZERO backfill / ffill)
    for s in series_list:
        vals = s.get("values") or []
        color = _e(s.get("color") or "#2dd4bf")
        key = _e(s.get("key") or "series")
        segments: list[list[str]] = []
        current_seg: list[str] = []
        for i, v in enumerate(vals):
            if v is None or not math.isfinite(float(v)):
                if len(current_seg) >= 2:
                    segments.append(current_seg)
                current_seg = []
                continue
            x = pad_l + (plot_w * i / max(1, n - 1))
            y = pad_t + plot_h - ((float(v) - ymin) / span) * plot_h
            current_seg.append(f"{x:.1f},{y:.1f}")
        if len(current_seg) >= 2:
            segments.append(current_seg)
        parts.append(f'<g data-series="{key}">')
        for seg in segments:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" points="{" ".join(seg)}" />'
            )
        parts.append("</g>")

    lx = float(pad_l)
    ly = 15.0
    for s in series_list:
        label = str(s.get("label") or s.get("key") or "")
        short_lbl = label if len(label) <= 22 else (label[:21] + "…")
        color = _e(s.get("color") or "#2dd4bf")
        item_w = max(98.0, len(short_lbl) * 6.0 + 24.0)
        if lx + item_w > w - pad_r:
            lx = float(pad_l)
            ly += 15.0
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 4:.1f}" width="11" height="3" rx="1.5" fill="{color}" />')
        parts.append(
            f'<text x="{lx + 15:.1f}" y="{ly:.1f}" fill="#c5cbd6" font-size="10">{_e(short_lbl)}</text>'
        )
        lx += item_w

    parts.append("</svg>")
    return "".join(parts)


def render_learn_html(payload: dict[str, Any]) -> str:
    """Render offline LAN-safe, fully HTML-escaped Laboratorio Quant page (zero external CDNs)."""
    catalog = payload["catalog"]
    compare = payload["compare"]
    trace = payload["decision_trace"]
    examples = catalog["worked_examples"]

    lessons_html = ""
    for lesson in catalog["lessons"]:
        ex_html = ""
        ex_id = lesson.get("example_id")
        if ex_id and ex_id in examples:
            ex = examples[ex_id]
            ex_html = (
                '<div class="example-box">'
                f'<div class="ex-title">Ejemplo verificable: {_e(ex["title"])}</div>'
                f'<p>{_e(ex["explanation_es"])}</p>'
                f'<pre class="mono-block">{_e(json.dumps(ex["outputs"], ensure_ascii=False, indent=2))}</pre>'
                "</div>"
            )
        lessons_html += (
            f'<article class="lesson-card" id="{_e(lesson["id"])}">'
            f'<div class="card-head"><h3>{_e(lesson["title"])}</h3>{_render_tags_html(lesson["tags"])}</div>'
            f'<div class="formula-line"><code>{_e(lesson["formula_implemented"])}</code></div>'
            f'<div class="meta-line"><span>Ref: <code>{_e(lesson["code_ref"])}</code></span> · '
            f'<span>Unidades: {_e(lesson["units"])}</span> · '
            f'<span>Frecuencia: {_e(lesson["frequency"])}</span></div>'
            f'<div class="tri-grid">'
            f'<div><strong>Qué mide</strong><p>{_e(lesson["que_mide"])}</p></div>'
            f'<div><strong>Cómo lo calcula QuantBot</strong><p>{_e(lesson["como_lo_calcula_quantbot"])}</p></div>'
            f'<div><strong>Qué no permite concluir</strong><p>{_e(lesson["que_no_permite_concluir"])}</p></div>'
            f"</div>"
            f'<div class="assump-line"><strong>Supuestos:</strong> {_e(lesson["assumptions"])} '
            f'<strong>Limitaciones:</strong> {_e(lesson["limitations"])}</div>'
            f"{ex_html}"
            "</article>"
        )

    signals_rows_html = "".join(
        "<tr>"
        f"<td><code>{_e(sig['id'])}</code></td>"
        f"<td><strong>{_e(sig['name'])}</strong></td>"
        f"<td class='wrap'><code>{_e(sig['formula_implemented'])}</code></td>"
        f"<td><code>{_e(sig['code_ref'])}</code></td>"
        f"<td>{_e(sig['backtest_parity'])}</td>"
        f"<td>{_render_tags_html(sig['tags'])}</td>"
        "</tr>"
        for sig in catalog["signals"]
    )

    warnings_html = "".join(
        f'<div class="warn-item sev-{_e(w["severity"])}"><strong>{_e(w["code"])}:</strong> {_e(w["message"])}</div>'
        for w in compare["warnings"]
    )

    compare_rows_html = ""
    for row in compare["rows"]:
        null_txt = ", ".join(f"{k}: {v}" for k, v in (row.get("null_reasons") or {}).items())
        compare_rows_html += (
            "<tr>"
            f"<td><strong>{_e(row['name'])}</strong><div class='cell-sub'>{_e(row['source_artifact'])} · {_e(row['run_id'] or 'sin run_id')}</div></td>"
            f"<td>{_render_tags_html(row['tags'])}</td>"
            f"<td class='num'>{_fmt_pct(row['cagr'])}</td>"
            f"<td class='num'>{_fmt_pct(row['total_return'])}</td>"
            f"<td class='num'>{_fmt_pct(row['ann_vol'])}</td>"
            f"<td class='num'>{_fmt_num(row['sharpe'])}</td>"
            f"<td class='num'>{_fmt_num(row['sortino'])}</td>"
            f"<td class='num'>{_fmt_pct(row['max_drawdown'])}</td>"
            f"<td class='num'>{_fmt_num(row['calmar'])}</td>"
            f"<td class='num'>{_fmt_pct(row['annual_turnover'])}</td>"
            f"<td class='num'>{'—' if row['total_trades'] is None else _e(row['total_trades'])}</td>"
            f"<td class='wrap'>{_e(null_txt or row.get('metric_status') or '—')}</td>"
            "</tr>"
        )
    if not compare_rows_html:
        compare_rows_html = '<tr><td colspan="12" class="empty">No hay métricas publicadas todavía.</td></tr>'

    paper_rows_html = "".join(
        "<tr>"
        f"<td><strong>{_e(r['short_name'])}</strong></td>"
        f"<td>{'sí' if r['paper_db_exists'] else 'no'}</td>"
        f"<td class='num'>{_fmt_usd(r['equity'])}</td>"
        f"<td class='num'>{_fmt_pct(r['paper_return_pct'])}</td>"
        f"<td class='num'>{_fmt_pct(r['gross_exposure'])}</td>"
        f"<td class='num'>{_fmt_pct(r['drawdown_pct'])}</td>"
        f"<td>{_e(r['last_rebalance_date'] or '—')}</td>"
        "</tr>"
        for r in compare["paper_forward"]["rows"]
    )
    if not paper_rows_html:
        paper_rows_html = '<tr><td colspan="7" class="empty">Sin carteras paper forward inicializadas.</td></tr>'

    if trace["available"]:
        traces_body_html = "".join(
            "<div class='trace-card'>"
            f"<div class='card-head'><strong>{_e(t['strategy_id'])} · {_e(t['symbol'])} · {_e(t['date'])}</strong>"
            f"{_render_tags_html(t['tags'])}</div>"
            "<div class='trace-grid'>"
            f"<div><span>Inputs</span><pre class='mono-block'>{_fmt_stage(t['inputs_available'])}</pre></div>"
            f"<div><span>Score / Ranking</span><pre class='mono-block'>{_fmt_stage(t['score_and_rank'])}</pre></div>"
            f"<div><span>Filtros</span><pre class='mono-block'>{_fmt_stage(t['filters'])}</pre></div>"
            f"<div><span>Pesos</span><pre class='mono-block'>{_fmt_stage(t['weights'])}</pre></div>"
            f"<div><span>Orden</span><pre class='mono-block'>{_fmt_stage(t['order'])}</pre></div>"
            f"<div><span>Fill / Omisión</span><pre class='mono-block'>{_fmt_stage(t['fill_or_omission'])}</pre></div>"
            "</div></div>"
            for t in trace["traces"]
        )
    else:
        intel_note = (
            " Nota: existe quant_intel.json, pero NO se sustituye por trazas históricas."
            if trace["quant_intel_present_but_not_substituted"]
            else ""
        )
        traces_body_html = (
            '<div class="empty-box">'
            f"<strong>Estado: {_e(trace['status'])}</strong> — {_e(trace['message'])}{_e(intel_note)}"
            "</div>"
        )

    gaps_html = "".join(f"<li>{_e(g)}</li>" for g in payload.get("instrumentation_gaps") or [])
    svg_chart = _render_aligned_svg(compare["aligned_curves"])
    prov_arena = compare["provenance"]["arena"]
    prov_bt = compare["provenance"]["backtest"]
    sync_label = "Sincronizado" if payload["formula_spec_in_sync"] else "DESFASADO"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantBot · Laboratorio Quant</title>
  <style>
    :root {{
      --bg: #090a0c; --surface: #111317; --surface-2: #171a20; --surface-3: #1e222a;
      --border: rgba(255,255,255,0.08); --border-strong: rgba(255,255,255,0.15);
      --text: #f3f4f6; --text-2: #c5cbd6; --muted: #7c8596;
      --accent: #2dd4bf; --accent-2: #60a5fa; --green: #34d399;
      --red: #f87171; --amber: #fbbf24;
      --shadow-card: inset 0 1px 0 rgba(255,255,255,0.04), 0 8px 28px rgba(0,0,0,0.28);
      --mono: "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", system-ui, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; color-scheme: dark; }}
    body {{
      margin: 0; padding: 0 0 38px 0;
      background:
        radial-gradient(1100px 460px at 78% -10%, rgba(45,212,191,0.055), transparent 62%),
        radial-gradient(840px 380px at 15% 0%, rgba(96,165,250,0.04), transparent 58%),
        var(--bg);
      color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .topbar {{
      position: sticky; top: 0; z-index: 40;
      backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
      background: rgba(9,10,12,0.84); border-bottom: 1px solid var(--border);
    }}
    .topbar-inner {{
      max-width: 1440px; margin: 0 auto; padding: 11px 22px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    }}
    .brand-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .brand-mark {{
      width: 28px; height: 28px; border-radius: 8px;
      background: linear-gradient(135deg, rgba(45,212,191,0.18), rgba(96,165,250,0.1));
      border: 1px solid rgba(45,212,191,0.35); color: var(--accent);
      display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }}
    .container {{ max-width: 1440px; margin: 0 auto; padding: 16px 22px 0 22px; }}
    h1 {{ margin: 0; font-size: 1.12rem; font-weight: 700; letter-spacing: -0.025em; display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }}
    h2 {{ margin: 0 0 10px 0; font-size: 1.02rem; font-weight: 650; letter-spacing: -0.015em; color: var(--text); }}
    h3 {{ margin: 0; font-size: 0.96rem; font-weight: 650; letter-spacing: -0.01em; color: var(--text); }}
    .eyebrow {{
      display: block; font-size: 0.67rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.085em; color: var(--muted); margin-bottom: 3px;
    }}
    .sub {{ color: var(--muted); font-size: 0.80rem; margin-bottom: 14px; }}
    .pill {{
      display: inline-flex; align-items: center; gap: 5px;
      padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
      font-variant-numeric: tabular-nums lining-nums;
    }}
    .pill.sync-ok {{ border-color: rgba(52,211,153,0.38); color: #6ee7b7; background: rgba(52,211,153,0.1); }}
    .pill.sync-bad {{ border-color: rgba(248,113,113,0.45); color: #fca5a5; background: rgba(248,113,113,0.12); }}
    .nav-row {{ display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }}
    a.nav-btn {{
      text-decoration: none; background: var(--surface-2); color: var(--text-2);
      border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px;
      font-size: 0.78rem; font-weight: 600; transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
    }}
    a.nav-btn:hover {{ border-color: var(--border-strong); color: var(--text); background: var(--surface-3); }}
    .tabs {{
      display: inline-flex; gap: 3px; padding: 4px; margin-bottom: 16px; flex-wrap: wrap;
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      box-shadow: var(--shadow-card);
    }}
    button.tab-btn {{
      background: transparent; color: var(--muted); border: 1px solid transparent;
      border-radius: 7px; padding: 7px 14px; font-size: 0.80rem; font-weight: 600;
      font-family: var(--sans); cursor: pointer; transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease;
    }}
    button.tab-btn:hover {{ color: var(--text); background: var(--surface-2); }}
    button.tab-btn.active {{
      background: rgba(45,212,191,0.13); border-color: rgba(45,212,191,0.4); color: #99f6e4;
    }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .card, .lesson-card, .trace-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 14px; box-shadow: var(--shadow-card); padding: 17px 19px; margin-bottom: 13px;
    }}
    .lesson-card {{ transition: border-color 0.15s ease; }}
    .lesson-card:hover {{ border-color: var(--border-strong); }}
    .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; margin-bottom: 9px; }}
    .tag-group {{ display: flex; gap: 5px; flex-wrap: wrap; }}
    .tag {{
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 0.69rem; padding: 2px 8px; border-radius: 999px; font-family: var(--mono);
      border: 1px solid var(--border); background: var(--surface-2); font-weight: 600;
    }}
    .tag::before {{ content: ""; width: 5px; height: 5px; border-radius: 50%; background: currentColor; }}
    .tag-origin {{ border-color: rgba(45,212,191,0.4); color: #99f6e4; background: rgba(45,212,191,0.08); }}
    .tag-exp {{ border-color: rgba(251,191,36,0.38); color: #fcd34d; background: rgba(251,191,36,0.08); }}
    .tag-status {{ border-color: rgba(52,211,153,0.38); color: #6ee7b7; background: rgba(52,211,153,0.08); }}
    .formula-line {{
      background: var(--surface-2); border: 1px solid var(--border); border-left: 2px solid var(--accent);
      border-radius: 7px; padding: 8px 12px; margin: 7px 0; overflow-x: auto;
      font-family: var(--mono); font-size: 0.80rem; color: var(--text);
    }}
    .meta-line, .assump-line, .cell-sub {{ font-size: 0.77rem; color: var(--muted); }}
    .tri-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; margin: 11px 0; }}
    .tri-grid > div {{
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 11px 13px;
    }}
    .tri-grid > div strong {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); display: block; margin-bottom: 4px; }}
    .tri-grid p {{ margin: 0; font-size: 0.83rem; color: var(--text-2); }}
    .example-box {{
      margin-top: 11px; padding: 12px 14px; border-radius: 9px;
      background: rgba(45,212,191,0.05); border: 1px solid rgba(45,212,191,0.24);
    }}
    .ex-title {{ font-weight: 650; font-size: 0.84rem; margin-bottom: 4px; color: #99f6e4; }}
    .example-box p {{ margin: 3px 0 6px 0; font-size: 0.82rem; color: var(--text-2); }}
    .mono-block {{
      margin: 6px 0 0 0; padding: 9px 11px; border-radius: 7px;
      background: #0a0c10; border: 1px solid var(--border); font-family: var(--mono);
      font-size: 0.74rem; color: var(--text-2); overflow-x: auto; white-space: pre-wrap;
      font-variant-numeric: tabular-nums lining-nums;
    }}
    .warn-item {{
      padding: 8px 12px; border-radius: 8px; margin-bottom: 7px; font-size: 0.81rem;
      border: 1px solid var(--border); background: var(--surface-2);
    }}
    .sev-error {{ border-color: rgba(248,113,113,0.45); color: #fecaca; background: rgba(248,113,113,0.1); }}
    .sev-warn {{ border-color: rgba(251,191,36,0.42); color: #fde68a; background: rgba(251,191,36,0.09); }}
    .sev-info {{ border-color: rgba(45,212,191,0.34); color: #99f6e4; background: rgba(45,212,191,0.06); }}
    .table-wrap {{ overflow-x: auto; border-radius: 9px; border: 1px solid var(--border); background: rgba(9,10,12,0.35); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.81rem; font-variant-numeric: tabular-nums lining-nums; }}
    th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.055); white-space: nowrap; }}
    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: rgba(255,255,255,0.025); }}
    th {{ color: var(--muted); font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; background: rgba(23,26,32,0.72); }}
    td.num, th.num {{ text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums lining-nums; }}
    td.wrap {{ white-space: normal; min-width: 220px; max-width: 420px; color: var(--text-2); }}
    .empty, .empty-box {{ color: var(--muted); font-size: 0.84rem; padding: 14px; border-radius: 9px; background: var(--surface-2); border: 1px dashed var(--border-strong); }}
    .trace-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 9px; margin-top: 8px; }}
    .trace-grid span {{ font-size: 0.69rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
    ul.gaps {{ margin: 8px 0 0 18px; padding: 0; font-size: 0.82rem; color: var(--text-2); }}
    ul.gaps li {{ margin-bottom: 5px; }}
    code {{ font-family: var(--mono); font-size: 0.82em; color: #e2e8f0; }}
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
        <h1>
          <span>Laboratorio Quant</span>
          <span class="pill">Catálogo v{_e(payload["catalog_version"])}</span>
          <span class="pill">Schema v{_e(payload["supported_artifact_schema_version"])}</span>
          <span class="pill {"sync-ok" if payload["formula_spec_in_sync"] else "sync-bad"}">{_e(sync_label)}</span>
        </h1>
      </div>
      <div class="nav-row">
        <a id="link-panel" class="nav-btn" href="/">← Panel en Vivo</a>
        <a id="link-calls" class="nav-btn" href="/calls">Calls</a>
        <a id="link-api" class="nav-btn" href="/api/learn">JSON /api/learn</a>
      </div>
    </div>
  </header>

  <div class="container">
    <div class="sub">Lectura estricta sobre artefactos locales · Sin llamadas externas · Sin recálculo en navegador</div>

    <div class="tabs" role="tablist">
      <button type="button" class="tab-btn active" data-tab="aprende">1. Aprende</button>
      <button type="button" class="tab-btn" data-tab="compara">2. Compara</button>
      <button type="button" class="tab-btn" data-tab="decision">3. Sigue una decisión</button>
    </div>

    <section id="panel-aprende" class="panel active">
      <div class="card">
        <h2>Taxonomía de etiquetas (tres preguntas independientes)</h2>
        <div class="tri-grid">
          <div><strong>Origen del dato</strong><p><code>{_e(", ".join(DATA_ORIGIN_TAGS))}</code></p></div>
          <div><strong>Experimento</strong><p><code>{_e(", ".join(EXPERIMENT_TAGS))}</code></p></div>
          <div><strong>Estado de la fórmula</strong><p><code>{_e(", ".join(FORMULA_STATUS_TAGS))}</code></p></div>
        </div>
        <div class="meta-line">{_e(catalog["tag_taxonomy"]["contrast_note"])}</div>
      </div>
      {lessons_html}
      <div class="card">
        <h2>Catálogo de señales (IDs estables)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>ID</th><th>Señal</th><th>Fórmula implementada</th><th>Código</th><th>Paridad BT</th><th>Etiquetas</th></tr></thead>
            <tbody>{signals_rows_html}</tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="panel-compara" class="panel">
      <div class="card">
        <h2>Procedencia y advertencias de comparabilidad</h2>
        <div class="meta-line">
          arena_metrics.json: schema={_e(prov_arena.get("schema_version") or "ausente")}, run_id={_e(prov_arena.get("run_id") or "—")}, commit={_e((prov_arena.get("git_commit") or "—")[:8])} ·
          backtest_metrics.json: schema={_e(prov_bt.get("schema_version") or "ausente")}, run_id={_e(prov_bt.get("run_id") or "—")}, commit={_e((prov_bt.get("git_commit") or "—")[:8])}
        </div>
        <div style="margin-top:8px;">{warnings_html}</div>
      </div>
      <div class="card">
        <h2>Curvas alineadas (sin backfill ni relleno hacia adelante)</h2>
        {svg_chart}
      </div>
      <div class="card">
        <h2>Métricas publicadas verbatim (sin recálculo)</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Serie / Control</th><th>Etiquetas</th><th class="num">CAGR</th><th class="num">Ret. Total</th>
                <th class="num">Vol.</th><th class="num">Sharpe</th><th class="num">Sortino</th>
                <th class="num">MaxDD</th><th class="num">Calmar</th><th class="num">Turnover</th>
                <th class="num">Trades</th><th>Estado / Nulos</th>
              </tr>
            </thead>
            <tbody>{compare_rows_html}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Distinción temporal: subperiodo vs walk-forward vs paper forward</h2>
        <div class="tri-grid">
          <div><strong>Subperiodos exploratorios</strong><p>{_e("Disponibles en arena_metrics.json (NO walk-forward validado)." if compare["subperiods_exploratory"]["available"] else "No disponibles.")}</p></div>
          <div><strong>Walk-forward validado</strong><p>{_e(compare["walk_forward_validated"]["note"])}</p></div>
          <div><strong>Paper forward</strong><p>{_e("Carteras paper locales detectadas." if compare["paper_forward"]["available"] else "Sin carteras paper activas.")}</p></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Estrategia</th><th>DB</th><th class="num">Equity</th><th class="num">PnL %</th><th class="num">Exp. Bruta</th><th class="num">DD</th><th>Último Rebal.</th></tr></thead>
            <tbody>{paper_rows_html}</tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="panel-decision" class="panel">
      <div class="card">
        <h2>Sigue una decisión (estrategia → fecha → ticker → fill / omisión)</h2>
        {traces_body_html}
      </div>
      <div class="card">
        <h2>Vistas que aún dependen de instrumentación adicional</h2>
        <ul class="gaps">{gaps_html}</ul>
      </div>
    </section>
  </div>
  <script>
    (function () {{
      const tokenParam = new URLSearchParams(window.location.search).get("token") || "";
      if (tokenParam) {{
        const enc = encodeURIComponent(tokenParam);
        const lp = document.getElementById("link-panel");
        const lc = document.getElementById("link-calls");
        const la = document.getElementById("link-api");
        if (lp) lp.href = "/?token=" + enc;
        if (lc) lc.href = "/calls?token=" + enc;
        if (la) la.href = "/api/learn?token=" + enc;
      }}
      const buttons = document.querySelectorAll("button.tab-btn");
      const panels = document.querySelectorAll("section.panel");
      buttons.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          const target = btn.getAttribute("data-tab");
          buttons.forEach(function (b) {{ b.classList.toggle("active", b === btn); }});
          panels.forEach(function (p) {{ p.classList.toggle("active", p.id === "panel-" + target); }});
        }});
      }});
    }})();
  </script>
</body>
</html>"""
