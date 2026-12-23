"""Plain-Spanish Calls & Market Signals engine with causal commodity analytics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from quantbot.calendar_us import last_trading_day
from quantbot.config import SECTOR_MAP, StrategyConfig
from quantbot.macro import (
    _causal_slice,
    _to_naive_ny_ts,
    _trailing_mean_trend,
    evaluate_macro_regime,
)

COMMODITY_SYMBOLS: tuple[str, ...] = ("GC=F", "HG=F", "CL=F", "DX-Y.NYB")
READONLY_CACHE_MACRO_SYMBOLS: tuple[str, ...] = (
    "GC=F",
    "HG=F",
    "CL=F",
    "DX-Y.NYB",
    "^VIX",
    "^VIX3M",
    "^TNX",
    "^IRX",
)

_COMMODITY_META: dict[str, dict[str, str]] = {
    "GC=F": {
        "name_es": "Oro",
        "role_es": "Termómetro de refugio e inflación",
        "unit_es": "USD/oz",
    },
    "HG=F": {
        "name_es": "Cobre",
        "role_es": "Termómetro de crecimiento industrial (Dr. Cobre)",
        "unit_es": "USD/lb",
    },
    "CL=F": {
        "name_es": "Petróleo WTI",
        "role_es": "Termómetro de energía y presión en precios",
        "unit_es": "USD/barril",
    },
    "DX-Y.NYB": {
        "name_es": "Índice Dólar (DXY)",
        "role_es": "Fuerza del dólar frente a otras divisas",
        "unit_es": "pts",
    },
}

_SECTOR_ES: dict[str, str] = {
    "Technology": "Tecnología",
    "Communication Services": "Comunicación",
    "Consumer Discretionary": "Consumo discrecional",
    "Consumer Staples": "Consumo básico",
    "Healthcare": "Salud",
    "Financials": "Financiero",
    "Industrials": "Industria",
    "Energy": "Energía",
    "Utilities & Materials": "Servicios y Materiales",
}


@dataclass(frozen=True)
class CommoditySignal:
    """Read-only causal commodity/FX signal (never tradable as an order)."""

    symbol: str
    name_es: str
    role_es: str
    tradable: bool
    available: bool
    date: str | None
    price: float | None
    ret_5d: float | None
    ret_21d: float | None
    ret_63d: float | None
    trend_126d: float | None
    dist_high_126d: float | None
    verdict_code: str
    verdict_es: str
    tone: str
    plain_explanation_es: str
    strategy_effect_es: str
    sector_tilts: dict[str, float]
    sparkline: list[float]
    chart_levels: dict[str, float | None] = field(default_factory=dict)
    chart_lines: list[dict[str, Any]] = field(default_factory=list)
    copy_text_es: str = ""
    math_breakdown: dict[str, Any] = field(default_factory=dict)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _lookback_return_detail(series: pd.Series, lookback: int) -> tuple[float | None, str | None, float | None]:
    if len(series) < 2:
        return None, None, None
    ref_idx = max(0, len(series) - (lookback + 1))
    ref_val = float(series.iloc[ref_idx])
    last_val = float(series.iloc[-1])
    if not (math.isfinite(ref_val) and math.isfinite(last_val) and ref_val > 0.0):
        return None, None, None
    ref_date = pd.Timestamp(series.index[ref_idx]).strftime("%Y-%m-%d")
    return float(last_val / ref_val - 1.0), ref_date, ref_val


def _lookback_return(series: pd.Series, lookback: int) -> float | None:
    ret, _, _ = _lookback_return_detail(series, lookback)
    return ret


def _dist_from_high(series: pd.Series, window: int = 126) -> float | None:
    if series.empty:
        return None
    tail = series.iloc[-window:]
    high_val = float(tail.max())
    last_val = float(tail.iloc[-1])
    if not (math.isfinite(high_val) and math.isfinite(last_val) and high_val > 0.0):
        return None
    return float(last_val / high_val - 1.0)


def _copper_gold_detail(
    copper_s: pd.Series,
    gold_s: pd.Series,
) -> tuple[float | None, float | None, float | None]:
    if copper_s.empty or gold_s.empty:
        return None, None, None
    joined = pd.concat([copper_s.rename("cu"), gold_s.rename("au")], axis=1).dropna()
    joined = joined[joined["au"] > 0.0]
    if joined.empty:
        return None, None, None
    cu_au_ratio = joined["cu"] / joined["au"]
    trend = float(_trailing_mean_trend(cu_au_ratio, window=126))
    last_ratio = float(cu_au_ratio.iloc[-1])
    sma_ratio = float(cu_au_ratio.iloc[-126:].mean())
    if not (math.isfinite(last_ratio) and math.isfinite(sma_ratio)):
        return trend, None, None
    return trend, last_ratio, sma_ratio


def _copper_gold_trend_126d(
    copper_s: pd.Series,
    gold_s: pd.Series,
) -> float | None:
    trend, _, _ = _copper_gold_detail(copper_s, gold_s)
    return trend


def _dist_pct_points(price: float | None, spot: float | None) -> float | None:
    if price is None or spot is None or not (math.isfinite(price) and math.isfinite(spot) and spot > 0.0):
        return None
    return round((price - spot) / spot * 100.0, 2)


_LINE_KIND_ORDER: dict[str, int] = {
    "resistance": 0,
    "spot": 1,
    "fair": 2,
    "support": 3,
}


def _make_chart_line(
    label_es: str,
    kind: str,
    price: float | None,
    spot: float | None,
    note_es: str,
) -> dict[str, Any] | None:
    val = _safe_float(price)
    if val is None:
        return None
    dist = 0.0 if kind == "spot" else _dist_pct_points(val, spot)
    return {
        "label_es": label_es,
        "kind": kind,
        "price": round(val, 4),
        "dist_pct": dist,
        "note_es": note_es,
    }


def _sort_chart_lines(lines: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    valid = [ln for ln in lines if ln is not None]
    valid.sort(key=lambda ln: (-float(ln["price"]), _LINE_KIND_ORDER.get(str(ln["kind"]), 9), str(ln["label_es"])))
    return valid


def _empty_commodity_chart_levels() -> dict[str, float | None]:
    return {
        "support_20d": None,
        "support_63d": None,
        "sma_50": None,
        "sma_126": None,
        "resistance_20d": None,
        "resistance_126d": None,
    }


def _build_commodity_chart_package(
    symbol: str,
    name_es: str,
    unit_es: str,
    verdict_es: str,
    last_date: str,
    s: pd.Series,
    price: float,
) -> tuple[dict[str, float | None], list[dict[str, Any]], str]:
    def _opt_round(val: float) -> float | None:
        return round(float(val), 4) if math.isfinite(float(val)) else None

    tail_20 = s.iloc[-20:]
    tail_50 = s.iloc[-50:]
    tail_63 = s.iloc[-63:]
    tail_126 = s.iloc[-126:]

    levels: dict[str, float | None] = {
        "support_20d": _opt_round(float(tail_20.min())) if not tail_20.empty else None,
        "support_63d": _opt_round(float(tail_63.min())) if not tail_63.empty else None,
        "sma_50": _opt_round(float(tail_50.mean())) if not tail_50.empty else None,
        "sma_126": _opt_round(float(tail_126.mean())) if not tail_126.empty else None,
        "resistance_20d": _opt_round(float(tail_20.max())) if not tail_20.empty else None,
        "resistance_126d": _opt_round(float(tail_126.max())) if not tail_126.empty else None,
    }

    lines = _sort_chart_lines(
        [
            _make_chart_line(
                "Máximo 6 meses",
                "resistance",
                levels["resistance_126d"],
                price,
                "Techo principal del último medio año.",
            ),
            _make_chart_line(
                "Techo reciente 1 mes",
                "resistance",
                levels["resistance_20d"],
                price,
                "Zona donde frenó en las últimas ~20 sesiones.",
            ),
            _make_chart_line(
                "PRECIO HOY",
                "spot",
                price,
                price,
                f"Último cierre en caché ({last_date}).",
            ),
            _make_chart_line(
                "Media 50 sesiones",
                "fair",
                levels["sma_50"],
                price,
                "Tendencia corta de referencia (~2,5 meses).",
            ),
            _make_chart_line(
                "Media 6 meses",
                "fair",
                levels["sma_126"],
                price,
                "Tendencia de fondo (~126 sesiones).",
            ),
            _make_chart_line(
                "Suelo reciente 1 mes",
                "support",
                levels["support_20d"],
                price,
                "Suelo cercano del último mes.",
            ),
            _make_chart_line(
                "Suelo fuerte 3 meses",
                "support",
                levels["support_63d"],
                price,
                "Base sólida de los últimos 3 meses.",
            ),
        ]
    )

    sheet_lines = [
        f"{name_es} ({symbol}) · {last_date} · {verdict_es}",
        f"Unidad: {unit_es} | SOLO LECTURA (referencia para gráfico, no operable)",
        "----------------------------------------",
    ]
    for ln in lines:
        dist = ln["dist_pct"]
        dist_txt = " (hoy)" if ln["kind"] == "spot" else (f" ({dist:+.1f}%)" if dist is not None else "")
        sheet_lines.append(f"- {ln['label_es']}: {_fmt_price_es(ln['price'], symbol)}{dist_txt}")
    sheet_lines.append("Nota: Niveles calculados solo con cierres pasados (sin mirar el futuro).")
    copy_text = "\n".join(sheet_lines)

    return levels, lines, copy_text


def _build_stock_copy_text_es(
    sym: str,
    sector_es: str,
    verdict_es: str,
    levels: dict[str, Any],
    flow_plain_es: str,
    gamma_plain_es: str,
) -> str:
    def _d(val: Any) -> str:
        num = _safe_float(val)
        return f" ({num:+.1f}%)" if num is not None else ""

    lines = [
        f"{sym} ({sector_es}) · {verdict_es}",
        f"Precio hoy: {_fmt_price_es(levels.get('spot'))}",
        f"Suelo cercano: {_fmt_price_es(levels.get('support'))}{_d(levels.get('dist_support_pct'))} | S1: {_fmt_price_es(levels.get('s1'))} | S2: {_fmt_price_es(levels.get('s2'))}",
        f"Precio justo: VPOC {_fmt_price_es(levels.get('vpoc'))} | Pivote PP: {_fmt_price_es(levels.get('pivot_pp'))}",
        f"Techo cercano: {_fmt_price_es(levels.get('resistance'))}{_d(levels.get('dist_resistance_pct'))} | R1: {_fmt_price_es(levels.get('r1'))} | R2: {_fmt_price_es(levels.get('r2'))}",
    ]
    if levels.get("gamma_available"):
        lines.append(
            f"Opciones: {gamma_plain_es} · Put {_fmt_price_es(levels.get('put_wall'))} · Call {_fmt_price_es(levels.get('call_wall'))}"
        )
    else:
        lines.append(f"Opciones: {gamma_plain_es}")
    rr = _safe_float(levels.get("risk_reward"))
    rr_txt = f"{rr:.2f}x" if rr is not None else "—"
    lines.append(f"Dinero (flujo): {flow_plain_es} | Beneficio/Riesgo: {rr_txt}")
    lines.append("Referencia educativa / paper trading (no es recomendación financiera).")
    return "\n".join(lines)


def _format_tilt_summary_es(tilts: dict[str, float]) -> str:
    if not tilts:
        return "Sin ajuste sectorial activo ahora mismo en la estrategia."
    parts: list[str] = []
    for sec, val in tilts.items():
        sec_es = _SECTOR_ES.get(sec, sec)
        direction = "empuja al alza" if val > 0 else "resta peso a"
        parts.append(f"{direction} {sec_es} ({val:+.2f})")
    return "Ajuste causal en Macro/OF/GEX: " + ", ".join(parts) + "."


def _empty_commodity_math_breakdown(symbol: str, name_es: str) -> dict[str, Any]:
    return {
        "decision_rule_es": (
            f"Serie sin cierres cacheados para {name_es} ({symbol}) <= as_of_date -> "
            "veredicto UNAVAILABLE (sin efecto en pesos sectoriales)."
        ),
        "support_resistance_es": (
            f"No hay historial diario suficiente para calcular soportes, resistencias ni medias de {symbol}."
        ),
        "levels_summary": [],
        "formulas": [],
        "strategy_impact_es": (
            "tradable=False · Sin contribución en compute_commodity_sector_tilts (clip [-0.15, +0.15]) "
            "ni en MacroOrderflowGammaStrategy (clip combinado [-0.25, +0.25]) mientras falte la serie."
        ),
        "caveat_es": (
            f"Sin datos locales en macro_daily para {symbol}. "
            "Solo referencia de lectura; nunca genera órdenes."
        ),
    }


def _build_commodity_math_breakdown(
    symbol: str,
    name_es: str,
    unit_es: str,
    verdict_code: str,
    verdict_es: str,
    last_date: str,
    s: pd.Series,
    price: float,
    ret_5d_detail: tuple[float | None, str | None, float | None],
    ret_21d_detail: tuple[float | None, str | None, float | None],
    ret_63d_detail: tuple[float | None, str | None, float | None],
    trend_126d: float,
    dist_high_126d: float | None,
    cu_au_detail: tuple[float | None, float | None, float | None],
    chart_levels: dict[str, float | None],
    tilts: dict[str, float],
) -> dict[str, Any]:
    r5, d5, p5 = ret_5d_detail
    r21, d21, p21 = ret_21d_detail
    r63, d63, p63 = ret_63d_detail
    cu_au_trend, cu_au_last, cu_au_sma = cu_au_detail

    r21_cmp = r21 if r21 is not None else 0.0
    r63_cmp = r63 if r63 is not None else 0.0

    def _pct_opt(val: float | None, dec: int = 2) -> str:
        return f"{val * 100.0:+.{dec}f}%" if val is not None else "n/d"

    def _dist_str(lvl: float | None, kind: str) -> str:
        if kind == "spot":
            return "hoy"
        d = _dist_pct_points(lvl, price)
        return f"{d:+.2f}%" if d is not None else "—"

    if symbol == "GC=F":
        if r63 is not None and cu_au_trend is not None and r63 > 0.05 and cu_au_trend < -0.02:
            decision_rule_es = (
                f"Disparado BULLISH_STRONG ({verdict_es}): ret_63d {_pct_opt(r63)} > +5.00% "
                f"Y ratio Cu/Au {_pct_opt(cu_au_trend)} < -2.00% -> sesgo defensivo "
                "(Utilities & Materials +0.08, Healthcare +0.05, Consumer Staples +0.05, Consumer Discretionary -0.05)."
            )
        elif r63_cmp > 0.05 and trend_126d > 0.02:
            decision_rule_es = (
                f"Disparado BULLISH ({verdict_es}): ret_63d {_pct_opt(r63)} > +5.00% "
                f"Y trend_126d {_pct_opt(trend_126d)} > +2.00% (ratio Cu/Au {_pct_opt(cu_au_trend)}, "
                "no cruza umbral defensivo < -2.00%)."
            )
        elif r63_cmp < -0.05 and trend_126d < -0.02:
            decision_rule_es = (
                f"Disparado BEARISH ({verdict_es}): ret_63d {_pct_opt(r63)} < -5.00% "
                f"Y trend_126d {_pct_opt(trend_126d)} < -2.00%."
            )
        elif r21_cmp < -0.03:
            decision_rule_es = (
                f"Disparado CAUTION ({verdict_es}): ret_21d {_pct_opt(r21)} < -3.00% "
                f"(ret_63d {_pct_opt(r63)}, trend_126d {_pct_opt(trend_126d)})."
            )
        else:
            decision_rule_es = (
                f"Disparado NEUTRAL ({verdict_es}): sin cruzar umbrales activos "
                f"(ret_63d {_pct_opt(r63)} vs ±5%, ret_21d {_pct_opt(r21)} vs -3%, "
                f"trend_126d {_pct_opt(trend_126d)} vs ±2%, Cu/Au {_pct_opt(cu_au_trend)} vs -2%)."
            )
    elif symbol == "CL=F":
        if r63 is not None and r63 > 0.08:
            decision_rule_es = (
                f"Disparado BULLISH_STRONG ({verdict_es}): ret_63d {_pct_opt(r63)} > +8.00% "
                "-> Energy +0.08."
            )
        elif r63 is not None and r63 < -0.10:
            decision_rule_es = (
                f"Disparado BEARISH ({verdict_es}): ret_63d {_pct_opt(r63)} < -10.00% "
                "-> Energy -0.06."
            )
        elif r63_cmp > 0.03:
            decision_rule_es = (
                f"Disparado BULLISH ({verdict_es}): ret_63d {_pct_opt(r63)} > +3.00% "
                "(sin superar +8.00% para activar tilt Energy)."
            )
        elif r63_cmp < -0.04:
            decision_rule_es = (
                f"Disparado CAUTION ({verdict_es}): ret_63d {_pct_opt(r63)} < -4.00% "
                "(sin perforar -10.00% para activar tilt Energy negativo)."
            )
        else:
            decision_rule_es = (
                f"Disparado NEUTRAL ({verdict_es}): ret_63d {_pct_opt(r63)} dentro del rango "
                "[-4.00%, +3.00%] (tilt Energy: > +8% => +0.08, < -10% => -0.06)."
            )
    elif symbol == "HG=F":
        if r63 is not None and cu_au_trend is not None and r63 > 0.04 and cu_au_trend > 0.04:
            decision_rule_es = (
                f"Disparado BULLISH_STRONG ({verdict_es}): ret_63d {_pct_opt(r63)} > +4.00% "
                f"Y ratio Cu/Au {_pct_opt(cu_au_trend)} > +4.00% -> Industrials +0.06, Technology +0.05."
            )
        elif r63_cmp > 0.04 and trend_126d > 0.0:
            decision_rule_es = (
                f"Disparado BULLISH ({verdict_es}): ret_63d {_pct_opt(r63)} > +4.00% "
                f"Y trend_126d {_pct_opt(trend_126d)} > 0.00% (Cu/Au {_pct_opt(cu_au_trend)} vs +4.00%)."
            )
        elif r63_cmp < -0.06:
            decision_rule_es = (
                f"Disparado BEARISH ({verdict_es}): ret_63d {_pct_opt(r63)} < -6.00%."
            )
        elif r21_cmp < -0.03:
            decision_rule_es = (
                f"Disparado CAUTION ({verdict_es}): ret_21d {_pct_opt(r21)} < -3.00%."
            )
        else:
            decision_rule_es = (
                f"Disparado NEUTRAL ({verdict_es}): ret_63d {_pct_opt(r63)} vs (+4% / -6%), "
                f"ret_21d {_pct_opt(r21)} vs -3%, Cu/Au {_pct_opt(cu_au_trend)} vs +4%."
            )
    else:  # DX-Y.NYB
        if r63_cmp > 0.04:
            decision_rule_es = (
                f"Disparado CAUTION ({verdict_es}): ret_63d {_pct_opt(r63)} > +4.00% "
                "(viento en contra informativo para oro y exportadoras)."
            )
        elif r63_cmp < -0.04:
            decision_rule_es = (
                f"Disparado BULLISH ({verdict_es}): ret_63d {_pct_opt(r63)} < -4.00% "
                "(viento a favor informativo para oro y activos de riesgo)."
            )
        else:
            decision_rule_es = (
                f"Disparado NEUTRAL ({verdict_es}): ret_63d {_pct_opt(r63)} dentro de [-4.00%, +4.00%]."
            )

    sup_20 = chart_levels.get("support_20d")
    sup_63 = chart_levels.get("support_63d")
    sma_50 = chart_levels.get("sma_50")
    sma_126 = chart_levels.get("sma_126")
    res_20 = chart_levels.get("resistance_20d")
    res_126 = chart_levels.get("resistance_126d")

    n_20 = min(20, len(s))
    n_50 = min(50, len(s))
    n_63 = min(63, len(s))
    n_126 = min(126, len(s))

    raw_levels: list[tuple[float | None, str, str, str]] = [
        (res_126, "Máx 6M", "resistance", f"max(close[-{n_126}:]) en cierres <= {last_date}"),
        (res_20, "Techo 1M", "resistance", f"max(close[-{n_20}:]) en cierres <= {last_date}"),
        (price, "PRECIO HOY", "spot", f"Último cierre causal en caché ({last_date})"),
        (sma_50, "Media 50d", "fair", f"mean(close[-{n_50}:])"),
        (sma_126, "Media 6M", "fair", f"mean(close[-{n_126}:])"),
        (sup_20, "Suelo 1M", "support", f"min(close[-{n_20}:]) en cierres <= {last_date}"),
        (sup_63, "Suelo 3M", "support", f"min(close[-{n_63}:]) en cierres <= {last_date}"),
    ]
    raw_levels.sort(key=lambda t: (-(t[0] if t[0] is not None else -1e30), _LINE_KIND_ORDER.get(t[2], 9), t[1]))
    levels_summary = [
        {
            "label_es": lbl,
            "kind": kind,
            "price_str": _fmt_price_es(lvl, symbol),
            "dist_str": _dist_str(lvl, kind),
            "method_es": method,
        }
        for lvl, lbl, kind, method in raw_levels
        if lvl is not None
    ]

    support_resistance_es = (
        f"Extremos causales sobre {len(s)} cierres ({unit_es}): "
        f"Suelo 1M = {_fmt_price_es(sup_20, symbol)} ({_dist_str(sup_20, 'support')}), "
        f"Suelo 3M = {_fmt_price_es(sup_63, symbol)} ({_dist_str(sup_63, 'support')}), "
        f"Media 50d = {_fmt_price_es(sma_50, symbol)} ({_dist_str(sma_50, 'fair')}), "
        f"Media 6M = {_fmt_price_es(sma_126, symbol)} ({_dist_str(sma_126, 'fair')}), "
        f"Techo 1M = {_fmt_price_es(res_20, symbol)} ({_dist_str(res_20, 'resistance')}), "
        f"Máx 6M = {_fmt_price_es(res_126, symbol)} ({_dist_str(res_126, 'resistance')})."
    )

    def _ret_calc(label: str, k: int, detail: tuple[float | None, str | None, float | None]) -> str:
        rv, rd, rp = detail
        if rv is None or rp is None or rd is None:
            return f"{label}: serie insuficiente (< 2 cierres)."
        return (
            f"{label}: ({_fmt_price_es(price, symbol)} / {_fmt_price_es(rp, symbol)}) - 1 = "
            f"{rv * 100.0:+.2f}% (ref_idx=max(0, {len(s)}-({k}+1)), ref {rd})"
        )

    formulas: list[dict[str, str]] = [
        {
            "name_es": "Retornos causales (5d / 21d / 63d)",
            "formula": "r_k = (P_t / P_{t-k}) - 1, ref_idx = max(0, len(s) - (k + 1))",
            "calculation_es": (
                f"{_ret_calc('5d', 5, ret_5d_detail)} | "
                f"{_ret_calc('21d', 21, ret_21d_detail)} | "
                f"{_ret_calc('63d', 63, ret_63d_detail)}"
            ),
        },
        {
            "name_es": "Tendencia 6M y distancia al máximo 6M",
            "formula": "trend_126d = (P_t / SMA_126) - 1 ; dist_high_126d = (P_t / max(close[-126:])) - 1",
            "calculation_es": (
                f"trend_126d = ({_fmt_price_es(price, symbol)} / {_fmt_price_es(sma_126, symbol)}) - 1 = "
                f"{trend_126d * 100.0:+.2f}% | "
                f"dist_high_126d = ({_fmt_price_es(price, symbol)} / {_fmt_price_es(res_126, symbol)}) - 1 = "
                f"{_pct_opt(dist_high_126d)}"
            ),
        },
    ]

    if symbol in ("GC=F", "HG=F"):
        if cu_au_trend is not None and cu_au_last is not None and cu_au_sma is not None:
            cu_au_calc = (
                f"Ratio HG/GC actual = {cu_au_last:.6f}, SMA_126 = {cu_au_sma:.6f} -> "
                f"cu_au_trend = ({cu_au_last:.6f} / {cu_au_sma:.6f}) - 1 = {cu_au_trend * 100.0:+.2f}% "
                "(umbral oro defensivo < -2.00%; umbral cobre expansión > +4.00%)."
            )
        else:
            cu_au_calc = "Sin cruce suficiente entre series HG=F y GC=F cacheadas para calcular HG/GC."
        formulas.append(
            {
                "name_es": "Ratio Cobre/Oro (Cu/Au) causal",
                "formula": "cu_au_trend = ((HG/GC)_t / SMA_126(HG/GC)) - 1",
                "calculation_es": cu_au_calc,
            }
        )
    elif symbol == "CL=F":
        formulas.append(
            {
                "name_es": "Disparador sectorial Energía (WTI)",
                "formula": "ret_63d > +8% => Energy +0.08 ; ret_63d < -10% => Energy -0.06",
                "calculation_es": (
                    f"ret_63d actual = {_pct_opt(r63)} -> tilt Energía = "
                    f"{tilts.get('Energy', 0.0):+.2f}."
                ),
            }
        )
    else:  # DX-Y.NYB
        formulas.append(
            {
                "name_es": "Regla informativa Índice Dólar (DXY)",
                "formula": "ret_63d > +4% => viento en contra ; ret_63d < -4% => viento a favor",
                "calculation_es": (
                    f"ret_63d actual = {_pct_opt(r63)} -> veredicto {verdict_code} (sin tilt sectorial directo)."
                ),
            }
        )

    formulas.append(
        {
            "name_es": "Distancia % de cada nivel al precio actual",
            "formula": "dist% = ((Nivel - P_t) / P_t) * 100",
            "calculation_es": (
                f"Suelo 1M: {_dist_str(sup_20, 'support')} | Suelo 3M: {_dist_str(sup_63, 'support')} | "
                f"Media 50d: {_dist_str(sma_50, 'fair')} | Media 6M: {_dist_str(sma_126, 'fair')} | "
                f"Techo 1M: {_dist_str(res_20, 'resistance')} | Máx 6M: {_dist_str(res_126, 'resistance')}."
            ),
        }
    )

    if tilts:
        tilts_txt = ", ".join(f"{sec} ({_SECTOR_ES.get(sec, sec)}): {val:+.2f}" for sec, val in tilts.items())
        strategy_impact_es = (
            f"tradable=False (nunca genera órdenes). Ajusta MacroOrderflowGammaStrategy vía sector_tilts: {tilts_txt}. "
            "compute_commodity_sector_tilts recorta la suma de materias primas a [-0.15, +0.15] y la estrategia "
            "recorta la mezcla macro+materias primas a [-0.25, +0.25]."
        )
    else:
        strategy_impact_es = (
            "tradable=False (nunca genera órdenes). Hoy no aporta delta en sector_tilts. "
            "Cuando se activa, compute_commodity_sector_tilts recorta a [-0.15, +0.15] y "
            "MacroOrderflowGammaStrategy recorta la suma macro+materias primas a [-0.25, +0.25]."
        )

    caveat_es = (
        f"Solo cierres diarios hasta {last_date} (sin velas intradía, sin volumen ni opciones). "
        "Referencia macro/FX no operable (tradable=False; 0% futuros ni ETFs en la cartera)."
    )

    return {
        "decision_rule_es": decision_rule_es,
        "support_resistance_es": support_resistance_es,
        "levels_summary": levels_summary,
        "formulas": formulas,
        "strategy_impact_es": strategy_impact_es,
        "caveat_es": caveat_es,
    }


def evaluate_commodity_signals(
    macro_panel: dict[str, pd.Series] | None,
    as_of_date: pd.Timestamp | str,
) -> dict[str, CommoditySignal]:
    """Compute strictly causal plain-Spanish signals for Gold, Copper, WTI Oil, and DXY."""
    panel = macro_panel if macro_panel else {}
    cutoff = _to_naive_ny_ts(as_of_date)

    sliced: dict[str, pd.Series] = {
        sym: _causal_slice(panel.get(sym), cutoff)
        for sym in COMMODITY_SYMBOLS
    }
    cu_au_detail = _copper_gold_detail(sliced["HG=F"], sliced["GC=F"])
    cu_au_trend = cu_au_detail[0]

    results: dict[str, CommoditySignal] = {}
    for sym in COMMODITY_SYMBOLS:
        meta = _COMMODITY_META[sym]
        s = sliced[sym]
        if s.empty:
            results[sym] = CommoditySignal(
                symbol=sym,
                name_es=meta["name_es"],
                role_es=meta["role_es"],
                tradable=False,
                available=False,
                date=None,
                price=None,
                ret_5d=None,
                ret_21d=None,
                ret_63d=None,
                trend_126d=None,
                dist_high_126d=None,
                verdict_code="UNAVAILABLE",
                verdict_es="Sin datos en caché",
                tone="muted",
                plain_explanation_es=(
                    f"Todavía no hay historial local en caché para {meta['name_es']} ({sym}). "
                    "Cuando el daemon actualice los datos diarios aparecerá aquí automáticamente."
                ),
                strategy_effect_es="Sin efecto en la estrategia mientras falte la serie.",
                sector_tilts={},
                sparkline=[],
                chart_levels=_empty_commodity_chart_levels(),
                chart_lines=[],
                copy_text_es="",
                math_breakdown=_empty_commodity_math_breakdown(sym, meta["name_es"]),
            )
            continue

        last_date = pd.Timestamp(s.index.max()).strftime("%Y-%m-%d")
        price = float(s.iloc[-1])
        ret_5d_detail = _lookback_return_detail(s, 5)
        ret_21d_detail = _lookback_return_detail(s, 21)
        ret_63d_detail = _lookback_return_detail(s, 63)
        ret_5d = ret_5d_detail[0]
        ret_21d = ret_21d_detail[0]
        ret_63d = ret_63d_detail[0]
        trend_126d = float(_trailing_mean_trend(s, window=126))
        dist_high_126d = _dist_from_high(s, window=126)
        sparkline = [round(float(v), 4) for v in s.iloc[-60:].tolist() if math.isfinite(float(v))]

        r21 = ret_21d if ret_21d is not None else 0.0
        r63 = ret_63d if ret_63d is not None else 0.0
        tilts: dict[str, float] = {}

        if sym == "GC=F":
            gold_defensive_trigger = (
                ret_63d is not None
                and cu_au_trend is not None
                and ret_63d > 0.05
                and cu_au_trend < -0.02
            )
            if gold_defensive_trigger:
                tilts = {
                    "Utilities & Materials": 0.08,
                    "Healthcare": 0.05,
                    "Consumer Staples": 0.05,
                    "Consumer Discretionary": -0.05,
                }
                verdict_code = "BULLISH_STRONG"
                verdict_es = "Refugio muy demandado"
                tone = "amber"
                plain_es = (
                    f"El oro sube {r63 * 100:+.1f}% en 3 meses y le gana terreno al cobre "
                    f"(ratio cobre/oro {cu_au_trend * 100:+.1f}% vs su media de 6 meses). "
                    "Los inversores están buscando protección en activos más defensivos."
                )
            elif r63 > 0.05 and trend_126d > 0.02:
                verdict_code = "BULLISH"
                verdict_es = "Tendencia alcista sana"
                tone = "green"
                plain_es = (
                    f"El oro avanza {r63 * 100:+.1f}% en 3 meses y cotiza por encima de su media de medio año. "
                    "Muestra apetito por cobertura sin señalar pánico industrial."
                )
            elif r63 < -0.05 and trend_126d < -0.02:
                verdict_code = "BEARISH"
                verdict_es = "Perdiendo fuerza"
                tone = "red"
                plain_es = (
                    f"El oro retrocede {r63 * 100:+.1f}% en 3 meses y se mueve por debajo de su media. "
                    "El mercado está vendiendo refugio y prefiriendo activos más cíclicos o renta fija."
                )
            elif r21 < -0.03:
                verdict_code = "CAUTION"
                verdict_es = "Respiro reciente"
                tone = "amber"
                plain_es = (
                    f"El oro cede {r21 * 100:+.1f}% en el último mes aunque sin romper del todo su tendencia. "
                    "Conviene vigilar si es una toma de beneficios normal."
                )
            else:
                verdict_code = "NEUTRAL"
                verdict_es = "Tranquilo / Lateral"
                tone = "teal"
                plain_es = (
                    "El oro se mueve en rango estable sin dar una señal extrema de miedo ni de euforia."
                )
            effect_es = _format_tilt_summary_es(tilts)

        elif sym == "CL=F":
            if ret_63d is not None and ret_63d > 0.08:
                tilts = {"Energy": 0.08}
                verdict_code = "BULLISH_STRONG"
                verdict_es = "Petróleo fuerte al alza"
                tone = "green"
                plain_es = (
                    f"El petróleo WTI sube {r63 * 100:+.1f}% en 3 meses. "
                    "Beneficia los ingresos de las petroleras, pero si se pasa de rosca puede reavivar la inflación."
                )
            elif ret_63d is not None and ret_63d < -0.10:
                tilts = {"Energy": -0.06}
                verdict_code = "BEARISH"
                verdict_es = "Petróleo débil a la baja"
                tone = "red"
                plain_es = (
                    f"El petróleo WTI cae {r63 * 100:+.1f}% en 3 meses. "
                    "Alivia costes para empresas y consumidores, pero enfría al sector energético."
                )
            elif r63 > 0.03:
                verdict_code = "BULLISH"
                verdict_es = "Firme al alza"
                tone = "teal"
                plain_es = (
                    f"El petróleo mantiene tono firme ({r63 * 100:+.1f}% en 3 meses) sin disparar alertas de costes."
                )
            elif r63 < -0.04:
                verdict_code = "CAUTION"
                verdict_es = "Presión bajista moderada"
                tone = "amber"
                plain_es = (
                    f"El crudo retrocede {r63 * 100:+.1f}% en 3 meses, señal de demanda algo más fría o mayor oferta."
                )
            else:
                verdict_code = "NEUTRAL"
                verdict_es = "Rango estable"
                tone = "teal"
                plain_es = (
                    "El precio del petróleo está equilibrado y no mete presión extra ni en inflación ni en petroleras."
                )
            effect_es = _format_tilt_summary_es(tilts)

        elif sym == "HG=F":
            copper_expansion_trigger = (
                ret_63d is not None
                and cu_au_trend is not None
                and ret_63d > 0.04
                and cu_au_trend > 0.04
            )
            if copper_expansion_trigger:
                tilts = {"Industrials": 0.06, "Technology": 0.05}
                verdict_code = "BULLISH_STRONG"
                verdict_es = "Fábricas acelerando"
                tone = "green"
                plain_es = (
                    f"El cobre sube {r63 * 100:+.1f}% en 3 meses y supera con claridad al oro "
                    f"(ratio cobre/oro {cu_au_trend * 100:+.1f}%). Suele acompañar fases de crecimiento económico real."
                )
            elif r63 > 0.04 and trend_126d > 0.0:
                verdict_code = "BULLISH"
                verdict_es = "Tono constructivo"
                tone = "green"
                plain_es = (
                    f"El cobre avanza {r63 * 100:+.1f}% en 3 meses. Es una buena señal para la actividad industrial, "
                    "aunque aún sin activar el impulso extra frente al oro."
                )
            elif r63 < -0.06:
                verdict_code = "BEARISH"
                verdict_es = "Enfriamiento industrial"
                tone = "red"
                plain_es = (
                    f"El cobre cae {r63 * 100:+.1f}% en 3 meses. Cuando el metal industrial se frena, "
                    "el mercado suele descontar menor ritmo económico."
                )
            elif r21 < -0.03:
                verdict_code = "CAUTION"
                verdict_es = "Pausa en industrial"
                tone = "amber"
                plain_es = (
                    f"El cobre retrocede {r21 * 100:+.1f}% en el último mes; toca vigilar si pierde tracción la economía cíclica."
                )
            else:
                verdict_code = "NEUTRAL"
                verdict_es = "Actividad estable"
                tone = "teal"
                plain_es = (
                    "El cobre se mueve sin sobresaltos: ni aceleración fuerte ni frenazo preocupante."
                )
            effect_es = _format_tilt_summary_es(tilts)

        else:  # DX-Y.NYB
            if r63 > 0.04:
                verdict_code = "CAUTION"
                verdict_es = "Dólar fuerte (freno)"
                tone = "amber"
                plain_es = (
                    f"El dólar sube {r63 * 100:+.1f}% en 3 meses. Un dólar caro suele presionar al oro, "
                    "a las materias primas y a las multinacionales americanas que venden fuera de EE. UU."
                )
                effect_es = (
                    "Señal informativa de viento en contra para oro y exportadoras "
                    "(el ajuste global del dólar ya lo lee el régimen macro)."
                )
            elif r63 < -0.04:
                verdict_code = "BULLISH"
                verdict_es = "Dólar débil (viento a favor)"
                tone = "green"
                plain_es = (
                    f"El dólar baja {r63 * 100:+.1f}% en 3 meses. Suele dar oxígeno al oro, "
                    "a las materias primas y a las empresas de EE. UU. con ventas globales."
                )
                effect_es = (
                    "Señal informativa de viento a favor para oro y activos de riesgo "
                    "(no genera órdenes ni pesos sectoriales directos)."
                )
            else:
                verdict_code = "NEUTRAL"
                verdict_es = "Dólar equilibrado"
                tone = "teal"
                plain_es = (
                    "El índice dólar está estable, sin añadir presión adicional ni a las materias primas ni a las tecnológicas."
                )
                effect_es = "Sin presión destacada; solo referencia informativa."

        chart_levels, chart_lines, copy_text_es = _build_commodity_chart_package(
            sym,
            meta["name_es"],
            meta["unit_es"],
            verdict_es,
            last_date,
            s,
            price,
        )
        math_breakdown = _build_commodity_math_breakdown(
            symbol=sym,
            name_es=meta["name_es"],
            unit_es=meta["unit_es"],
            verdict_code=verdict_code,
            verdict_es=verdict_es,
            last_date=last_date,
            s=s,
            price=price,
            ret_5d_detail=ret_5d_detail,
            ret_21d_detail=ret_21d_detail,
            ret_63d_detail=ret_63d_detail,
            trend_126d=trend_126d,
            dist_high_126d=dist_high_126d,
            cu_au_detail=cu_au_detail,
            chart_levels=chart_levels,
            tilts=tilts,
        )

        results[sym] = CommoditySignal(
            symbol=sym,
            name_es=meta["name_es"],
            role_es=meta["role_es"],
            tradable=False,
            available=True,
            date=last_date,
            price=round(price, 4),
            ret_5d=round(ret_5d, 6) if ret_5d is not None else None,
            ret_21d=round(ret_21d, 6) if ret_21d is not None else None,
            ret_63d=round(ret_63d, 6) if ret_63d is not None else None,
            trend_126d=round(trend_126d, 6),
            dist_high_126d=round(dist_high_126d, 6) if dist_high_126d is not None else None,
            verdict_code=verdict_code,
            verdict_es=verdict_es,
            tone=tone,
            plain_explanation_es=plain_es,
            strategy_effect_es=effect_es,
            sector_tilts=tilts,
            sparkline=sparkline,
            chart_levels=chart_levels,
            chart_lines=chart_lines,
            copy_text_es=copy_text_es,
            math_breakdown=math_breakdown,
        )

    return results


def compute_commodity_sector_tilts(
    macro_panel: dict[str, pd.Series] | None,
    as_of_date: pd.Timestamp | str,
) -> dict[str, float]:
    """Aggregate strictly causal commodity sector tilts clipped to [-0.15, +0.15].

    Never calls evaluate_macro_regime so callers reusing a cached MacroSnapshot stay safe.
    """
    if not macro_panel:
        return {}

    signals = evaluate_commodity_signals(macro_panel, as_of_date)
    totals: dict[str, float] = {}
    for sig in signals.values():
        for sec, delta in sig.sector_tilts.items():
            totals[sec] = totals.get(sec, 0.0) + float(delta)

    return {
        sec: round(float(np.clip(val, -0.15, 0.15)), 6)
        for sec, val in sorted(totals.items())
        if abs(val) > 1e-12
    }


def load_cached_macro_panel_readonly(
    cache_db_path: Path,
    max_rows_per_symbol: int = 300,
) -> dict[str, pd.Series]:
    """Read-only loader for cached macro_daily series; never creates DB or hits network."""
    db_path = Path(cache_db_path)
    if not db_path.is_file():
        return {}

    limit = max(1, int(max_rows_per_symbol))
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn: sqlite3.Connection | None = None
    panel: dict[str, pd.Series] = {}
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        for sym in READONLY_CACHE_MACRO_SYMBOLS:
            try:
                rows = conn.execute(
                    """
                    SELECT date, close
                    FROM macro_daily
                    WHERE symbol = ?
                    ORDER BY date DESC
                    LIMIT ?
                    """,
                    (sym, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return {}
            if not rows:
                continue
            rows.reverse()
            dates = pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows]), name="date")
            vals = pd.to_numeric([r[1] for r in rows], errors="coerce").astype(float)
            s = pd.Series(vals, index=dates, name=sym, dtype=float)
            s = s[np.isfinite(s.to_numpy(dtype=float))]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if not s.empty:
                panel[sym] = s
    except sqlite3.Error:
        return {}
    finally:
        if conn is not None:
            conn.close()
    return panel


def _resolve_as_of_date(
    cached_panel: dict[str, pd.Series],
    intel_macro: dict[str, Any] | None,
) -> str:
    dates: list[str] = []
    for s in cached_panel.values():
        if s is not None and not s.empty:
            dates.append(pd.Timestamp(s.index.max()).strftime("%Y-%m-%d"))
    if dates:
        return max(dates)
    if isinstance(intel_macro, dict) and intel_macro.get("date"):
        return str(intel_macro["date"])[:10]
    return str(last_trading_day())


def _build_market_climate(
    intel_macro: dict[str, Any] | None,
    cached_panel: dict[str, pd.Series],
    as_of_date: str,
) -> dict[str, Any]:
    macro: dict[str, Any] | None = None
    source = "unavailable"
    if isinstance(intel_macro, dict) and intel_macro.get("regime"):
        macro = intel_macro
        source = "quant_intel"
    elif cached_panel:
        snap = evaluate_macro_regime(cached_panel, as_of_date)
        macro = asdict(snap)
        source = "cache_macro_daily"

    if macro is None:
        return {
            "available": False,
            "source": "unavailable",
            "date": None,
            "regime": "UNKNOWN",
            "headline_es": "Sin lectura de clima de mercado todavía",
            "tone": "muted",
            "exposure_pct": 100,
            "explanation_es": (
                "Todavía no hay archivo quant_intel.json ni datos macro en caché local. "
                "Cuando el bot actualice la sesión verás aquí si el mercado está tranquilo o nervioso."
            ),
            "fear_label_es": "Sin datos",
            "rates_label_es": "Sin datos",
            "dollar_label_es": "Sin datos",
        }

    regime = str(macro.get("regime") or "EXPANSION_RISK_ON")
    vix = _safe_float(macro.get("vix"))
    tnx = _safe_float(macro.get("tnx_10y"))
    tnx_chg = _safe_float(macro.get("tnx_change_63d_bps"))
    dxy_trend = _safe_float(macro.get("dxy_trend_126d"))
    budget = _safe_float(macro.get("risk_budget_mult"))
    exposure_pct = int(round(max(0.0, min(1.0, budget if budget is not None else 1.0)) * 100))

    if regime == "CRISIS_RISK_OFF":
        headline = "Tormenta — Modo defensivo"
        tone = "red"
        lead = "Hay bastante nerviosismo en bolsa y el bot prefiere proteger capital reduciendo riesgo."
    elif regime == "RATE_SHOCK":
        headline = "Viento en contra — Tipos subiendo rápido"
        tone = "amber"
        lead = "Los intereses a largo plazo han subido deprisa y eso suele frenar a las tecnológicas caras."
    elif regime == "LATE_CYCLE_CAUTION":
        headline = "Nublado — Conviene ir con cautela"
        tone = "amber"
        lead = "Hay señales mixtas: más tensión en volatilidad, cobre flojo frente al oro y dólar fuerte."
    else:
        headline = "Despejado — Entorno favorable"
        tone = "green"
        lead = "El miedo en el mercado está controlado y los tipos no están dando sustos."

    if vix is None:
        fear_lbl = "Sin lectura"
    elif vix >= 30:
        fear_lbl = f"Miedo alto (VIX {vix:.1f})"
    elif vix >= 21:
        fear_lbl = f"Algo nervioso (VIX {vix:.1f})"
    else:
        fear_lbl = f"Calma (VIX {vix:.1f})"

    if tnx is None:
        rates_lbl = "Sin lectura"
    elif tnx_chg is not None and tnx_chg >= 50:
        rates_lbl = f"Subiendo rápido ({tnx:.2f}%, {tnx_chg:+.0f} pb)"
    elif tnx_chg is not None and tnx_chg <= -40:
        rates_lbl = f"Bajando ({tnx:.2f}%, {tnx_chg:+.0f} pb)"
    else:
        rates_lbl = f"Estables ({tnx:.2f}%)"

    if dxy_trend is None:
        dollar_lbl = "Sin lectura"
    elif dxy_trend > 0.03:
        dollar_lbl = "Dólar fuerte (freno)"
    elif dxy_trend < -0.03:
        dollar_lbl = "Dólar flojo (ayuda)"
    else:
        dollar_lbl = "Dólar neutral"

    detail = (
        f"Miedo: {fear_lbl}. Tipos 10 años: {rates_lbl}. Divisa: {dollar_lbl}. "
        f"Exposición sugerida por el bot: {exposure_pct}%."
    )
    return {
        "available": True,
        "source": source,
        "date": str(macro.get("date") or as_of_date)[:10],
        "regime": regime,
        "headline_es": headline,
        "tone": tone,
        "exposure_pct": exposure_pct,
        "explanation_es": f"{lead} {detail}",
        "fear_label_es": fear_lbl,
        "rates_label_es": rates_lbl,
        "dollar_label_es": dollar_lbl,
    }


def _build_stock_holdings_and_alerts(
    paper_data: dict[str, Any],
    arena_data: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    held_by: dict[str, list[str]] = {}

    def _add(sym_raw: Any, label: str) -> None:
        sym = str(sym_raw or "").strip().upper()
        if not sym:
            return
        bucket = held_by.setdefault(sym, [])
        if label not in bucket:
            bucket.append(label)

    for pos in paper_data.get("positions") or []:
        if isinstance(pos, dict):
            _add(pos.get("symbol"), "Hybrid Alpha (paper)")

    for row in arena_data.get("leaderboard") or []:
        if not isinstance(row, dict):
            continue
        label = str(row.get("short_name") or row.get("strategy_id") or "Arena")
        for pos in row.get("positions") or []:
            if isinstance(pos, dict):
                _add(pos.get("symbol"), label)

    alerts_by_sym: dict[str, dict[str, Any]] = {}
    for alert in paper_data.get("news_alerts") or []:
        if not isinstance(alert, dict):
            continue
        sym = str(alert.get("symbol") or "").strip().upper()
        if not sym:
            continue
        existing = alerts_by_sym.get(sym)
        if existing is None:
            alerts_by_sym[sym] = {
                "red_flag": bool(alert.get("red_flag")),
                "headline": str(alert.get("headline") or "").strip(),
            }
        elif alert.get("red_flag") and not existing["red_flag"]:
            existing["red_flag"] = True
            if alert.get("headline"):
                existing["headline"] = str(alert.get("headline")).strip()

    return held_by, alerts_by_sym


def _build_stock_math_breakdown(
    sym: str,
    verdict_code: str,
    verdict_es: str,
    combined_signal: str,
    score_val: float,
    confidence_pct: int,
    spot: float | None,
    structure: dict[str, Any],
    orderflow: dict[str, Any],
    gamma: dict[str, Any],
    gamma_available: bool,
    gamma_regime: str,
    call_wall: float | None,
    put_wall: float | None,
    gamma_flip: float | None,
    news_red_flag: bool,
    held_by_strategies: list[str],
) -> dict[str, Any]:
    support = _safe_float(structure.get("nearest_support"))
    resistance = _safe_float(structure.get("nearest_resistance"))
    pivot_pp = _safe_float(structure.get("pivot_pp"))
    r1 = _safe_float(structure.get("r1"))
    r2 = _safe_float(structure.get("r2"))
    s1 = _safe_float(structure.get("s1"))
    s2 = _safe_float(structure.get("s2"))
    cam_h3 = _safe_float(structure.get("cam_h3"))
    cam_h4 = _safe_float(structure.get("cam_h4"))
    cam_l3 = _safe_float(structure.get("cam_l3"))
    cam_l4 = _safe_float(structure.get("cam_l4"))
    vpoc = _safe_float(structure.get("vpoc"))
    vah = _safe_float(structure.get("vah"))
    val = _safe_float(structure.get("val"))
    dist_sup_atr = _safe_float(structure.get("dist_to_support_atr"))
    dist_res_atr = _safe_float(structure.get("dist_to_resistance_atr"))
    conf_sup = structure.get("confluence_support")
    conf_res = structure.get("confluence_resistance")
    rr = _safe_float(structure.get("risk_reward_ratio"))
    struct_sig = str(structure.get("structure_signal") or "NEUTRAL").upper()
    struct_score = _safe_float(structure.get("structure_score"))

    ofi_20 = _safe_float(orderflow.get("ofi_20"))
    ofi_63 = _safe_float(orderflow.get("ofi_63"))
    vpin_20 = _safe_float(orderflow.get("vpin_20"))
    rvol_5_60 = _safe_float(orderflow.get("rvol_5_60"))
    absorption = bool(orderflow.get("absorption_detected"))
    vwap_5d = _safe_float(orderflow.get("vwap_5d"))
    dist_vwap = _safe_float(orderflow.get("dist_to_vwap_pct"))
    cvd_ratio = _safe_float(orderflow.get("intraday_cvd_ratio"))
    of_score = _safe_float(orderflow.get("orderflow_score"))
    of_label = str(orderflow.get("orderflow_label") or "NEUTRAL").upper()

    net_gex_usd = _safe_float(gamma.get("net_gex_usd"))
    cp_oi_ratio = _safe_float(gamma.get("call_put_oi_ratio"))
    exp_used = gamma.get("expirations_used")
    gamma_source = str(gamma.get("source") or "unavailable")

    def _num(v: float | None, dec: int = 2, signed: bool = False) -> str:
        if v is None:
            return "n/d"
        fmt = f"+.{dec}f" if signed else f".{dec}f"
        return format(v, fmt)

    def _dist_str(lvl: float | None, kind: str) -> str:
        if kind == "spot":
            return "hoy"
        d = _dist_pct_points(lvl, spot)
        return f"{d:+.2f}%" if d is not None else "—"

    # 1. Exact decision rule branch + confidence formula
    if news_red_flag or struct_sig == "BELOW_SUPPORT":
        trigger_parts: list[str] = []
        if news_red_flag:
            trigger_parts.append("news_red_flag=True")
        if struct_sig == "BELOW_SUPPORT":
            trigger_parts.append("structure_signal=='BELOW_SUPPORT'")
        rule_fired = (
            f"Disparado AVOID ({verdict_es}): " + " O ".join(trigger_parts) + "."
        )
    elif combined_signal in ("PINNED_AT_CALL_WALL", "NEAR_RESISTANCE") or struct_sig == "NEAR_RESISTANCE":
        rule_fired = (
            f"Disparado CAUTION ({verdict_es}): combined_signal={combined_signal} "
            f"o structure_signal={struct_sig} en {{'PINNED_AT_CALL_WALL', 'NEAR_RESISTANCE'}}."
        )
    elif combined_signal in ("GAMMA_BREAKOUT", "BREAKOUT", "PUT_WALL_SUPPORT") and score_val >= 0.20:
        rule_fired = (
            f"Disparado BUY_SETUP ({verdict_es}): combined_signal={combined_signal} "
            f"y combined_score={score_val:+.4f} >= +0.20."
        )
    elif combined_signal in ("GAMMA_BREAKOUT", "BREAKOUT", "SUPPORT_BOUNCE", "PUT_WALL_SUPPORT") or score_val >= 0.15:
        rule_fired = (
            f"Disparado WATCH_BULLISH ({verdict_es}): combined_signal={combined_signal} "
            f"(umbral BUY_SETUP requiere >= +0.20) o combined_score={score_val:+.4f} >= +0.15."
        )
    elif score_val <= -0.25 or of_label == "DISTRIBUCION_FUERTE":
        rule_fired = (
            f"Disparado AVOID ({verdict_es}): combined_score={score_val:+.4f} <= -0.25 "
            f"o orderflow_label={of_label}."
        )
    elif score_val <= -0.10 or of_label == "DISTRIBUCION":
        rule_fired = (
            f"Disparado CAUTION ({verdict_es}): combined_score={score_val:+.4f} <= -0.10 "
            f"o orderflow_label={of_label}."
        )
    else:
        rule_fired = (
            f"Disparado HOLD_NEUTRAL ({verdict_es}): combined_score={score_val:+.4f} "
            f"en (-0.10, +0.15), combined_signal={combined_signal}, flow={of_label}."
        )

    ofi_confirms = ofi_20 is not None and ((score_val >= 0 and ofi_20 > 0.03) or (score_val < 0 and ofi_20 < -0.03))
    conf_base = 42.0 + abs(score_val) * 58.0
    conf_terms = [f"42 + 58·|{score_val:.4f}| = {conf_base:.1f}"]
    if gamma_available:
        conf_terms.append("+8 (gamma disponible)")
    if ofi_confirms:
        conf_terms.append(f"+7 (OFI_20={ofi_20:+.3f} confirma signo)")
    if news_red_flag:
        conf_terms.append("mínimo 78.0 (alerta roja RSS)")
    decision_rule_es = (
        f"{rule_fired} Confianza = clip(42 + 58·|score| [+8 si gamma] [+7 si OFI confirma]"
        f"{' [max(., 78) si alerta RSS]' if news_red_flag else ''}, 20, 95): "
        f"{' '.join(conf_terms)} -> {confidence_pct}%."
    )

    # 2. Support / resistance summary
    sup_dist_s = _dist_str(support, "support")
    res_dist_s = _dist_str(resistance, "resistance")
    atr_bits: list[str] = []
    if dist_sup_atr is not None:
        atr_bits.append(f"suelo a {dist_sup_atr:.2f} ATR_20")
    if dist_res_atr is not None:
        atr_bits.append(f"techo a {dist_res_atr:.2f} ATR_20")
    conf_bits: list[str] = []
    if conf_sup is not None:
        conf_bits.append(f"confluencia suelo={int(conf_sup)}")
    if conf_res is not None:
        conf_bits.append(f"confluencia techo={int(conf_res)}")
    extra_sr = ", ".join(atr_bits + conf_bits)
    support_resistance_es = (
        f"Suelo cercano: {_fmt_price_es(support)} ({sup_dist_s}) · "
        f"Techo cercano: {_fmt_price_es(resistance)} ({res_dist_s}) · "
        f"R:R = {_num(rr, 2)}x. "
        + (f"{extra_sr}. " if extra_sr else "")
        + "Selección: max de candidatos < 0.999·spot y min de candidatos > 1.001·spot "
        "entre pivotes clásicos (21d), Camarilla, VPOC/VAH/VAL (126d) y swings ±5 velas agrupados ±1.5%."
    )

    # 3. Ordered levels summary
    raw_levels: list[tuple[float | None, str, str, str]] = [
        (r2, "Techo 2 (R2)", "resistance", "PP + (H - L) sobre últimas 21 sesiones previas (df[-22:-1])"),
        (r1, "Techo 1 (R1)", "resistance", "2·PP - L sobre últimas 21 sesiones previas (df[-22:-1])"),
        (cam_h4, "Camarilla H4", "resistance", "C + (H - L)·1.1/2 (rango 21 sesiones previas)"),
        (cam_h3, "Camarilla H3", "resistance", "C + (H - L)·1.1/4 (rango 21 sesiones previas)"),
        (call_wall if gamma_available else None, "Muro Call (Call Wall)", "resistance", "Strike >= 0.99·spot con mayor Call GEX positivo"),
        (vah, "VAH (Área de Valor alta)", "resistance", "Borde superior del 70% de dólar-volumen (126d, 28 bins)"),
        (resistance, "Techo más cercano", "resistance", "min(candidatos > 1.001·spot)"),
        (spot, "PRECIO HOY", "spot", "Último cierre spot del snapshot de microestructura"),
        (vwap_5d, "VWAP 5d (intradía 5m)", "fair", "Σ(typical_px·Vol) / Σ(Vol) en barras 5m"),
        (vpoc, "VPOC (Precio justo vol.)", "fair", "Punto medio del bin con mayor dólar-volumen (126d, 28 bins)"),
        (pivot_pp, "Pivote central (PP)", "fair", "(H + L + C) / 3 sobre últimas 21 sesiones previas"),
        (gamma_flip if gamma_available else None, "Gamma Flip", "fair", "Cruce de GEX neto = 0 (malla BSM [0.80·S, 1.20·S], 35 pts)"),
        (val, "VAL (Área de Valor baja)", "support", "Borde inferior del 70% de dólar-volumen (126d, 28 bins)"),
        (support, "Suelo más cercano", "support", "max(candidatos < 0.999·spot)"),
        (put_wall if gamma_available else None, "Muro Put (Put Wall)", "support", "Strike <= 1.01·spot con mayor |Put GEX|"),
        (cam_l3, "Camarilla L3", "support", "C - (H - L)·1.1/4 (rango 21 sesiones previas)"),
        (cam_l4, "Camarilla L4", "support", "C - (H - L)·1.1/2 (rango 21 sesiones previas)"),
        (s1, "Suelo 1 (S1)", "support", "2·PP - H sobre últimas 21 sesiones previas (df[-22:-1])"),
        (s2, "Suelo 2 (S2)", "support", "PP - (H - L) sobre últimas 21 sesiones previas (df[-22:-1])"),
    ]
    raw_levels.sort(key=lambda t: (-(t[0] if t[0] is not None else -1e30), _LINE_KIND_ORDER.get(t[2], 9), t[1]))
    levels_summary = [
        {
            "label_es": lbl,
            "kind": kind,
            "price_str": _fmt_price_es(lvl),
            "dist_str": _dist_str(lvl, kind),
            "method_es": method,
        }
        for lvl, lbl, kind, method in raw_levels
        if lvl is not None
    ]

    # 4. Exact formulas plugged with real numbers
    cam_extra = (
        f" | H4={_fmt_price_es(cam_h4)}, L4={_fmt_price_es(cam_l4)}"
        if (cam_h4 is not None or cam_l4 is not None)
        else ""
    )
    formulas: list[dict[str, str]] = [
        {
            "name_es": "Pivotes clásicos (21 sesiones previas) y Camarilla",
            "formula": "PP = (H+L+C)/3 ; R1 = 2·PP - L ; R2 = PP + (H - L) ; S1 = 2·PP - H ; S2 = PP - (H - L) ; H3/L3 = C ± (H - L)·1.1/4",
            "calculation_es": (
                f"PP={_fmt_price_es(pivot_pp)} | R1={_fmt_price_es(r1)}, R2={_fmt_price_es(r2)} | "
                f"S1={_fmt_price_es(s1)}, S2={_fmt_price_es(s2)} | "
                f"H3={_fmt_price_es(cam_h3)}, L3={_fmt_price_es(cam_l3)}{cam_extra} "
                "(calculados en df[-22:-1])."
            ),
        },
        {
            "name_es": "Volume Profile (126d, 28 bins), swings y R:R",
            "formula": "VA 70% [VAL, VAH] desde VPOC (pesos = close×vol) ; swings ±5 velas (±1.5%) ; R:R = (Techo - Precio) / max(1e-4, Precio - Suelo)",
            "calculation_es": (
                f"VPOC={_fmt_price_es(vpoc)}, VAL={_fmt_price_es(val)}, VAH={_fmt_price_es(vah)} | "
                f"Suelo={_fmt_price_es(support)} (ATR={_num(dist_sup_atr, 2)}, conf={conf_sup if conf_sup is not None else 'n/d'}), "
                f"Techo={_fmt_price_es(resistance)} (ATR={_num(dist_res_atr, 2)}, conf={conf_res if conf_res is not None else 'n/d'}) | "
                f"Precio={_fmt_price_es(spot)} -> R:R={_num(rr, 2)}x."
            ),
        },
        {
            "name_es": "Orderflow (CLV, OFI, VPIN, RVOL y absorción)",
            "formula": "CLV = ((C-L)-(H-C))/(H-L) ; OFI_N = Σ(CLV·Vol)/Σ(Vol) ; VPIN_20 = Σ|BuyVol-SellVol|/Σ(Vol) ; orderflow_score = clip(0.50·OFI_20 + 0.30·OFI_63 + 0.15·abs + 0.20·CVD + clip(3·ΔVWAP, -0.15, 0.15), -1, 1)",
            "calculation_es": (
                f"OFI_20={_num(ofi_20, 3, True)}, OFI_63={_num(ofi_63, 3, True)}, "
                f"VPIN_20={_num(vpin_20, 3)}, RVOL 5/60={_num(rvol_5_60, 2)}x, "
                f"absorción={'Sí' if absorption else 'No'} (regla: RVOL>1.3, rango<0.85·ATR_20, CLV>0.2), "
                f"VWAP_5d={_fmt_price_es(vwap_5d)} (ΔVWAP={_num(dist_vwap * 100.0 if dist_vwap is not None else None, 2, True)}%), "
                f"CVD={_num(cvd_ratio, 3, True)} -> orderflow_score={_num(of_score, 3, True)} ({of_label})."
            ),
        },
    ]

    if gamma_available:
        gex_m_str = f"{net_gex_usd / 1e6:+.2f}M USD" if net_gex_usd is not None else "n/d"
        formulas.append(
            {
                "name_es": "Opciones Gamma (Black-Scholes-Merton GEX)",
                "formula": "GEX_strike = ± Gamma_BS · OI · 100 · S^2 · 0.01 (+Call / -Put)",
                "calculation_es": (
                    f"source={gamma_source} | net_gex={gex_m_str} ({gamma_regime or 'n/d'}) | "
                    f"Call Wall={_fmt_price_es(call_wall)}, Put Wall={_fmt_price_es(put_wall)}, "
                    f"Gamma Flip={_fmt_price_es(gamma_flip)} | ratio OI C/P={_num(cp_oi_ratio, 2)} | "
                    f"expiraciones usadas={exp_used if exp_used is not None else 'n/d'}."
                ),
            }
        )
        gamma_comp_est = 0.25 if gamma_regime == "POSITIVE_GAMMA" else -0.15
        if combined_signal == "GAMMA_BREAKOUT":
            gamma_comp_est = 0.35
        elif combined_signal == "PUT_WALL_SUPPORT":
            gamma_comp_est = 0.40
        elif combined_signal == "PINNED_AT_CALL_WALL":
            gamma_comp_est = -0.15
        if cp_oi_ratio is not None:
            if cp_oi_ratio > 1.2:
                gamma_comp_est += 0.10
            elif cp_oi_ratio < 0.8:
                gamma_comp_est -= 0.10
        gamma_comp_est = max(-1.0, min(1.0, gamma_comp_est))
        formulas.append(
            {
                "name_es": "Score combinado del radar (con gamma)",
                "formula": "combined_score = clip(0.45·structure_score + 0.35·orderflow_score + 0.20·gamma_comp, -1, 1)",
                "calculation_es": (
                    f"structure_score={_num(struct_score, 3, True)} ({struct_sig}), "
                    f"orderflow_score={_num(of_score, 3, True)}, "
                    f"gamma_comp={gamma_comp_est:+.2f} -> "
                    f"combined_score={score_val:+.4f} ({combined_signal})."
                ),
            }
        )
    else:
        formulas.append(
            {
                "name_es": "Opciones Gamma (Black-Scholes-Merton GEX)",
                "formula": "GEX_strike = ± Gamma_BS · OI · 100 · S^2 · 0.01 (+Call / -Put)",
                "calculation_es": (
                    "source=unavailable: el peso de gamma se desactiva y el score combinado "
                    "se reequilibra a 55% structure_score + 45% orderflow_score."
                ),
            }
        )
        formulas.append(
            {
                "name_es": "Score combinado del radar (sin gamma)",
                "formula": "combined_score = clip(0.55·structure_score + 0.45·orderflow_score, -1, 1)",
                "calculation_es": (
                    f"structure_score={_num(struct_score, 3, True)} ({struct_sig}), "
                    f"orderflow_score={_num(of_score, 3, True)} -> "
                    f"combined_score={score_val:+.4f} ({combined_signal})."
                ),
            }
        )

    # 5. Strategy impact
    if held_by_strategies:
        held_txt = f"En cartera actualmente: {', '.join(held_by_strategies)}."
    else:
        held_txt = "No está en cartera actualmente (paper/Arena)."
    red_flag_txt = (
        " ALERTA ROJA RSS ACTIVA: eligible_entry=False bloquea nuevas compras hasta limpiarse."
        if news_red_flag
        else " Sin bloqueo por alerta roja RSS."
    )
    strategy_impact_es = (
        f"{held_txt} Política: 100% acciones individuales US / 0% ETFs (solo paper trading). "
        "En MacroOrderflowGammaStrategy entra al ranking compuesto "
        "(0.40·mom_rank + 0.35·of_rank + 0.25·struct_rank + sector_tilt + gamma_adj + news_adj) "
        f"bajo el presupuesto macro risk_budget_mult.{red_flag_txt}"
    )

    # 6. Caveat
    if gamma_available:
        gamma_caveat = (
            "GEX y Gamma Flip usan aproximación Black-Scholes-Merton y suposición de signo de dealer "
            "(+Call / -Put) sobre OI cacheado; no observan inventario real de creadores de mercado."
        )
    else:
        gamma_caveat = (
            "Cadena de opciones ausente (source=unavailable); el diagnóstico no incluye muros ni régimen gamma."
        )
    caveat_es = (
        f"{gamma_caveat} Los pivotes, Volume Profile y flujo BVC dependen del caché diario OHLCV "
        "(y barras 5m si existen). Análisis educativo / simulación paper trading."
    )

    return {
        "decision_rule_es": decision_rule_es,
        "support_resistance_es": support_resistance_es,
        "levels_summary": levels_summary,
        "formulas": formulas,
        "strategy_impact_es": strategy_impact_es,
        "caveat_es": caveat_es,
    }


def _build_single_stock_call(
    symbol: str,
    snap: dict[str, Any],
    held_by_strategies: list[str],
    alert_info: dict[str, Any] | None,
) -> dict[str, Any]:
    sym = str(symbol).strip().upper()
    sector = str(SECTOR_MAP.get(sym) or snap.get("sector") or "Acción US")
    sector_es = _SECTOR_ES.get(sector, sector)

    combined_signal = str(snap.get("combined_signal") or "NEUTRAL").upper()
    combined_score = _safe_float(snap.get("combined_score"))
    score_val = combined_score if combined_score is not None else 0.0

    orderflow = snap.get("orderflow") if isinstance(snap.get("orderflow"), dict) else {}
    structure = snap.get("structure") if isinstance(snap.get("structure"), dict) else {}
    gamma = snap.get("gamma") if isinstance(snap.get("gamma"), dict) else {}

    spot = _safe_float(snap.get("spot"))
    if spot is None:
        spot = _safe_float(structure.get("spot"))
    support = _safe_float(structure.get("nearest_support"))
    resistance = _safe_float(structure.get("nearest_resistance"))
    pivot_pp = _safe_float(structure.get("pivot_pp"))
    s1 = _safe_float(structure.get("s1"))
    s2 = _safe_float(structure.get("s2"))
    r1 = _safe_float(structure.get("r1"))
    r2 = _safe_float(structure.get("r2"))
    vpoc = _safe_float(structure.get("vpoc"))
    val = _safe_float(structure.get("val"))
    vah = _safe_float(structure.get("vah"))
    vwap_5d = _safe_float(orderflow.get("vwap_5d"))
    rr = _safe_float(structure.get("risk_reward_ratio"))
    struct_sig = str(structure.get("structure_signal") or "NEUTRAL").upper()

    dist_support_pct = _dist_pct_points(support, spot)
    if dist_support_pct is None:
        raw_ds = _safe_float(structure.get("dist_to_support_pct"))
        if raw_ds is not None:
            dist_support_pct = round(-abs(raw_ds) * 100.0, 2)
    dist_resistance_pct = _dist_pct_points(resistance, spot)
    if dist_resistance_pct is None:
        raw_dr = _safe_float(structure.get("dist_to_resistance_pct"))
        if raw_dr is not None:
            dist_resistance_pct = round(abs(raw_dr) * 100.0, 2)

    ofi_20 = _safe_float(orderflow.get("ofi_20"))
    of_label = str(orderflow.get("orderflow_label") or "NEUTRAL").upper()
    absorption = bool(orderflow.get("absorption_detected"))

    _flow_map = {
        "ACUMULACION_FUERTE": "Entrando fuerte",
        "ACUMULACION": "Entrando",
        "NEUTRAL": "Equilibrado",
        "DISTRIBUCION": "Saliendo",
        "DISTRIBUCION_FUERTE": "Saliendo fuerte",
    }
    flow_plain_es = _flow_map.get(of_label, "Equilibrado")
    if absorption:
        flow_plain_es += " · Absorción"

    gamma_source = str(gamma.get("source") or "unavailable").lower()
    gamma_available = gamma_source != "unavailable" and gamma_source != ""
    gamma_regime = str(gamma.get("gamma_regime") or "").upper()
    call_wall = _safe_float(gamma.get("call_wall")) if gamma_available else None
    put_wall = _safe_float(gamma.get("put_wall")) if gamma_available else None
    gamma_flip = _safe_float(gamma.get("gamma_flip")) if gamma_available else None

    if not gamma_available:
        gamma_plain_es = "Sin opciones hoy"
    elif gamma_regime == "POSITIVE_GAMMA":
        gamma_plain_es = "Calma (amortigua)"
    elif gamma_regime == "NEGATIVE_GAMMA":
        gamma_plain_es = "Nervioso (bandazos)"
    else:
        gamma_plain_es = "Sin sesgo extremo"

    news_red_flag = bool(alert_info and alert_info.get("red_flag"))
    latest_headline = str(alert_info.get("headline") or "") if alert_info else ""

    # Determine plain-Spanish verdict
    if news_red_flag or struct_sig == "BELOW_SUPPORT":
        verdict_code = "AVOID"
        verdict_es = "Evitar — Riesgo alto"
        tone = "red"
    elif combined_signal in ("PINNED_AT_CALL_WALL", "NEAR_RESISTANCE") or struct_sig == "NEAR_RESISTANCE":
        verdict_code = "CAUTION"
        verdict_es = "Cautela — Cerca de techo"
        tone = "amber"
    elif combined_signal in ("GAMMA_BREAKOUT", "BREAKOUT", "PUT_WALL_SUPPORT") and score_val >= 0.20:
        verdict_code = "BUY_SETUP"
        verdict_es = "Oportunidad alcista"
        tone = "green"
    elif combined_signal in ("GAMMA_BREAKOUT", "BREAKOUT", "SUPPORT_BOUNCE", "PUT_WALL_SUPPORT") or score_val >= 0.15:
        verdict_code = "WATCH_BULLISH"
        verdict_es = "Buena pinta — Vigilar"
        tone = "teal"
    elif score_val <= -0.25 or of_label == "DISTRIBUCION_FUERTE":
        verdict_code = "AVOID"
        verdict_es = "Evitar — Presión vendedora"
        tone = "red"
    elif score_val <= -0.10 or of_label == "DISTRIBUCION":
        verdict_code = "CAUTION"
        verdict_es = "Cautela — Flujo débil"
        tone = "amber"
    else:
        verdict_code = "HOLD_NEUTRAL"
        verdict_es = "Neutral — Esperar"
        tone = "teal"

    # Confidence meter (0..100) based on signal strength & data completeness
    conf_raw = 42.0 + abs(score_val) * 58.0
    if gamma_available:
        conf_raw += 8.0
    if ofi_20 is not None and ((score_val >= 0 and ofi_20 > 0.03) or (score_val < 0 and ofi_20 < -0.03)):
        conf_raw += 7.0
    if news_red_flag:
        conf_raw = max(conf_raw, 78.0)
    confidence_pct = int(round(max(20.0, min(95.0, conf_raw))))
    if confidence_pct >= 72:
        confidence_label = "Alta"
    elif confidence_pct >= 50:
        confidence_label = "Media"
    else:
        confidence_label = "Baja"

    # Plain summary
    if verdict_code == "BUY_SETUP":
        summary_es = (
            f"{sym} ({sector_es}) muestra fuerza alcista con espacio razonable antes de su siguiente freno. "
            "Interesa seguirla para entradas escalonadas, siempre respetando el suelo de referencia."
        )
    elif verdict_code == "WATCH_BULLISH":
        summary_es = (
            f"{sym} ({sector_es}) tiene buena pinta técnica y flujo favorable, aunque conviene esperar confirmación "
            "antes de lanzarse."
        )
    elif verdict_code == "CAUTION":
        summary_es = (
            f"{sym} ({sector_es}) está cerca de un techo o con presión de ventas reciente. "
            "No es el mejor punto para perseguir el precio; mejor esperar un respiro o ruptura clara."
        )
    elif verdict_code == "AVOID":
        if news_red_flag:
            summary_es = (
                f"{sym} ({sector_es}) tiene una alerta roja en noticias recientes. "
                "El bot bloquea nuevas compras hasta que se aclare el riesgo."
            )
        else:
            summary_es = (
                f"{sym} ({sector_es}) presenta debilidad clara o ha perdido su suelo cercano. "
                "Mejor mantenerse al margen hasta que vuelva la demanda."
            )
    else:
        summary_es = (
            f"{sym} ({sector_es}) está en zona tranquila, sin ventaja clara ni hacia arriba ni hacia abajo. "
            "Toca esperar una señal más limpia."
        )

    # Plain bullets
    reasons: list[str] = []
    if of_label == "ACUMULACION_FUERTE":
        flow_txt = "Dinero entrando con claridad (compras constantes)."
    elif of_label == "ACUMULACION":
        flow_txt = "Más compradores que vendedores en las últimas semanas."
    elif of_label == "DISTRIBUCION_FUERTE":
        flow_txt = "Fuerte salida de dinero en las sesiones recientes."
    elif of_label == "DISTRIBUCION":
        flow_txt = "Algo más de ventas que compras en el corto plazo."
    else:
        flow_txt = "Balance equilibrado entre compradores y vendedores."
    if absorption:
        flow_txt += " Se nota absorción de ventas (interés en sostener el precio)."
    reasons.append(flow_txt)

    if support is not None and resistance is not None and spot is not None and spot > 0:
        d_sup = (spot - support) / spot * 100.0
        d_res = (resistance - spot) / spot * 100.0
        rr_part = f" Relación ganancia/riesgo aprox. {rr:.2f}x." if rr is not None else ""
        reasons.append(
            f"Suelo cercano a ${support:.2f} ({d_sup:+.1f}%) y techo en ${resistance:.2f} ({d_res:+.1f}%).{rr_part}"
        )
    elif rr is not None:
        reasons.append(f"Relación ganancia/riesgo estimada en {rr:.2f}x según sus niveles cercanos.")
    else:
        reasons.append("Niveles de suelo y techo aún sin suficiente detalle.")

    if gamma_available:
        if gamma_regime == "POSITIVE_GAMMA":
            reasons.append("Las opciones sugieren calma relativa (movimientos más contenidos cerca de sus imanes).")
        elif gamma_regime == "NEGATIVE_GAMMA":
            reasons.append("Las opciones sugieren nerviosismo (movimientos más bruscos si rompe niveles).")
        else:
            reasons.append("Lectura de opciones disponible sin sesgo extremo.")
    else:
        reasons.append("Sin lectura de opciones hoy; el análisis se apoya en precio, flujo y niveles.")

    # Honest 1-line caution
    if news_red_flag:
        caution_es = (
            f"Alerta en noticias RSS: {latest_headline[:110]}"
            if latest_headline
            else "Alerta roja activa en titulares RSS recientes."
        )
    elif call_wall is not None and spot is not None and spot > 0 and 0 <= (call_wall - spot) / spot <= 0.02:
        caution_es = f"Ojo: el techo de opciones (call wall) está muy cerca en ${call_wall:.2f}."
    elif verdict_code == "CAUTION":
        caution_es = "Riesgo de giro a la baja si no logra superar la zona de techo actual."
    elif not gamma_available:
        caution_es = "Hoy no hay datos de opciones (gamma) para esta acción."
    elif rr is not None and rr < 1.2:
        caution_es = "Margen justo hasta el techo: la recompensa potencial frente al riesgo es moderada."
    else:
        caution_es = "Incluso con buena señal, una noticia inesperada puede mover el precio con fuerza."

    levels_dict: dict[str, Any] = {
        "spot": round(spot, 4) if spot is not None else None,
        "support": round(support, 4) if support is not None else None,
        "resistance": round(resistance, 4) if resistance is not None else None,
        "pivot_pp": round(pivot_pp, 4) if pivot_pp is not None else None,
        "s1": round(s1, 4) if s1 is not None else None,
        "s2": round(s2, 4) if s2 is not None else None,
        "r1": round(r1, 4) if r1 is not None else None,
        "r2": round(r2, 4) if r2 is not None else None,
        "vpoc": round(vpoc, 4) if vpoc is not None else None,
        "val": round(val, 4) if val is not None else None,
        "vah": round(vah, 4) if vah is not None else None,
        "vwap_5d": round(vwap_5d, 4) if vwap_5d is not None else None,
        "dist_support_pct": dist_support_pct,
        "dist_resistance_pct": dist_resistance_pct,
        "risk_reward": round(rr, 2) if rr is not None else None,
        "call_wall": round(call_wall, 4) if call_wall is not None else None,
        "put_wall": round(put_wall, 4) if put_wall is not None else None,
        "gamma_flip": round(gamma_flip, 4) if gamma_flip is not None else None,
        "gamma_available": gamma_available,
    }

    chart_lines = _sort_chart_lines(
        [
            _make_chart_line(
                "Techo 2 (R2)",
                "resistance",
                r2,
                spot,
                "Resistencia lejana si hay ruptura con fuerza.",
            ),
            _make_chart_line(
                "Techo 1 (R1)",
                "resistance",
                r1,
                spot,
                "Primera resistencia clásica de pivote.",
            ),
            _make_chart_line(
                "Muro de opciones Call",
                "resistance",
                call_wall,
                spot,
                "Nivel con fuerte apuesta en Calls que suele frenar subidas.",
            )
            if gamma_available
            else None,
            _make_chart_line(
                "Techo más cercano",
                "resistance",
                resistance,
                spot,
                "Primer freno inmediato arriba del precio.",
            ),
            _make_chart_line(
                "PRECIO HOY",
                "spot",
                spot,
                spot,
                "Precio de referencia actual en el radar.",
            ),
            _make_chart_line(
                "Zona justa de volumen (VPOC)",
                "fair",
                vpoc,
                spot,
                "Precio donde se negoció más volumen recientemente (imán).",
            ),
            _make_chart_line(
                "Pivote central (PP)",
                "fair",
                pivot_pp,
                spot,
                "Equilibrio técnico: encima favorece compras, debajo cautela.",
            ),
            _make_chart_line(
                "Suelo más cercano",
                "support",
                support,
                spot,
                "Primer apoyo inmediato bajo el precio.",
            ),
            _make_chart_line(
                "Muro de opciones Put",
                "support",
                put_wall,
                spot,
                "Nivel con fuerte cobertura Put que suele amortiguar caídas.",
            )
            if gamma_available
            else None,
            _make_chart_line(
                "Suelo 1 (S1)",
                "support",
                s1,
                spot,
                "Primer soporte clásico de pivote.",
            ),
            _make_chart_line(
                "Suelo 2 (S2)",
                "support",
                s2,
                spot,
                "Soporte profundo en caso de caída fuerte.",
            ),
        ]
    )

    copy_text_es = _build_stock_copy_text_es(
        sym,
        sector_es,
        verdict_es,
        levels_dict,
        flow_plain_es,
        gamma_plain_es,
    )
    math_breakdown = _build_stock_math_breakdown(
        sym=sym,
        verdict_code=verdict_code,
        verdict_es=verdict_es,
        combined_signal=combined_signal,
        score_val=score_val,
        confidence_pct=confidence_pct,
        spot=spot,
        structure=structure,
        orderflow=orderflow,
        gamma=gamma,
        gamma_available=gamma_available,
        gamma_regime=gamma_regime,
        call_wall=call_wall,
        put_wall=put_wall,
        gamma_flip=gamma_flip,
        news_red_flag=news_red_flag,
        held_by_strategies=held_by_strategies,
    )

    return {
        "symbol": sym,
        "sector": sector,
        "sector_es": sector_es,
        "combined_signal": combined_signal,
        "combined_score": round(score_val, 4),
        "verdict_code": verdict_code,
        "verdict_es": verdict_es,
        "tone": tone,
        "confidence_pct": confidence_pct,
        "confidence_label": confidence_label,
        "summary_plain_es": summary_es,
        "reasons_plain_es": reasons[:3],
        "caution_plain_es": caution_es,
        "flow_plain_es": flow_plain_es,
        "gamma_plain_es": gamma_plain_es,
        "levels": levels_dict,
        "chart_lines": chart_lines,
        "copy_text_es": copy_text_es,
        "math_breakdown": math_breakdown,
        "in_paper_portfolio": bool(held_by_strategies),
        "held_by_strategies": held_by_strategies,
        "news_red_flag": news_red_flag,
        "latest_news_headline": latest_headline if news_red_flag else "",
    }


def build_plain_calls_payload(
    config: StrategyConfig,
    *,
    intel_data: dict[str, Any],
    arena_data: dict[str, Any],
    paper_data: dict[str, Any],
) -> dict[str, Any]:
    """Assemble strictly read-only, secret-free, path-free plain-Spanish Calls payload."""
    cached_panel = load_cached_macro_panel_readonly(config.cache_db_path)
    intel_macro = intel_data.get("macro") if isinstance(intel_data.get("macro"), dict) else None
    as_of_date = _resolve_as_of_date(cached_panel, intel_macro)

    climate = _build_market_climate(intel_macro, cached_panel, as_of_date)
    comm_signals = evaluate_commodity_signals(cached_panel, as_of_date)
    active_tilts = compute_commodity_sector_tilts(cached_panel, as_of_date)

    commodities = [asdict(comm_signals[sym]) for sym in COMMODITY_SYMBOLS]

    symbols_map = intel_data.get("symbols") if isinstance(intel_data.get("symbols"), dict) else {}
    raw_order = intel_data.get("radar_order") if isinstance(intel_data.get("radar_order"), list) else []
    ordered_syms: list[str] = [str(s) for s in raw_order if str(s) in symbols_map]
    for s in symbols_map:
        s_str = str(s)
        if s_str not in ordered_syms:
            ordered_syms.append(s_str)

    held_by, alerts_by_sym = _build_stock_holdings_and_alerts(paper_data, arena_data)
    stock_calls = [
        _build_single_stock_call(
            sym,
            symbols_map[sym] if isinstance(symbols_map[sym], dict) else {},
            held_by.get(sym.strip().upper(), []),
            alerts_by_sym.get(sym.strip().upper()),
        )
        for sym in ordered_syms
    ]

    active_tilts_es = [
        {
            "sector": sec,
            "sector_es": _SECTOR_ES.get(sec, sec),
            "tilt": val,
        }
        for sec, val in active_tilts.items()
    ]

    summary_counts = {
        "total_stocks": len(stock_calls),
        "buy_count": sum(1 for c in stock_calls if c["verdict_code"] == "BUY_SETUP"),
        "watch_count": sum(1 for c in stock_calls if c["verdict_code"] == "WATCH_BULLISH"),
        "neutral_count": sum(1 for c in stock_calls if c["verdict_code"] == "HOLD_NEUTRAL"),
        "caution_count": sum(1 for c in stock_calls if c["verdict_code"] == "CAUTION"),
        "avoid_count": sum(1 for c in stock_calls if c["verdict_code"] == "AVOID"),
        "held_count": sum(1 for c in stock_calls if c["in_paper_portfolio"]),
        "commodities_available": sum(1 for c in commodities if c["available"]),
    }

    strategy_bridge = {
        "strategy_id": "macro_orderflow_gamma",
        "title_es": "Cómo usa esto la estrategia Macro/OF/GEX del bot",
        "summary_plain_es": (
            "El bot NO compra oro, cobre, petróleo ni ETFs. Usa estas señales solo como brújula "
            "para decidir qué tipo de acciones individuales de EE. UU. favorecer y cuánta exposición asumir."
        ),
        "active_commodity_sector_tilts": active_tilts_es,
        "tradable_policy_es": "100% acciones individuales de EE. UU. · 0% ETFs · Solo paper trading",
        "rules_es": [
            "Oro fuerte y ganando al cobre: empuja hacia sectores defensivos (Servicios/Materiales, Salud, Consumo básico).",
            "Cobre fuerte frente al oro: favorece sectores de expansión (Industria y Tecnología).",
            "Petróleo muy alcista o muy bajista: ajusta el peso del sector Energía al alza o a la baja.",
            "Cada llamada individual se cruza con dinero entrando/saliendo, distancia a suelo/techo, opciones (si hay datos) y alertas de noticias.",
        ],
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of_date,
        "intel_exists": bool(intel_data.get("exists")),
        "intel_generated_at": intel_data.get("generated_at"),
        "market_climate": climate,
        "commodities": commodities,
        "active_commodity_sector_tilts": active_tilts,
        "stock_calls": stock_calls,
        "summary_counts": summary_counts,
        "strategy_bridge": strategy_bridge,
        "disclaimer_es": (
            "Aviso: Este panel muestra análisis educativo y simulación en paper trading (dinero ficticio). "
            "No constituye asesoramiento financiero ni recomendación de compra o venta con dinero real."
        ),
    }


def _e(val: Any) -> str:
    return html.escape(str("" if val is None else val), quote=True)


def _fmt_pct_es(val: Any, dec: int = 1) -> str:
    num = _safe_float(val)
    if num is None:
        return "—"
    return f"{num * 100.0:+.{dec}f}%"


def _fmt_price_es(val: Any, symbol: str = "") -> str:
    num = _safe_float(val)
    if num is None:
        return "—"
    if symbol == "DX-Y.NYB":
        return f"{num:,.2f}"
    return f"${num:,.2f}"


def _json_for_html_script(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("'", "\\u0027")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_dist_pct_es(val: Any, dec: int = 1) -> str:
    num = _safe_float(val)
    if num is None:
        return "—"
    return f"{num:+.{dec}f}%"


def _rr_hint_es(rr: float | None) -> str:
    if rr is None:
        return "Sin dato"
    if rr >= 2.0:
        return "Muy favorable"
    if rr >= 1.3:
        return "Favorable"
    if rr >= 1.0:
        return "Equilibrado"
    return "Margen justo"


def _flow_badge_tone(flow_plain_es: str) -> str:
    low = flow_plain_es.lower()
    if low.startswith("entrando fuerte"):
        return "green"
    if low.startswith("entrando"):
        return "teal"
    if low.startswith("saliendo fuerte"):
        return "red"
    if low.startswith("saliendo"):
        return "amber"
    return "muted"


def _render_sparkline_svg(points: list[Any], tone: str) -> str:
    clean = [float(v) for v in points if _safe_float(v) is not None]
    w, h = 220, 48
    if len(clean) < 2:
        return (
            f'<svg class="spark" viewBox="0 0 {w} {h}" height="{h}" aria-hidden="true">'
            f'<line x1="2" y1="{h / 2:.1f}" x2="{w - 2}" y2="{h / 2:.1f}" '
            'stroke="rgba(255,255,255,0.12)" stroke-dasharray="4 4" /></svg>'
        )
    color_map = {
        "green": "#34d399",
        "teal": "#2dd4bf",
        "amber": "#fbbf24",
        "red": "#f87171",
        "muted": "#7c8596",
    }
    stroke = color_map.get(tone, "#2dd4bf")
    vmin = min(clean)
    vmax = max(clean)
    span = max(vmax - vmin, max(abs(vmax) * 0.001, 1e-6))
    pad = 4.0
    coords: list[str] = []
    n = len(clean)
    for idx, val in enumerate(clean):
        x = pad + (w - 2 * pad) * idx / (n - 1)
        y = pad + (h - 2 * pad) * (1.0 - (val - vmin) / span)
        coords.append(f"{x:.1f},{y:.1f}")
    last_x, last_y = coords[-1].split(",")
    return (
        f'<svg class="spark" viewBox="0 0 {w} {h}" height="{h}" aria-hidden="true">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{" ".join(coords)}" />'
        f'<circle cx="{last_x}" cy="{last_y}" r="2.6" fill="{stroke}" />'
        "</svg>"
    )


def _render_range_bar_html(levels: dict[str, Any]) -> str:
    spot = _safe_float(levels.get("spot"))
    sup = _safe_float(levels.get("support"))
    res = _safe_float(levels.get("resistance"))
    if spot is None or sup is None or res is None or res <= sup:
        return (
            '<div class="range-wrap">'
            f'<div class="range-labels"><span>Suelo {_e(_fmt_price_es(sup))}</span>'
            f'<span>Precio {_e(_fmt_price_es(spot))}</span>'
            f'<span>Techo {_e(_fmt_price_es(res))}</span></div>'
            '<div class="range-track"><div class="range-fill" style="width:50%;"></div></div>'
            "</div>"
        )
    pct = max(0.0, min(100.0, (spot - sup) / (res - sup) * 100.0))
    return (
        '<div class="range-wrap">'
        '<div class="range-labels">'
        f'<span class="lbl-sup">Suelo {_e(_fmt_price_es(sup))}</span>'
        f'<span class="lbl-spot">Precio {_e(_fmt_price_es(spot))}</span>'
        f'<span class="lbl-res">Techo {_e(_fmt_price_es(res))}</span>'
        "</div>"
        '<div class="range-track">'
        f'<span class="range-dot" style="left:{pct:.1f}%;"></span>'
        "</div>"
        "</div>"
    )


def _render_math_details_html(math_bd: dict[str, Any] | None) -> str:
    mb = math_bd if isinstance(math_bd, dict) else {}
    decision_rule = str(mb.get("decision_rule_es") or "Sin regla registrada.")
    sr_summary = str(mb.get("support_resistance_es") or "Sin resumen de niveles.")
    levels = mb.get("levels_summary") if isinstance(mb.get("levels_summary"), list) else []
    formulas = mb.get("formulas") if isinstance(mb.get("formulas"), list) else []
    strategy_impact = str(mb.get("strategy_impact_es") or "")
    caveat = str(mb.get("caveat_es") or "")

    levels_rows = ""
    for lv in levels:
        if not isinstance(lv, dict):
            continue
        kind = str(lv.get("kind") or "fair")
        if kind not in ("resistance", "spot", "fair", "support"):
            kind = "fair"
        levels_rows += (
            "<tr>"
            f'<td><span class="math-kind-dot math-kind-{_e(kind)}"></span>{_e(lv.get("label_es"))}</td>'
            f'<td class="num mono">{_e(lv.get("price_str"))}</td>'
            f'<td class="num mono">{_e(lv.get("dist_str"))}</td>'
            f'<td class="math-method">{_e(lv.get("method_es"))}</td>'
            "</tr>"
        )
    if levels_rows:
        levels_html = (
            '<div class="math-tbl-wrap"><table class="math-levels-tbl">'
            "<thead><tr><th>Nivel</th><th class=\"num\">Precio</th><th class=\"num\">Dist.</th><th>Origen matemático</th></tr></thead>"
            f"<tbody>{levels_rows}</tbody></table></div>"
        )
    else:
        levels_html = '<div class="math-empty">Sin niveles calculables con los datos actuales.</div>'

    formulas_html = ""
    for fm in formulas:
        if not isinstance(fm, dict):
            continue
        formulas_html += (
            '<div class="math-formula-card">'
            f'<div class="math-formula-name">{_e(fm.get("name_es"))}</div>'
            f'<code class="math-formula-expr">{_e(fm.get("formula"))}</code>'
            f'<div class="math-formula-calc">{_e(fm.get("calculation_es"))}</div>'
            "</div>"
        )
    if not formulas_html:
        formulas_html = '<div class="math-empty">Sin fórmulas activas con datos faltantes.</div>'

    return (
        '<details class="math-details">'
        '<summary class="math-summary">¿Por qué esta decisión? · Soportes, resistencias y cálculo matemático</summary>'
        '<div class="math-body">'
        '<div class="math-block"><span class="math-label">Regla exacta que disparó el veredicto</span>'
        f'<p class="math-text">{_e(decision_rule)}</p></div>'
        '<div class="math-block"><span class="math-label">Soportes y resistencias</span>'
        f'<p class="math-text">{_e(sr_summary)}</p>{levels_html}</div>'
        f'<div class="math-block"><span class="math-label">Fórmulas aplicadas con datos reales</span>{formulas_html}</div>'
        + (
            '<div class="math-block"><span class="math-label">Impacto en la estrategia</span>'
            f'<p class="math-text">{_e(strategy_impact)}</p></div>'
            if strategy_impact
            else ""
        )
        + (
            '<div class="math-caveat"><strong>Límite / Supuesto:</strong> '
            f'{_e(caveat)}</div>'
            if caveat
            else ""
        )
        + "</div></details>"
    )


def render_calls_html(payload: dict[str, Any]) -> str:
    """Render offline LAN-safe, fully escaped Obsidian Precision Desk Calls page."""
    climate = payload.get("market_climate") or {}
    commodities = payload.get("commodities") or []
    stock_calls = payload.get("stock_calls") or []
    counts = payload.get("summary_counts") or {}
    bridge = payload.get("strategy_bridge") or {}

    climate_tone = _e(climate.get("tone") or "muted")
    exposure_pct = int(climate.get("exposure_pct") if climate.get("exposure_pct") is not None else 100)
    exposure_pct = max(0, min(100, exposure_pct))

    comm_cards_html = ""
    chart_items: dict[str, dict[str, Any]] = {}
    default_comm_key = ""

    for idx, item in enumerate(commodities):
        sym = str(item.get("symbol") or "")
        tone = str(item.get("tone") or "muted")
        plan_key = f"comm:{idx}"
        available = bool(item.get("available"))
        cl = item.get("chart_levels") if isinstance(item.get("chart_levels"), dict) else {}
        c_lines = item.get("chart_lines") if isinstance(item.get("chart_lines"), list) else []
        copy_txt = str(item.get("copy_text_es") or "")

        if available and c_lines and not default_comm_key:
            default_comm_key = plan_key

        chart_items[plan_key] = {
            "key": plan_key,
            "kind_group": "commodity",
            "symbol": sym,
            "name_es": str(item.get("name_es") or sym),
            "subtitle_es": str(item.get("role_es") or "Materia prima / divisa de referencia"),
            "unit_note_es": "Solo lectura · Referencia para tu gráfico (no operable)",
            "verdict_es": str(item.get("verdict_es") or "Sin datos"),
            "tone": tone,
            "summary_plain_es": str(item.get("plain_explanation_es") or ""),
            "caution_plain_es": str(item.get("strategy_effect_es") or ""),
            "tradable": False,
            "chart_lines": c_lines,
            "copy_text_es": copy_txt,
            "math_breakdown": item.get("math_breakdown") if isinstance(item.get("math_breakdown"), dict) else {},
        }

        tilts = item.get("sector_tilts") or {}
        if tilts:
            tilt_badges = "".join(
                f'<span class="mini-pill {"pos" if float(v) > 0 else "neg"}">'
                f'{_e(_SECTOR_ES.get(k, k))} {float(v):+.2f}</span>'
                for k, v in tilts.items()
            )
        else:
            tilt_badges = '<span class="mini-pill muted">Sin ajuste sectorial directo</span>'

        dis_attr = "" if (available and c_lines) else ' disabled="disabled"'
        comm_levels_html = (
            '<div class="comm-levels-grid">'
            f'<div><span>Suelo 1M</span><strong class="lvl-sup">{_e(_fmt_price_es(cl.get("support_20d"), sym))}</strong></div>'
            f'<div><span>Media 50d</span><strong class="lvl-fair">{_e(_fmt_price_es(cl.get("sma_50"), sym))}</strong></div>'
            f'<div><span>Techo 1M</span><strong class="lvl-res">{_e(_fmt_price_es(cl.get("resistance_20d"), sym))}</strong></div>'
            f'<div><span>Máx 6M</span><strong class="lvl-res">{_e(_fmt_price_es(cl.get("resistance_126d"), sym))}</strong></div>'
            "</div>"
            '<div class="card-actions">'
            f'<button type="button" class="action-btn primary" data-plan-key="{_e(plan_key)}"{dis_attr}>Ver líneas</button>'
            f'<button type="button" class="action-btn" data-copy-key="{_e(plan_key)}"{dis_attr}>Copiar líneas</button>'
            "</div>"
        )

        comm_cards_html += (
            f'<article class="comm-card tone-border-{_e(tone)}" data-plan-card="{_e(plan_key)}">'
            '<div class="comm-head">'
            f'<div><div class="comm-name">{_e(item.get("name_es"))} <span class="ticker-tag">{_e(sym)}</span></div>'
            f'<div class="comm-role">{_e(item.get("role_es"))}</div></div>'
            f'<span class="verdict-pill tone-{_e(tone)}">{_e(item.get("verdict_es"))}</span>'
            "</div>"
            '<div class="comm-price-row">'
            f'<div class="comm-price">{_e(_fmt_price_es(item.get("price"), sym))}</div>'
            '<div class="comm-meta">'
            '<span class="readonly-badge">Solo señal</span>'
            + (f'<span>{_e(item.get("date"))}</span>' if item.get("date") else "")
            + "</div></div>"
            f'{_render_sparkline_svg(item.get("sparkline") or [], tone)}'
            '<div class="comm-rets">'
            f'<div><span>5d</span><strong>{_e(_fmt_pct_es(item.get("ret_5d")))}</strong></div>'
            f'<div><span>1 mes</span><strong>{_e(_fmt_pct_es(item.get("ret_21d")))}</strong></div>'
            f'<div><span>3 meses</span><strong>{_e(_fmt_pct_es(item.get("ret_63d")))}</strong></div>'
            "</div>"
            f'{comm_levels_html}'
            f'<p class="plain-text">{_e(item.get("plain_explanation_es"))}</p>'
            f'<div class="tilt-row">{tilt_badges}</div>'
            f'<div class="effect-note">{_e(item.get("strategy_effect_es"))}</div>'
            f'{_render_math_details_html(item.get("math_breakdown"))}'
            "</article>"
        )

    radar_rows_html = ""
    stock_cards_html = ""
    default_stock_key = ""

    for idx, call in enumerate(stock_calls):
        sym = str(call.get("symbol") or "")
        sector_es = str(call.get("sector_es") or "")
        verdict_code = str(call.get("verdict_code") or "HOLD_NEUTRAL")
        tone = str(call.get("tone") or "teal")
        in_port = bool(call.get("in_paper_portfolio"))
        held_list = call.get("held_by_strategies") or []
        conf_pct = max(0, min(100, int(call.get("confidence_pct") or 0)))
        levels = call.get("levels") or {}
        flow_plain_es = str(call.get("flow_plain_es") or "Equilibrado")
        gamma_plain_es = str(call.get("gamma_plain_es") or "Sin opciones hoy")
        c_lines = call.get("chart_lines") if isinstance(call.get("chart_lines"), list) else []
        copy_txt = str(call.get("copy_text_es") or "")
        plan_key = f"stock:{idx}"

        if not default_stock_key:
            default_stock_key = plan_key

        chart_items[plan_key] = {
            "key": plan_key,
            "kind_group": "stock",
            "symbol": sym,
            "name_es": sym,
            "subtitle_es": sector_es,
            "unit_note_es": "Acción US individual · Paper trading (solo referencia educativa)",
            "verdict_es": str(call.get("verdict_es") or ""),
            "tone": tone,
            "summary_plain_es": str(call.get("summary_plain_es") or ""),
            "caution_plain_es": str(call.get("caution_plain_es") or ""),
            "tradable": True,
            "chart_lines": c_lines,
            "copy_text_es": copy_txt,
            "math_breakdown": call.get("math_breakdown") if isinstance(call.get("math_breakdown"), dict) else {},
        }

        if verdict_code in ("BUY_SETUP", "WATCH_BULLISH"):
            filter_group = "bullish"
        elif verdict_code in ("CAUTION", "AVOID"):
            filter_group = "caution"
        else:
            filter_group = "neutral"

        held_badge = ""
        if in_port:
            held_badge = (
                f'<span class="mini-pill pos" title="{_e(", ".join(held_list))}">'
                f'En cartera ({_e(len(held_list))})</span>'
            )
        news_badge = (
            '<span class="mini-pill neg">Alerta RSS</span>'
            if call.get("news_red_flag")
            else ""
        )
        reasons_li = "".join(f"<li>{_e(r)}</li>" for r in (call.get("reasons_plain_es") or []))

        options_line = ""
        if levels.get("gamma_available"):
            cw = _fmt_price_es(levels.get("call_wall"))
            pw = _fmt_price_es(levels.get("put_wall"))
            options_line = f'<span>Opciones: Put {_e(pw)} · Call {_e(cw)}</span>'

        rr_val = _safe_float(levels.get("risk_reward"))
        rr_html = (
            f' <span class="rr-note">R:R {_e(f"{rr_val:.2f}x")}</span>'
            if rr_val is not None
            else ""
        )

        sup_dist_txt = _fmt_dist_pct_es(levels.get("dist_support_pct"))
        res_dist_txt = _fmt_dist_pct_es(levels.get("dist_resistance_pct"))
        s1_txt = _fmt_price_es(levels.get("s1"))
        r1_txt = _fmt_price_es(levels.get("r1"))
        vpoc_txt = _fmt_price_es(levels.get("vpoc"))
        pp_txt = _fmt_price_es(levels.get("pivot_pp"))
        flow_tone = _flow_badge_tone(flow_plain_es)
        gamma_sub = (
            f'Put {_e(_fmt_price_es(levels.get("put_wall")))} · Call {_e(_fmt_price_es(levels.get("call_wall")))}'
            if levels.get("gamma_available")
            else "Sin muro activo"
        )
        dis_stock = "" if c_lines else ' disabled="disabled"'

        radar_rows_html += (
            f'<tr class="radar-row" data-plan-key="{_e(plan_key)}" '
            f'data-group="{_e(filter_group)}" '
            f'data-held="{"1" if in_port else "0"}" '
            f'data-sym="{_e(sym.lower())}" '
            f'data-sector="{_e(sector_es.lower())}">'
            '<td class="cell-stock">'
            f'<div class="radar-sym">{_e(sym)}</div>'
            f'<div class="radar-sub">{_e(sector_es)}</div>'
            f'<div class="radar-badges">{held_badge}{news_badge}</div>'
            "</td>"
            f'<td><span class="verdict-pill tone-{_e(tone)}">{_e(call.get("verdict_es"))}</span></td>'
            f'<td class="num"><strong>{_e(_fmt_price_es(levels.get("spot")))}</strong></td>'
            '<td class="num">'
            f'<div class="lvl-sup">{_e(_fmt_price_es(levels.get("support")))} <span class="pct-sub">({_e(sup_dist_txt)})</span></div>'
            f'<div class="radar-sub mono">S1 {_e(s1_txt)}</div>'
            "</td>"
            '<td class="num">'
            f'<div class="lvl-fair">{_e(vpoc_txt)}</div>'
            f'<div class="radar-sub mono">Pivote {_e(pp_txt)}</div>'
            "</td>"
            '<td class="num">'
            f'<div class="lvl-res">{_e(_fmt_price_es(levels.get("resistance")))} <span class="pct-sub">({_e(res_dist_txt)})</span></div>'
            f'<div class="radar-sub mono">R1 {_e(r1_txt)}</div>'
            "</td>"
            '<td>'
            f'<div class="radar-opt">{_e(gamma_plain_es)}</div>'
            f'<div class="radar-sub mono">{gamma_sub}</div>'
            "</td>"
            f'<td><span class="mini-pill flow-{_e(flow_tone)}">{_e(flow_plain_es)}</span></td>'
            '<td class="num">'
            f'<div class="rr-main">{_e(f"{rr_val:.2f}x" if rr_val is not None else "—")}</div>'
            f'<div class="radar-sub">{_e(_rr_hint_es(rr_val))}</div>'
            "</td>"
            '<td class="cell-actions">'
            f'<button type="button" class="action-btn sm primary" data-plan-key="{_e(plan_key)}"{dis_stock}>Ver</button>'
            f'<button type="button" class="action-btn sm" data-copy-key="{_e(plan_key)}"{dis_stock}>Copiar</button>'
            "</td>"
            "</tr>"
        )

        stock_cards_html += (
            f'<article class="call-card tone-border-{_e(tone)}" '
            f'data-group="{_e(filter_group)}" '
            f'data-held="{"1" if in_port else "0"}" '
            f'data-sym="{_e(sym.lower())}" '
            f'data-sector="{_e(sector_es.lower())}">'
            '<div class="call-head">'
            '<div>'
            f'<div class="call-title"><strong>{_e(sym)}</strong>'
            f'<span class="sector-chip">{_e(sector_es)}</span>'
            f'{held_badge}{news_badge}</div>'
            f'<div class="call-spot">{_e(_fmt_price_es(levels.get("spot")))}{rr_html}</div></div>'
            f'<span class="verdict-pill tone-{_e(tone)}">{_e(call.get("verdict_es"))}</span>'
            "</div>"
            '<div class="conf-row">'
            f'<span>Confianza: <strong>{_e(call.get("confidence_label"))} ({conf_pct}%)</strong></span>'
            f'<div class="conf-track"><div class="conf-fill tone-bg-{_e(tone)}" style="width:{conf_pct}%;"></div></div>'
            "</div>"
            f'<p class="plain-text">{_e(call.get("summary_plain_es"))}</p>'
            f'{_render_range_bar_html(levels)}'
            + (f'<div class="options-meta">{options_line}</div>' if options_line else "")
            + f'<ul class="reasons-list">{reasons_li}</ul>'
            f'<div class="caution-box"><strong>Ojo:</strong> {_e(call.get("caution_plain_es"))}</div>'
            f'{_render_math_details_html(call.get("math_breakdown"))}'
            "</article>"
        )

    if not radar_rows_html:
        radar_rows_html = (
            '<tr><td colspan="10" class="radar-empty">'
            "Sin acciones cargadas todavía. Cuando exista <code>reports/quant_intel.json</code> "
            "verás aquí la tabla lista para llevar al gráfico."
            "</td></tr>"
        )

    if not stock_cards_html:
        stock_cards_html = (
            '<div class="empty-box">'
            "<strong>Sin calls de acciones individuales todavía.</strong> "
            "Cuando se genere <code>reports/quant_intel.json</code> verás aquí cada acción con su veredicto, soportes, resistencias y cálculo matemático."
            "</div>"
        )

    default_plan_key = default_stock_key or default_comm_key
    chart_data_json = _json_for_html_script(
        {
            "default_key": default_plan_key,
            "items": chart_items,
        }
    )

    active_tilts_html = ""
    tilt_items = bridge.get("active_commodity_sector_tilts") or []
    if tilt_items:
        active_tilts_html = "".join(
            f'<span class="mini-pill {"pos" if float(t["tilt"]) > 0 else "neg"}">'
            f'{_e(t["sector_es"])} {float(t["tilt"]):+.2f}</span>'
            for t in tilt_items
        )
    else:
        active_tilts_html = '<span class="mini-pill muted">Ningún sesgo extra de materias primas activo hoy</span>'

    rules_html = "".join(f"<li>{_e(r)}</li>" for r in (bridge.get("rules_es") or []))

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantBot · Calls</title>
  <style>
    :root {{
      --bg: #090a0c; --surface: #111317; --surface-2: #171a20; --surface-3: #1e222a;
      --border: rgba(255,255,255,0.08); --border-strong: rgba(255,255,255,0.15);
      --text: #f3f4f6; --text-2: #c5cbd6; --muted: #7c8596;
      --accent: #2dd4bf; --accent-2: #60a5fa;
      --green: #34d399; --amber: #fbbf24; --red: #f87171;
      --shadow-card: inset 0 1px 0 rgba(255,255,255,0.04), 0 8px 28px rgba(0,0,0,0.28);
      --mono: "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", system-ui, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; color-scheme: dark; }}
    body {{
      margin: 0; padding: 0 0 42px 0;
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
      background: rgba(9,10,12,0.86); border-bottom: 1px solid var(--border);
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
    h1 {{ margin: 0; font-size: 1.12rem; font-weight: 700; letter-spacing: -0.025em; display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }}
    h2 {{ margin: 0 0 4px 0; font-size: 1.04rem; font-weight: 650; letter-spacing: -0.015em; color: var(--text); }}
    .nav-row {{ display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }}
    a.nav-btn {{
      text-decoration: none; background: var(--surface-2); color: var(--text-2);
      border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px;
      font-size: 0.78rem; font-weight: 600; transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
    }}
    a.nav-btn:hover {{ border-color: var(--border-strong); color: var(--text); background: var(--surface-3); }}
    a.nav-btn.active {{
      background: rgba(45,212,191,0.14); border-color: rgba(45,212,191,0.45); color: #99f6e4;
    }}
    .container {{ max-width: 1440px; margin: 0 auto; padding: 16px 22px 0 22px; }}
    .pill {{
      display: inline-flex; align-items: center; gap: 5px;
      padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
      font-variant-numeric: tabular-nums lining-nums;
    }}
    .pill.policy {{ border-color: rgba(45,212,191,0.34); color: #99f6e4; background: rgba(45,212,191,0.09); }}
    .section-head {{
      display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap;
      gap: 10px; margin: 20px 0 11px 0;
    }}
    .section-sub {{ color: var(--muted); font-size: 0.80rem; }}
    .climate-banner {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 14px; box-shadow: var(--shadow-card); padding: 18px 21px;
      display: grid; grid-template-columns: 1fr; gap: 14px;
    }}
    @media (min-width: 960px) {{
      .climate-banner {{ grid-template-columns: 1.8fr 1fr; align-items: center; }}
    }}
    .tone-border-green {{ border-left: 3px solid var(--green); }}
    .tone-border-teal {{ border-left: 3px solid var(--accent); }}
    .tone-border-amber {{ border-left: 3px solid var(--amber); }}
    .tone-border-red {{ border-left: 3px solid var(--red); }}
    .tone-border-muted {{ border-left: 3px solid var(--muted); }}
    .eyebrow {{
      display: block; font-size: 0.68rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.085em; color: var(--accent); margin-bottom: 4px;
    }}
    .climate-title {{ font-size: 1.38rem; font-weight: 750; letter-spacing: -0.025em; margin-bottom: 6px; }}
    .climate-desc {{ margin: 0; color: var(--text-2); font-size: 0.90rem; }}
    .climate-pills {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }}
    .exp-box {{
      background: var(--surface-2); border: 1px solid var(--border);
      border-radius: 11px; padding: 13px 15px;
    }}
    .exp-head {{ display: flex; justify-content: space-between; font-size: 0.82rem; color: var(--text-2); margin-bottom: 7px; }}
    .exp-head strong {{ font-family: var(--mono); font-size: 1.15rem; color: var(--text); font-variant-numeric: tabular-nums; }}
    .exp-track {{ height: 10px; border-radius: 999px; background: var(--surface-3); border: 1px solid var(--border); overflow: hidden; }}
    .exp-fill {{ height: 100%; border-radius: 999px; }}
    .tone-bg-green {{ background: var(--green); }}
    .tone-bg-teal {{ background: var(--accent); }}
    .tone-bg-amber {{ background: var(--amber); }}
    .tone-bg-red {{ background: var(--red); }}
    .tone-bg-muted {{ background: var(--muted); }}
    .comm-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }}
    .comm-card, .call-card, .bridge-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 14px; box-shadow: var(--shadow-card); padding: 16px 18px;
    }}
    .comm-head, .call-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 9px; }}
    .comm-name {{ font-weight: 700; font-size: 0.98rem; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }}
    .comm-role {{ font-size: 0.76rem; color: var(--muted); margin-top: 2px; }}
    .ticker-tag {{ font-family: var(--mono); font-size: 0.70rem; color: var(--muted); background: var(--surface-2); border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; }}
    .comm-price-row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; }}
    .comm-price {{ font-family: var(--mono); font-size: 1.38rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .comm-meta {{ display: flex; gap: 7px; align-items: center; font-size: 0.71rem; color: var(--muted); font-family: var(--mono); }}
    .readonly-badge {{ padding: 1px 6px; border-radius: 999px; border: 1px solid rgba(96,165,250,0.35); color: #93c5fd; background: rgba(96,165,250,0.09); }}
    svg.spark {{ width: 100%; display: block; margin: 4px 0 8px 0; background: rgba(255,255,255,0.015); border-radius: 8px; }}
    .comm-rets {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 10px;
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 7px 10px;
      font-variant-numeric: tabular-nums;
    }}
    .comm-rets span {{ display: block; font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .comm-rets strong {{ font-family: var(--mono); font-size: 0.84rem; }}
    .comm-levels-grid {{
      display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-bottom: 9px;
      background: rgba(255,255,255,0.02); border: 1px solid var(--border); border-radius: 9px;
      padding: 7px 10px; font-variant-numeric: tabular-nums;
    }}
    .comm-levels-grid span {{ display: block; font-size: 0.66rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .comm-levels-grid strong {{ font-family: var(--mono); font-size: 0.82rem; }}
    .card-actions {{ display: flex; gap: 7px; margin-bottom: 10px; }}
    button.action-btn {{
      background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 10px; font-size: 0.74rem; font-weight: 600;
      cursor: pointer; font-family: var(--sans); transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
      white-space: nowrap;
    }}
    button.action-btn:hover:not(:disabled) {{ border-color: var(--border-strong); color: var(--text); background: var(--surface-3); }}
    button.action-btn.primary {{
      background: rgba(45,212,191,0.12); border-color: rgba(45,212,191,0.38); color: #99f6e4;
    }}
    button.action-btn.primary:hover:not(:disabled) {{ background: rgba(45,212,191,0.2); border-color: rgba(45,212,191,0.55); }}
    button.action-btn.sm {{ padding: 4px 8px; font-size: 0.71rem; border-radius: 7px; }}
    button.action-btn.copied {{
      background: rgba(52,211,153,0.18) !important; border-color: rgba(52,211,153,0.55) !important; color: #6ee7b7 !important;
    }}
    button.action-btn:disabled {{ opacity: 0.42; cursor: not-allowed; }}
    .comm-card.plan-active {{ border-color: rgba(45,212,191,0.55); box-shadow: 0 0 0 1px rgba(45,212,191,0.25), var(--shadow-card); }}
    .radar-wrap {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      box-shadow: var(--shadow-card); overflow-x: auto; margin-bottom: 14px;
    }}
    table.radar-table {{
      width: 100%; border-collapse: collapse; min-width: 980px;
      font-size: 0.80rem; font-variant-numeric: tabular-nums lining-nums;
    }}
    table.radar-table thead th {{
      text-align: left; font-size: 0.69rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.055em; color: var(--muted); padding: 10px 11px;
      background: var(--surface-2); border-bottom: 1px solid var(--border); white-space: nowrap;
    }}
    table.radar-table thead th.num, table.radar-table tbody td.num {{ text-align: right; }}
    table.radar-table tbody tr {{
      border-bottom: 1px solid rgba(255,255,255,0.05); cursor: pointer;
      transition: background 0.12s ease;
    }}
    table.radar-table tbody tr:last-child {{ border-bottom: none; }}
    table.radar-table tbody tr:hover {{ background: rgba(255,255,255,0.03); }}
    table.radar-table tbody tr.active-row {{
      background: rgba(45,212,191,0.085); box-shadow: inset 3px 0 0 var(--accent);
    }}
    table.radar-table tbody td {{ padding: 9px 11px; vertical-align: middle; }}
    .radar-sym {{ font-weight: 750; font-size: 0.88rem; color: var(--text); }}
    .radar-sub {{ font-size: 0.70rem; color: var(--muted); margin-top: 2px; }}
    .radar-sub.mono, .mono {{ font-family: var(--mono); }}
    .radar-badges {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 3px; }}
    .radar-opt {{ font-weight: 600; color: var(--text-2); font-size: 0.76rem; }}
    .pct-sub {{ font-family: var(--mono); font-size: 0.69rem; opacity: 0.88; }}
    .lvl-sup {{ color: #6ee7b7; font-weight: 600; }}
    .lvl-spot {{ color: #99f6e4; font-weight: 700; }}
    .lvl-fair {{ color: #fcd34d; font-weight: 600; }}
    .lvl-res {{ color: #fca5a5; font-weight: 600; }}
    .rr-main {{ font-family: var(--mono); font-weight: 700; color: var(--text); }}
    .cell-actions {{ white-space: nowrap; }}
    .cell-actions button {{ margin-right: 4px; }}
    .cell-actions button:last-child {{ margin-right: 0; }}
    .radar-empty {{ text-align: center; padding: 20px !important; color: var(--muted); }}
    .mini-pill.flow-green {{ color: #6ee7b7; border-color: rgba(52,211,153,0.4); background: rgba(52,211,153,0.12); }}
    .mini-pill.flow-teal {{ color: #99f6e4; border-color: rgba(45,212,191,0.38); background: rgba(45,212,191,0.11); }}
    .mini-pill.flow-amber {{ color: #fcd34d; border-color: rgba(251,191,36,0.42); background: rgba(251,191,36,0.12); }}
    .mini-pill.flow-red {{ color: #fca5a5; border-color: rgba(248,113,113,0.45); background: rgba(248,113,113,0.12); }}
    .plan-panel {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      box-shadow: var(--shadow-card); padding: 18px 20px; margin-bottom: 18px;
      border-top: 2px solid rgba(45,212,191,0.45);
    }}
    .plan-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
      gap: 12px; margin-bottom: 14px;
    }}
    .plan-title {{ font-size: 1.12rem; font-weight: 750; letter-spacing: -0.02em; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .plan-sub {{ font-size: 0.79rem; color: var(--muted); margin-top: 3px; }}
    .plan-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    @media (min-width: 1020px) {{
      .plan-grid {{ grid-template-columns: 1.25fr 1fr; align-items: start; }}
    }}
    .plan-svg-card {{
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 12px 10px 12px;
    }}
    .plan-svg-wrap svg {{ width: 100%; height: auto; display: block; }}
    .plan-legend {{
      display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; padding-top: 8px;
      border-top: 1px solid rgba(255,255,255,0.06); font-size: 0.73rem; color: var(--text-2);
    }}
    .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
    .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
    .leg-dot.res {{ background: var(--red); }}
    .leg-dot.spot {{ background: var(--accent); }}
    .leg-dot.fair {{ background: var(--amber); }}
    .leg-dot.sup {{ background: var(--green); }}
    .plan-guide-card {{
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 14px;
    }}
    .plan-guide-title {{ font-size: 0.85rem; font-weight: 700; margin: 0 0 6px 0; color: var(--text); }}
    .plan-summary {{ font-size: 0.78rem; color: var(--text-2); margin: 0 0 10px 0; }}
    .plan-lines-list {{ list-style: none; margin: 0 0 11px 0; padding: 0; font-size: 0.76rem; }}
    .plan-lines-list li {{
      display: grid; grid-template-columns: 10px 1fr auto; gap: 8px; align-items: baseline;
      padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.05);
    }}
    .plan-lines-list li:last-child {{ border-bottom: none; }}
    .pl-note {{ display: block; font-size: 0.69rem; color: var(--muted); }}
    .pl-price {{ font-family: var(--mono); font-weight: 700; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
    .pl-dist {{ display: block; font-size: 0.68rem; color: var(--muted); font-weight: 500; }}
    .plan-copy-box {{
      width: 100%; min-height: 128px; resize: vertical;
      background: #0d1015; color: var(--text-2); border: 1px solid var(--border);
      border-radius: 9px; padding: 9px 10px; font-family: var(--mono); font-size: 0.72rem; line-height: 1.45;
    }}
    .plan-copy-box:focus {{ outline: none; border-color: rgba(45,212,191,0.5); }}
    .plan-caution {{ margin-top: 8px; font-size: 0.74rem; color: var(--muted); }}
    .plan-caution strong {{ color: var(--amber); }}
    .plain-text {{ margin: 0 0 10px 0; font-size: 0.84rem; color: var(--text-2); }}
    .effect-note {{ font-size: 0.76rem; color: var(--muted); margin-top: 8px; padding-top: 7px; border-top: 1px solid rgba(255,255,255,0.06); }}
    .verdict-pill {{
      display: inline-flex; align-items: center; white-space: nowrap;
      padding: 4px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
      border: 1px solid var(--border);
    }}
    .tone-green {{ color: #6ee7b7; border-color: rgba(52,211,153,0.42); background: rgba(52,211,153,0.12); }}
    .tone-teal {{ color: #99f6e4; border-color: rgba(45,212,191,0.4); background: rgba(45,212,191,0.11); }}
    .tone-amber {{ color: #fcd34d; border-color: rgba(251,191,36,0.44); background: rgba(251,191,36,0.12); }}
    .tone-red {{ color: #fca5a5; border-color: rgba(248,113,113,0.45); background: rgba(248,113,113,0.12); }}
    .tone-muted {{ color: var(--muted); border-color: var(--border); background: var(--surface-2); }}
    .tilt-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .mini-pill {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 8px; border-radius: 999px; font-size: 0.70rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text-2);
      font-variant-numeric: tabular-nums;
    }}
    .mini-pill.pos {{ color: #6ee7b7; border-color: rgba(52,211,153,0.38); background: rgba(52,211,153,0.1); }}
    .mini-pill.neg {{ color: #fca5a5; border-color: rgba(248,113,113,0.4); background: rgba(248,113,113,0.11); }}
    .mini-pill.muted {{ color: var(--muted); }}
    .toolbar {{
      display: flex; flex-wrap: wrap; gap: 9px; justify-content: space-between; align-items: center;
      margin-bottom: 12px;
    }}
    .filter-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    button.chip {{
      background: var(--surface-2); color: var(--text-2); border: 1px solid var(--border);
      border-radius: 999px; padding: 6px 12px; font-size: 0.77rem; font-weight: 600;
      cursor: pointer; font-family: var(--sans); font-variant-numeric: tabular-nums;
    }}
    button.chip:hover {{ border-color: var(--border-strong); color: var(--text); }}
    button.chip.active {{ background: rgba(45,212,191,0.14); border-color: rgba(45,212,191,0.45); color: #99f6e4; }}
    .search-input {{
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 11px; font-size: 0.80rem; font-family: var(--sans);
      min-width: 210px;
    }}
    .search-input:focus {{ outline: none; border-color: rgba(45,212,191,0.55); }}
    .calls-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 12px; }}
    .call-title {{ display: flex; align-items: center; gap: 7px; flex-wrap: wrap; font-size: 1.03rem; }}
    .sector-chip {{ font-size: 0.70rem; color: var(--muted); background: var(--surface-2); border: 1px solid var(--border); border-radius: 999px; padding: 1px 7px; }}
    .call-spot {{ font-family: var(--mono); font-size: 1.18rem; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
    .rr-note {{ font-size: 0.74rem; color: var(--muted); font-weight: 600; }}
    .conf-row {{ margin-bottom: 9px; font-size: 0.75rem; color: var(--muted); }}
    .conf-row strong {{ color: var(--text-2); font-variant-numeric: tabular-nums; }}
    .conf-track {{ height: 6px; border-radius: 999px; background: var(--surface-3); overflow: hidden; margin-top: 4px; }}
    .conf-fill {{ height: 100%; border-radius: 999px; }}
    .range-wrap {{ margin: 9px 0 6px 0; }}
    .range-labels {{ display: flex; justify-content: space-between; font-size: 0.71rem; font-family: var(--mono); color: var(--muted); margin-bottom: 5px; font-variant-numeric: tabular-nums; }}
    .lbl-sup {{ color: #6ee7b7; }}
    .lbl-spot {{ color: var(--text); font-weight: 700; }}
    .lbl-res {{ color: #fca5a5; }}
    .range-track {{ position: relative; height: 7px; border-radius: 999px; background: linear-gradient(90deg, rgba(52,211,153,0.28), rgba(45,212,191,0.18), rgba(248,113,113,0.28)); border: 1px solid var(--border); }}
    .range-dot {{ position: absolute; top: 50%; width: 12px; height: 12px; border-radius: 50%; background: var(--text); border: 2px solid var(--bg); transform: translate(-50%, -50%); }}
    .options-meta {{ font-size: 0.73rem; color: var(--muted); font-family: var(--mono); margin-bottom: 7px; font-variant-numeric: tabular-nums; }}
    .reasons-list {{ margin: 7px 0 9px 17px; padding: 0; font-size: 0.80rem; color: var(--text-2); }}
    .reasons-list li {{ margin-bottom: 4px; }}
    .caution-box {{
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 7px 10px; font-size: 0.77rem; color: var(--muted);
    }}
    .caution-box strong {{ color: var(--amber); }}
    details.math-details {{
      margin-top: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    details.math-details[open] {{
      border-color: rgba(45,212,191,0.34);
    }}
    summary.math-summary {{
      cursor: pointer;
      list-style: none;
      padding: 8px 11px;
      font-size: 0.76rem;
      font-weight: 650;
      color: var(--accent);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      user-select: none;
    }}
    summary.math-summary::-webkit-details-marker {{ display: none; }}
    summary.math-summary::after {{
      content: "▸";
      font-size: 0.78rem;
      color: var(--muted);
      transition: transform 0.14s ease;
    }}
    details.math-details[open] > summary.math-summary::after {{
      content: "▾";
      color: var(--accent);
    }}
    summary.math-summary:hover {{ background: rgba(255,255,255,0.03); }}
    .math-body {{
      padding: 10px 12px 12px 12px;
      border-top: 1px solid var(--border);
      background: rgba(9,10,12,0.42);
      display: flex;
      flex-direction: column;
      gap: 9px;
      font-size: 0.75rem;
    }}
    .math-block {{ display: flex; flex-direction: column; gap: 4px; }}
    .math-label {{
      font-size: 0.66rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
    }}
    .math-text {{ margin: 0; color: var(--text-2); line-height: 1.45; }}
    .math-tbl-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      margin-top: 3px;
    }}
    table.math-levels-tbl {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.72rem;
      font-variant-numeric: tabular-nums;
    }}
    table.math-levels-tbl th,
    table.math-levels-tbl td {{
      padding: 5px 7px;
      border-bottom: 1px solid rgba(255,255,255,0.05);
      text-align: left;
      vertical-align: top;
    }}
    table.math-levels-tbl th {{
      font-size: 0.64rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      background: var(--surface-2);
    }}
    table.math-levels-tbl tr:last-child td {{ border-bottom: none; }}
    table.math-levels-tbl th.num,
    table.math-levels-tbl td.num {{ text-align: right; white-space: nowrap; }}
    .math-method {{ color: var(--muted); font-size: 0.69rem; }}
    .math-kind-dot {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      margin-right: 5px;
      vertical-align: middle;
    }}
    .math-kind-resistance {{ background: var(--red); }}
    .math-kind-spot {{ background: var(--accent); }}
    .math-kind-fair {{ background: var(--amber); }}
    .math-kind-support {{ background: var(--green); }}
    .math-formula-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 9px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .math-formula-name {{ font-weight: 650; color: var(--text); font-size: 0.73rem; }}
    .math-formula-expr {{
      display: block;
      font-family: var(--mono);
      font-size: 0.69rem;
      color: #99f6e4;
      background: rgba(45,212,191,0.06);
      border: 1px solid rgba(45,212,191,0.16);
      border-radius: 5px;
      padding: 3px 6px;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .math-formula-calc {{ font-family: var(--mono); font-size: 0.69rem; color: var(--text-2); line-height: 1.4; word-break: break-word; }}
    .math-caveat {{
      padding: 6px 8px;
      border-radius: 7px;
      border: 1px solid rgba(251,191,36,0.28);
      background: rgba(251,191,36,0.07);
      color: var(--text-2);
      font-size: 0.71rem;
      line-height: 1.4;
    }}
    .math-caveat strong {{ color: var(--amber); }}
    .math-empty {{ color: var(--muted); font-style: italic; font-size: 0.72rem; }}
    .bridge-card {{ margin-top: 20px; }}
    .bridge-rules {{ margin: 10px 0 0 18px; padding: 0; font-size: 0.82rem; color: var(--text-2); }}
    .bridge-rules li {{ margin-bottom: 5px; }}
    .empty-box {{
      background: var(--surface); border: 1px dashed var(--border-strong); border-radius: 12px;
      padding: 18px; color: var(--muted); font-size: 0.86rem;
    }}
    .disclaimer {{
      margin-top: 18px; padding: 11px 14px; border-radius: 10px;
      background: rgba(255,255,255,0.02); border: 1px solid var(--border);
      font-size: 0.76rem; color: var(--muted); text-align: center;
    }}
    code {{ font-family: var(--mono); font-size: 0.84em; color: #e2e8f0; }}
    .hidden {{ display: none !important; }}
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
          <span>Calls</span>
          <span class="pill policy">0% ETFs · Solo acciones US</span>
          <span class="pill">Paper trading</span>
        </h1>
      </div>
      <div class="nav-row">
        <a id="link-panel" class="nav-btn" href="/">← Panel en Vivo</a>
        <a id="link-calls" class="nav-btn active" href="/calls">Calls</a>
        <a id="link-learn" class="nav-btn" href="/learn">Laboratorio Quant</a>
        <a id="link-api" class="nav-btn" href="/api/calls">JSON</a>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="climate-banner tone-border-{climate_tone}">
      <div>
        <span class="eyebrow">1. Clima del mercado hoy · {_e(climate.get("date") or payload.get("as_of_date") or "—")}</span>
        <div class="climate-title">{_e(climate.get("headline_es"))}</div>
        <p class="climate-desc">{_e(climate.get("explanation_es"))}</p>
        <div class="climate-pills">
          <span class="pill">{_e(climate.get("fear_label_es"))}</span>
          <span class="pill">{_e(climate.get("rates_label_es"))}</span>
          <span class="pill">{_e(climate.get("dollar_label_es"))}</span>
        </div>
      </div>
      <div class="exp-box">
        <div class="exp-head">
          <span>Exposición sugerida por el bot</span>
          <strong>{exposure_pct}%</strong>
        </div>
        <div class="exp-track">
          <div class="exp-fill tone-bg-{climate_tone}" style="width:{exposure_pct}%;"></div>
        </div>
        <div class="effect-note" style="border-top:none;padding-top:6px;">
          Lectura automática desde datos locales cacheados (sin peticiones externas).
        </div>
      </div>
    </section>

    <div class="section-head">
      <div>
        <h2>2. Oro, Materias Primas y Dólar</h2>
        <div class="section-sub">Solo señal de lectura · Nunca se compran ni se venden · Alimentan la estrategia Macro/OF/GEX</div>
      </div>
      <span class="pill">{_e(counts.get("commodities_available", 0))}/4 series activas en caché</span>
    </div>
    <section class="comm-grid">
      {comm_cards_html}
    </section>

    <div class="section-head">
      <div>
        <h2>3. Radar Multi-Acción (Lista para llevar al gráfico)</h2>
        <div class="section-sub">Haz clic en cualquier fila para abrir sus líneas horizontales exactas o pulsa Copiar para pegarlas en TradingView</div>
      </div>
      <span class="pill">{_e(counts.get("total_stocks", 0))} acciones · {_e(counts.get("held_count", 0))} en cartera paper</span>
    </div>

    <div class="toolbar">
      <div class="filter-chips" role="tablist" aria-label="Filtrar calls">
        <button type="button" class="chip active" data-filter="all">Todas ({_e(counts.get("total_stocks", 0))})</button>
        <button type="button" class="chip" data-filter="bullish">Alcistas ({_e(int(counts.get("buy_count", 0)) + int(counts.get("watch_count", 0)))})</button>
        <button type="button" class="chip" data-filter="held">En cartera ({_e(counts.get("held_count", 0))})</button>
        <button type="button" class="chip" data-filter="caution">Cautela / Evitar ({_e(int(counts.get("caution_count", 0)) + int(counts.get("avoid_count", 0)))})</button>
      </div>
      <input id="calls-search" class="search-input" type="search" placeholder="Buscar ticker o sector (ej. NVDA, Salud)..." aria-label="Buscar acción" />
    </div>

    <div class="radar-wrap">
      <table id="calls-radar-table" class="radar-table">
        <thead>
          <tr>
            <th>Acción</th>
            <th>Veredicto</th>
            <th class="num">Precio hoy</th>
            <th class="num">Suelo clave</th>
            <th class="num">Precio justo</th>
            <th class="num">Techo clave</th>
            <th>Opciones</th>
            <th>Dinero (Flujo)</th>
            <th class="num">Beneficio / Riesgo</th>
            <th>Tu gráfico</th>
          </tr>
        </thead>
        <tbody>
          {radar_rows_html}
        </tbody>
      </table>
    </div>
    <div id="radar-no-match" class="empty-box hidden" style="margin-bottom:14px;">
      No hay acciones en el radar que coincidan con ese filtro o búsqueda.
    </div>

    <section id="chart-plan-panel" class="plan-panel" aria-live="polite">
      <div class="plan-head">
        <div>
          <span class="eyebrow">Plano de líneas horizontales · Lista para tu gráfico</span>
          <div class="plan-title">
            <span id="plan-heading">Selecciona una acción o materia prima</span>
            <span id="plan-verdict" class="verdict-pill tone-muted">—</span>
          </div>
          <div id="plan-subtitle" class="plan-sub">Elige una fila del radar o pulsa Ver líneas en oro, cobre, petróleo o dólar.</div>
        </div>
        <button id="plan-copy-all" type="button" class="action-btn primary" disabled="disabled">Copiar todas las líneas</button>
      </div>
      <div id="plan-body" class="plan-grid">
        <div class="plan-svg-card">
          <div id="chart-plan-svg-wrap" class="plan-svg-wrap">
            <div class="empty-box" style="border-style:dashed;">Sin niveles cargados todavía para dibujar el plano.</div>
          </div>
          <div class="plan-legend">
            <span class="leg-item"><i class="leg-dot res"></i>Rojo = Techos (freno arriba)</span>
            <span class="leg-item"><i class="leg-dot spot"></i>Teal = Precio de hoy</span>
            <span class="leg-item"><i class="leg-dot fair"></i>Ámbar = Precio justo / medias</span>
            <span class="leg-item"><i class="leg-dot sup"></i>Verde = Suelos (apoyo abajo)</span>
          </div>
        </div>
        <div class="plan-guide-card">
          <h3 class="plan-guide-title">Guía rápida de niveles</h3>
          <p id="plan-summary" class="plan-summary">Aquí verás la explicación sencilla de cada línea horizontal.</p>
          <ul id="plan-lines-list" class="plan-lines-list"></ul>
          <label for="plan-copy-box" class="eyebrow" style="margin-bottom:4px;">Texto listo para copiar a TradingView / notas</label>
          <textarea id="plan-copy-box" class="plan-copy-box" readonly="readonly" placeholder="Sin texto disponible todavía."></textarea>
          <div id="plan-caution" class="plan-caution"></div>
          <details id="plan-math-details" class="math-details">
            <summary class="math-summary">¿Por qué esta decisión? · Soportes, resistencias y cálculo matemático</summary>
            <div id="plan-math-body" class="math-body">
              <div class="math-empty">Selecciona una acción o materia prima para ver sus reglas y fórmulas.</div>
            </div>
          </details>
        </div>
      </div>
    </section>

    <div class="section-head">
      <div>
        <h2>4. Calls Detalladas de Acciones US</h2>
        <div class="section-sub">Cada tarjeta traduce señales técnicas, dinero entrando/saliendo, niveles y opciones a lenguaje normal</div>
      </div>
      <span class="pill">{_e(counts.get("total_stocks", 0))} tarjetas</span>
    </div>

    <section id="calls-grid" class="calls-grid">
      {stock_cards_html}
    </section>
    <div id="calls-no-match" class="empty-box hidden" style="margin-top:10px;">
      No hay acciones que coincidan con ese filtro o búsqueda.
    </div>

    <section class="bridge-card">
      <span class="eyebrow">5. Conexión con el bot</span>
      <h2>{_e(bridge.get("title_es"))}</h2>
      <p class="plain-text">{_e(bridge.get("summary_plain_es"))}</p>
      <div class="tilt-row" style="margin-bottom:8px;">
        <span class="mini-pill">{_e(bridge.get("tradable_policy_es"))}</span>
        {active_tilts_html}
      </div>
      <ul class="bridge-rules">{rules_html}</ul>
    </section>

    <div class="disclaimer">{_e(payload.get("disclaimer_es"))}</div>
  </main>

  <script id="calls-chart-data" type="application/json">{chart_data_json}</script>
  <script>
    (function () {{
      function esc(val) {{
        return String(val === null || val === undefined ? "" : val)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }}

      function fmtPrice(val, symbol) {{
        const n = Number(val);
        if (!Number.isFinite(n)) return "—";
        const formatted = n.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
        return symbol === "DX-Y.NYB" ? formatted : "$" + formatted;
      }}

      function fmtDist(val, kind) {{
        if (kind === "spot") return "Hoy";
        const n = Number(val);
        if (!Number.isFinite(n)) return "—";
        return (n >= 0 ? "+" : "") + n.toFixed(1) + "%";
      }}

      function fallbackCopy(text) {{
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "readonly");
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        ta.style.top = "0";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        let ok = false;
        try {{
          ok = document.execCommand("copy");
        }} catch (_err) {{
          ok = false;
        }}
        document.body.removeChild(ta);
        return ok;
      }}

      function flashButton(btn, label) {{
        if (!btn) return;
        const orig = btn.getAttribute("data-orig-label") || btn.textContent;
        btn.setAttribute("data-orig-label", orig);
        btn.textContent = label;
        btn.classList.add("copied");
        if (btn._copyTimer) clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(function () {{
          btn.textContent = orig;
          btn.classList.remove("copied");
        }}, 1700);
      }}

      function copyText(text, btn) {{
        if (!text) return;
        if (navigator.clipboard && typeof navigator.clipboard.writeText === "function" && window.isSecureContext) {{
          navigator.clipboard.writeText(text).then(function () {{
            flashButton(btn, "Copiado");
          }}).catch(function () {{
            flashButton(btn, fallbackCopy(text) ? "Copiado" : "Selecciona");
          }});
          return;
        }}
        const ok = fallbackCopy(text);
        if (!ok && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {{
          navigator.clipboard.writeText(text).then(function () {{
            flashButton(btn, "Copiado");
          }}).catch(function () {{
            flashButton(btn, "Selecciona");
          }});
          return;
        }}
        flashButton(btn, ok ? "Copiado" : "Selecciona");
      }}

      const tokenParam = new URLSearchParams(window.location.search).get("token") || "";
      if (tokenParam) {{
        const enc = encodeURIComponent(tokenParam);
        const lp = document.getElementById("link-panel");
        const lc = document.getElementById("link-calls");
        const ll = document.getElementById("link-learn");
        const la = document.getElementById("link-api");
        if (lp) lp.href = "/?token=" + enc;
        if (lc) lc.href = "/calls?token=" + enc;
        if (ll) ll.href = "/learn?token=" + enc;
        if (la) la.href = "/api/calls?token=" + enc;
      }}

      let chartStore = {{ default_key: "", items: {{}} }};
      const dataEl = document.getElementById("calls-chart-data");
      if (dataEl && dataEl.textContent) {{
        try {{
          chartStore = JSON.parse(dataEl.textContent);
        }} catch (_err) {{
          chartStore = {{ default_key: "", items: {{}} }};
        }}
      }}
      const itemsMap = chartStore.items || {{}};
      let selectedPlanKey = chartStore.default_key || "";

      const planPanel = document.getElementById("chart-plan-panel");
      const planHeading = document.getElementById("plan-heading");
      const planVerdict = document.getElementById("plan-verdict");
      const planSubtitle = document.getElementById("plan-subtitle");
      const planCopyAll = document.getElementById("plan-copy-all");
      const planSvgWrap = document.getElementById("chart-plan-svg-wrap");
      const planSummary = document.getElementById("plan-summary");
      const planLinesList = document.getElementById("plan-lines-list");
      const planCopyBox = document.getElementById("plan-copy-box");
      const planCaution = document.getElementById("plan-caution");
      const planMathBody = document.getElementById("plan-math-body");

      function renderMathDetailsBody(mb) {{
        const data = mb && typeof mb === "object" ? mb : {{}};
        const decisionRule = String(data.decision_rule_es || "Sin regla registrada.");
        const srSummary = String(data.support_resistance_es || "Sin resumen de niveles.");
        const levels = Array.isArray(data.levels_summary) ? data.levels_summary : [];
        const formulas = Array.isArray(data.formulas) ? data.formulas : [];
        const strategyImpact = String(data.strategy_impact_es || "");
        const caveat = String(data.caveat_es || "");

        const validKinds = {{ resistance: true, spot: true, fair: true, support: true }};
        const lvlRows = levels.filter(function (lv) {{ return lv && typeof lv === "object"; }}).map(function (lv) {{
          const rawKind = String(lv.kind || "fair");
          const kind = validKinds[rawKind] ? rawKind : "fair";
          return "<tr>" +
            '<td><span class="math-kind-dot math-kind-' + kind + '"></span>' + esc(lv.label_es) + "</td>" +
            '<td class="num mono">' + esc(lv.price_str) + "</td>" +
            '<td class="num mono">' + esc(lv.dist_str) + "</td>" +
            '<td class="math-method">' + esc(lv.method_es) + "</td>" +
            "</tr>";
        }}).join("");

        const levelsHtml = lvlRows
          ? '<div class="math-tbl-wrap"><table class="math-levels-tbl">' +
            '<thead><tr><th>Nivel</th><th class="num">Precio</th><th class="num">Dist.</th><th>Origen matemático</th></tr></thead>' +
            "<tbody>" + lvlRows + "</tbody></table></div>"
          : '<div class="math-empty">Sin niveles calculables con los datos actuales.</div>';

        const formulasHtml = formulas.filter(function (fm) {{ return fm && typeof fm === "object"; }}).map(function (fm) {{
          return '<div class="math-formula-card">' +
            '<div class="math-formula-name">' + esc(fm.name_es) + "</div>" +
            '<code class="math-formula-expr">' + esc(fm.formula) + "</code>" +
            '<div class="math-formula-calc">' + esc(fm.calculation_es) + "</div>" +
            "</div>";
        }}).join("") || '<div class="math-empty">Sin fórmulas activas con datos faltantes.</div>';

        let out = '<div class="math-block"><span class="math-label">Regla exacta que disparó el veredicto</span>' +
          '<p class="math-text">' + esc(decisionRule) + "</p></div>" +
          '<div class="math-block"><span class="math-label">Soportes y resistencias</span>' +
          '<p class="math-text">' + esc(srSummary) + "</p>" + levelsHtml + "</div>" +
          '<div class="math-block"><span class="math-label">Fórmulas aplicadas con datos reales</span>' + formulasHtml + "</div>";
        if (strategyImpact) {{
          out += '<div class="math-block"><span class="math-label">Impacto en la estrategia</span>' +
            '<p class="math-text">' + esc(strategyImpact) + "</p></div>";
        }}
        if (caveat) {{
          out += '<div class="math-caveat"><strong>Límite / Supuesto:</strong> ' + esc(caveat) + "</div>";
        }}
        return out;
      }}

      function kindColor(kind) {{
        if (kind === "resistance") return "#f87171";
        if (kind === "spot") return "#2dd4bf";
        if (kind === "fair") return "#fbbf24";
        if (kind === "support") return "#34d399";
        return "#7c8596";
      }}

      function renderPriceLadderSvg(item) {{
        const lines = Array.isArray(item.chart_lines) ? item.chart_lines.filter(function (ln) {{
          return ln && Number.isFinite(Number(ln.price));
        }}) : [];
        if (!lines.length) {{
          return '<div class="empty-box" style="border-style:dashed;">Este activo aún no tiene niveles horizontales suficientes.</div>';
        }}

        const w = 680;
        const padTop = 28;
        const padBottom = 26;
        const plotLeft = 18;
        const plotRight = 328;
        const labelX = 342;
        const minGap = 21;
        const h = Math.max(270, lines.length * 29 + padTop + padBottom);
        const plotH = h - padTop - padBottom;

        const prices = lines.map(function (ln) {{ return Number(ln.price); }});
        const minP = Math.min.apply(null, prices);
        const maxP = Math.max.apply(null, prices);
        const span = maxP - minP;

        const placed = lines.map(function (ln, idx) {{
          const p = Number(ln.price);
          const ratio = span > 1e-9 ? (maxP - p) / span : (lines.length > 1 ? idx / (lines.length - 1) : 0.5);
          const lineY = padTop + ratio * plotH;
          return {{
            ln: ln,
            price: p,
            lineY: lineY,
            labelY: lineY
          }};
        }});

        placed.sort(function (a, b) {{
          return a.lineY - b.lineY || b.price - a.price;
        }});

        for (let i = 1; i < placed.length; i += 1) {{
          if (placed[i].labelY - placed[i - 1].labelY < minGap) {{
            placed[i].labelY = placed[i - 1].labelY + minGap;
          }}
        }}
        const maxAllowedY = h - padBottom;
        if (placed[placed.length - 1].labelY > maxAllowedY) {{
          placed[placed.length - 1].labelY = maxAllowedY;
          for (let i = placed.length - 2; i >= 0; i -= 1) {{
            if (placed[i + 1].labelY - placed[i].labelY < minGap) {{
              placed[i].labelY = placed[i + 1].labelY - minGap;
            }}
          }}
        }}
        if (placed[0].labelY < padTop) {{
          const shift = padTop - placed[0].labelY;
          placed.forEach(function (pt) {{ pt.labelY += shift; }});
        }}

        let svgBody = '<rect x="' + plotLeft + '" y="' + (padTop - 12) + '" width="' + (plotRight - plotLeft) + '" height="' + (plotH + 24) + '" rx="8" fill="rgba(255,255,255,0.02)" stroke="rgba(255,255,255,0.06)" />';

        placed.forEach(function (pt) {{
          const ln = pt.ln;
          const kind = String(ln.kind || "fair");
          const color = kindColor(kind);
          const isSpot = kind === "spot";
          const yL = pt.lineY.toFixed(1);
          const yT = pt.labelY.toFixed(1);
          const dash = isSpot ? "" : ' stroke-dasharray="5 4"';
          const sw = isSpot ? "2.4" : "1.5";
          const priceStr = fmtPrice(pt.price, item.symbol);
          const distStr = fmtDist(ln.dist_pct, kind);

          if (isSpot) {{
            svgBody += '<rect x="' + (plotLeft + 1) + '" y="' + (pt.lineY - 8).toFixed(1) + '" width="' + (plotRight - plotLeft - 2) + '" height="16" fill="rgba(45,212,191,0.09)" />';
          }}
          svgBody += '<line x1="' + plotLeft + '" y1="' + yL + '" x2="' + plotRight + '" y2="' + yL + '" stroke="' + color + '" stroke-width="' + sw + '"' + dash + ' />';
          svgBody += '<circle cx="' + plotRight + '" cy="' + yL + '" r="' + (isSpot ? "3.8" : "2.6") + '" fill="' + color + '" />';
          if (Math.abs(pt.labelY - pt.lineY) > 1.0) {{
            svgBody += '<polyline fill="none" stroke="' + color + '" stroke-opacity="0.6" stroke-width="1" points="' + plotRight + ',' + yL + ' ' + (plotRight + 6) + ',' + yL + ' ' + (labelX - 4) + ',' + yT + '" />';
          }} else {{
            svgBody += '<line x1="' + plotRight + '" y1="' + yL + '" x2="' + (labelX - 4) + '" y2="' + yT + '" stroke="' + color + '" stroke-opacity="0.6" stroke-width="1" />';
          }}
          const textWeight = isSpot ? "700" : "600";
          svgBody += '<text x="' + labelX + '" y="' + (pt.labelY + 4).toFixed(1) + '" fill="' + color + '" font-size="11.2" font-weight="' + textWeight + '" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">' + esc(priceStr) + ' (' + esc(distStr) + ')</text>';
          svgBody += '<text x="' + (labelX + 144) + '" y="' + (pt.labelY + 4).toFixed(1) + '" fill="' + (isSpot ? "#f3f4f6" : "#c5cbd6") + '" font-size="11" font-weight="' + (isSpot ? "700" : "500") + '" font-family="-apple-system, BlinkMacSystemFont, Inter, system-ui, sans-serif">' + esc(String(ln.label_es || "")) + '</text>';
        }});

        return '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="Plano de niveles horizontales para ' + esc(item.symbol) + '">' + svgBody + '</svg>';
      }}

      function selectPlan(key, shouldScroll) {{
        const item = itemsMap[key];
        if (!item) return;
        selectedPlanKey = key;

        document.querySelectorAll("#calls-radar-table tbody tr.radar-row").forEach(function (tr) {{
          tr.classList.toggle("active-row", tr.getAttribute("data-plan-key") === key);
        }});
        document.querySelectorAll("article.comm-card[data-plan-card]").forEach(function (card) {{
          card.classList.toggle("plan-active", card.getAttribute("data-plan-card") === key);
        }});

        if (planHeading) {{
          planHeading.textContent = item.symbol + " · Plano de líneas horizontales para llevar a TradingView / tu gráfico";
        }}
        if (planVerdict) {{
          planVerdict.textContent = item.verdict_es || "—";
          planVerdict.className = "verdict-pill tone-" + (item.tone || "muted");
        }}
        if (planSubtitle) {{
          planSubtitle.textContent = (item.subtitle_es ? item.subtitle_es + " · " : "") + (item.unit_note_es || "");
        }}
        if (planCopyAll) {{
          planCopyAll.disabled = !item.copy_text_es;
        }}
        if (planSvgWrap) {{
          planSvgWrap.innerHTML = renderPriceLadderSvg(item);
        }}
        if (planSummary) {{
          planSummary.textContent = item.summary_plain_es || "";
        }}
        if (planLinesList) {{
          const listHtml = (Array.isArray(item.chart_lines) ? item.chart_lines : []).map(function (ln) {{
            const k = String(ln.kind || "fair");
            const color = kindColor(k);
            return '<li>' +
              '<span style="width:9px;height:9px;border-radius:50%;display:inline-block;background:' + color + ';"></span>' +
              '<div><strong>' + esc(ln.label_es) + '</strong><span class="pl-note">' + esc(ln.note_es) + '</span></div>' +
              '<div class="pl-price" style="color:' + color + ';">' + esc(fmtPrice(ln.price, item.symbol)) +
              '<span class="pl-dist">' + esc(fmtDist(ln.dist_pct, k)) + '</span></div>' +
              '</li>';
          }}).join("");
          planLinesList.innerHTML = listHtml || '<li><span></span><div class="pl-note">Sin líneas disponibles.</div><span>—</span></li>';
        }}
        if (planCopyBox) {{
          planCopyBox.value = item.copy_text_es || "";
        }}
        if (planCaution) {{
          planCaution.innerHTML = item.caution_plain_es
            ? "<strong>Ojo:</strong> " + esc(item.caution_plain_es)
            : "";
        }}
        if (planMathBody) {{
          planMathBody.innerHTML = renderMathDetailsBody(item.math_breakdown);
        }}
        if (shouldScroll && planPanel && typeof planPanel.scrollIntoView === "function") {{
          planPanel.scrollIntoView({{ behavior: "smooth", block: "start" }});
        }}
      }}

      if (planCopyAll) {{
        planCopyAll.addEventListener("click", function () {{
          const item = itemsMap[selectedPlanKey];
          if (item && item.copy_text_es) {{
            copyText(item.copy_text_es, planCopyAll);
          }}
        }});
      }}

      document.querySelectorAll("[data-plan-key]").forEach(function (el) {{
        if (el.tagName === "BUTTON") {{
          el.addEventListener("click", function (ev) {{
            ev.stopPropagation();
            const k = el.getAttribute("data-plan-key") || "";
            if (k) selectPlan(k, true);
          }});
        }} else if (el.tagName === "TR") {{
          el.addEventListener("click", function () {{
            const k = el.getAttribute("data-plan-key") || "";
            if (k) selectPlan(k, false);
          }});
        }}
      }});

      document.querySelectorAll("[data-copy-key]").forEach(function (btn) {{
        btn.addEventListener("click", function (ev) {{
          ev.stopPropagation();
          const k = btn.getAttribute("data-copy-key") || "";
          const item = itemsMap[k];
          if (item && item.copy_text_es) {{
            copyText(item.copy_text_es, btn);
          }}
        }});
      }});

      if (selectedPlanKey && itemsMap[selectedPlanKey]) {{
        selectPlan(selectedPlanKey, false);
      }}

      let activeFilter = "all";
      const chips = document.querySelectorAll("button.chip[data-filter]");
      const searchEl = document.getElementById("calls-search");
      const cards = document.querySelectorAll("#calls-grid article.call-card");
      const radarRows = document.querySelectorAll("#calls-radar-table tbody tr.radar-row");
      const noMatch = document.getElementById("calls-no-match");
      const radarNoMatch = document.getElementById("radar-no-match");

      function matchesCurrentFilter(el, q) {{
        const grp = el.getAttribute("data-group") || "";
        const held = el.getAttribute("data-held") === "1";
        const sym = el.getAttribute("data-sym") || "";
        const sec = el.getAttribute("data-sector") || "";
        const okGroup = (
          activeFilter === "all" ||
          (activeFilter === "bullish" && grp === "bullish") ||
          (activeFilter === "caution" && grp === "caution") ||
          (activeFilter === "held" && held)
        );
        const okQuery = !q || sym.indexOf(q) !== -1 || sec.indexOf(q) !== -1;
        return okGroup && okQuery;
      }}

      function applyFilter() {{
        const q = (searchEl ? searchEl.value : "").trim().toLowerCase();
        let shownCards = 0;
        cards.forEach(function (card) {{
          const visible = matchesCurrentFilter(card, q);
          card.classList.toggle("hidden", !visible);
          if (visible) shownCards += 1;
        }});
        let shownRows = 0;
        radarRows.forEach(function (row) {{
          const visible = matchesCurrentFilter(row, q);
          row.classList.toggle("hidden", !visible);
          if (visible) shownRows += 1;
        }});
        if (noMatch) {{
          noMatch.classList.toggle("hidden", cards.length === 0 || shownCards > 0);
        }}
        if (radarNoMatch) {{
          radarNoMatch.classList.toggle("hidden", radarRows.length === 0 || shownRows > 0);
        }}
      }}

      chips.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          activeFilter = btn.getAttribute("data-filter") || "all";
          chips.forEach(function (b) {{ b.classList.toggle("active", b === btn); }});
          applyFilter();
        }});
      }});
      if (searchEl) {{
        searchEl.addEventListener("input", applyFilter);
      }}
    }})();
  </script>
</body>
</html>"""
