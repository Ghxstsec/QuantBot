"""Self-contained responsive HTML report generator for backtest & live paper trading."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbot.broker import LocalPaperBroker, get_process_ram_mb
from quantbot.config import TARGET_HURDLE_CAGR, StrategyConfig


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{decimals}f}"


def _fmt_usd(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"${val:,.2f}"


def _extract_series_pair(
    raw: Any,
) -> tuple[list[str], list[float]]:
    """Normalize a series stored as list[dict], dict[date, val], or list[float]."""
    if isinstance(raw, dict):
        if "dates" in raw and ("values" in raw or "equity" in raw):
            vals = raw["values"] if "values" in raw else raw["equity"]
            return [str(d) for d in raw["dates"]], [float(v) for v in vals]
        items = sorted(raw.items(), key=lambda kv: str(kv[0]))
        return [str(k) for k, _ in items], [float(v) for _, v in items]
    if isinstance(raw, list) and raw:
        if isinstance(raw[0], dict):
            dates = [str(item.get("date", item.get("timestamp", i))) for i, item in enumerate(raw)]
            vals = [float(item.get("value", item.get("equity", 0.0))) for item in raw]
            return dates, vals
        return [str(i) for i in range(len(raw))], [float(v) for v in raw]
    return [], []


def _downsample(dates: list[str], *series_list: list[float], max_points: int = 220) -> tuple[list[str], list[list[float]]]:
    """Uniformly downsample aligned series for crisp lightweight SVG rendering."""
    n = len(dates)
    if n <= max_points or n == 0:
        return dates, [list(s) for s in series_list]
    step = (n - 1) / float(max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)})
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    out_dates = [dates[i] for i in idxs]
    out_series = [[s[i] for i in idxs if i < len(s)] for s in series_list]
    return out_dates, out_series


def _compute_drawdown_series(equity: list[float]) -> list[float]:
    peak = 0.0
    dd: list[float] = []
    for val in equity:
        peak = max(peak, val)
        dd.append((val / peak - 1.0) if peak > 0 else 0.0)
    return dd


def _derive_hurdle_and_stress(
    dates: list[str],
    base_equity: list[float],
    initial_capital: float,
    drag_annual: float,
) -> tuple[list[float], list[float]]:
    """Derive 10% CAGR hurdle and -2.5%/yr survivorship stress series if absent."""
    n = len(base_equity)
    if n == 0:
        return [], []
    try:
        d0 = datetime.fromisoformat(dates[0][:10])
        elapsed_years = [
            max(0.0, (datetime.fromisoformat(d[:10]) - d0).days / 365.25)
            for d in dates
        ]
    except Exception:
        elapsed_years = [i / 252.0 for i in range(n)]

    hurdle = [initial_capital * ((1.0 + TARGET_HURDLE_CAGR) ** yr) for yr in elapsed_years]
    stress = [
        eq * ((1.0 - drag_annual) ** yr) for eq, yr in zip(base_equity, elapsed_years)
    ]
    return hurdle, stress


def _polyline_points(
    values: list[float],
    x0: float,
    y0: float,
    width: float,
    height: float,
    ymin: float,
    ymax: float,
) -> str:
    n = len(values)
    if n == 0:
        return ""
    span = ymax - ymin if ymax > ymin else 1.0
    pts: list[str] = []
    for i, v in enumerate(values):
        x = x0 + (width * i / max(1, n - 1))
        y = y0 + height - ((v - ymin) / span) * height
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def _render_equity_svg(
    dates: list[str],
    curves: list[tuple[str, list[float], str]],
    initial_capital: float = 3_000.0,
    height: int = 260,
) -> str:
    w, h = 700, height
    valid_curves = [(label, vals, color) for label, vals, color in curves if vals]
    pad_t = 44 if len(valid_curves) > 6 else (38 if len(valid_curves) > 4 else 28)
    pad_l, pad_r, pad_b = 62, 18, 32
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    if not valid_curves or not dates:
        return (
            f'<svg viewBox="0 0 {w} {h}" height="{h}" '
            f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Equity Curve">'
            f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" '
            f'fill="var(--muted, #64748b)" font-size="13">Run backtest to populate ${initial_capital:,.0f} equity curves</text>'
            f"</svg>"
        )

    min_len = min([len(dates)] + [len(v) for _, v, _ in valid_curves])
    dates = dates[:min_len]
    aligned = [(lbl, vals[:min_len], col) for lbl, vals, col in valid_curves]
    ds_dates, ds_lists = _downsample(dates, *[v for _, v, _ in aligned], max_points=220)
    aligned = [(aligned[i][0], ds_lists[i], aligned[i][2]) for i in range(len(aligned))]

    all_vals = [v for _, vals, _ in aligned for v in vals if math.isfinite(v)]
    ymin = min(all_vals) * 0.95
    ymax = max(all_vals) * 1.05
    if ymax <= ymin:
        ymax = ymin + 1000.0

    parts = [
        f'<svg viewBox="0 0 {w} {h}" height="{h}" '
        f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Equity Growth Comparison">'
    ]

    # Gridlines & Y labels
    for step in range(5):
        frac = step / 4.0
        yv = ymin + (ymax - ymin) * frac
        yp = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="var(--border, rgba(148,163,184,0.28))" stroke-dasharray="3,3" />'
        )
        y_lbl = f"${yv:,.0f}" if ymax < 20_000.0 else f"${yv / 1000.0:,.0f}k"
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="var(--muted, #64748b)" font-size="10" font-family="var(--font-mono, monospace)">'
            f"{y_lbl}</text>"
        )

    # X axis labels
    if len(ds_dates) >= 2:
        for idx, anchor in ((0, "start"), (len(ds_dates) // 2, "middle"), (len(ds_dates) - 1, "end")):
            xp = pad_l + (plot_w * idx / max(1, len(ds_dates) - 1))
            parts.append(
                f'<text x="{xp:.1f}" y="{h - 10}" text-anchor="{anchor}" '
                f'fill="var(--muted, #64748b)" font-size="10" font-family="var(--font-mono, monospace)">'
                f"{html.escape(ds_dates[idx][:10])}</text>"
            )

    # Series polylines
    for _idx, (label, vals, color) in enumerate(aligned):
        pts = _polyline_points(vals, pad_l, pad_t, plot_w, plot_h, ymin, ymax)
        dash = ' stroke-dasharray="5,4"' if "Hurdle" in label or "Stress" in label else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.0"{dash} points="{pts}" />'
        )

    # Legend strip at top (auto-wraps cleanly for multi-strategy views)
    lx = float(pad_l)
    ly = 12.0
    for label, _, color in aligned:
        item_w = max(92.0, len(label) * 6.0 + 26.0)
        if lx + item_w > w - pad_r:
            lx = float(pad_l)
            ly += 14.0
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 4:.1f}" width="11" height="3" fill="{color}" />')
        parts.append(
            f'<text x="{lx + 15:.1f}" y="{ly:.1f}" fill="var(--foreground, #0f172a)" font-size="10">'
            f"{html.escape(label)}</text>"
        )
        lx += item_w

    parts.append("</svg>")
    return "".join(parts)


def _render_drawdown_svg(
    dates: list[str],
    strat_dd: list[float],
    bench_dd: list[float],
) -> str:
    w, h = 700, 220
    pad_l, pad_r, pad_t, pad_b = 54, 18, 26, 32
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    if not dates or not strat_dd:
        return (
            f'<svg viewBox="0 0 {w} {h}" height="{h}" '
            f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Drawdown Chart">'
            f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" '
            f'fill="var(--muted, #64748b)" font-size="13">No drawdown series available</text>'
            f"</svg>"
        )

    series_to_ds = [strat_dd]
    if bench_dd:
        min_len = min(len(dates), len(strat_dd), len(bench_dd))
        series_to_ds = [strat_dd[:min_len], bench_dd[:min_len]]
    else:
        min_len = min(len(dates), len(strat_dd))
        series_to_ds = [strat_dd[:min_len]]
    dates = dates[:min_len]
    ds_dates, ds_lists = _downsample(dates, *series_to_ds, max_points=220)
    s_dd = ds_lists[0]
    b_dd = ds_lists[1] if len(ds_lists) > 1 else []

    ymin = min([-0.05] + s_dd + b_dd) * 1.1
    ymax = 0.0

    parts = [
        f'<svg viewBox="0 0 {w} {h}" height="{h}" '
        f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Drawdown Comparison">'
    ]

    for step in range(4):
        frac = step / 3.0
        yv = ymin + (ymax - ymin) * frac
        yp = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            f'stroke="var(--border, rgba(148,163,184,0.28))" stroke-dasharray="3,3" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="var(--muted, #64748b)" font-size="10" font-family="var(--font-mono, monospace)">'
            f"{yv * 100.0:.0f}%</text>"
        )

    if len(ds_dates) >= 2:
        for idx, anchor in ((0, "start"), (len(ds_dates) // 2, "middle"), (len(ds_dates) - 1, "end")):
            xp = pad_l + (plot_w * idx / max(1, len(ds_dates) - 1))
            parts.append(
                f'<text x="{xp:.1f}" y="{h - 8}" text-anchor="{anchor}" '
                f'fill="var(--muted, #64748b)" font-size="10" font-family="var(--font-mono, monospace)">'
                f"{html.escape(ds_dates[idx][:10])}</text>"
            )

    if b_dd:
        b_pts = _polyline_points(b_dd, pad_l, pad_t, plot_w, plot_h, ymin, ymax)
        parts.append(
            f'<polyline fill="none" stroke="var(--chart-2, #64748b)" stroke-width="1.8" points="{b_pts}" />'
        )

    s_pts = _polyline_points(s_dd, pad_l, pad_t, plot_w, plot_h, ymin, ymax)
    area_pts = f"{pad_l},{pad_t} {s_pts} {pad_l + plot_w:.1f},{pad_t}"
    parts.append(
        f'<polygon fill="var(--destructive, #ef4444)" fill-opacity="0.14" points="{area_pts}" />'
    )
    parts.append(
        f'<polyline fill="none" stroke="var(--destructive, #ef4444)" stroke-width="2.0" points="{s_pts}" />'
    )

    # Legend
    parts.append('<rect x="54" y="8" width="12" height="3" fill="var(--destructive, #ef4444)" />')
    parts.append('<text x="70" y="13" fill="var(--foreground, #0f172a)" font-size="10.5">Strategy DD</text>')
    if b_dd:
        parts.append('<rect x="160" y="8" width="12" height="3" fill="var(--chart-2, #64748b)" />')
        parts.append('<text x="176" y="13" fill="var(--foreground, #0f172a)" font-size="10.5">S&amp;P 500 DD</text>')

    parts.append("</svg>")
    return "".join(parts)


def _render_annual_bars_svg(
    strat_annual: dict[str, float],
    bench_annual: dict[str, float],
) -> str:
    w, h = 700, 260
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    years = sorted(set(strat_annual.keys()) | set(bench_annual.keys()))
    if not years:
        years = [str(y) for y in range(2018, 2027)]
        return (
            f'<svg viewBox="0 0 {w} {h}" height="{h}" '
            f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Annual Returns">'
            f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" '
            f'fill="var(--muted, #64748b)" font-size="13">Run backtest to populate 2018–2026 annual returns</text>'
            f"</svg>"
        )

    vals = [strat_annual.get(y, 0.0) for y in years] + [bench_annual.get(y, 0.0) for y in years] + [0.10, -0.10]
    ymin = min(vals) * 1.15
    ymax = max(vals) * 1.15
    if ymin > -0.05:
        ymin = -0.05
    if ymax < 0.15:
        ymax = 0.15
    span = ymax - ymin

    def y_px(v: float) -> float:
        return pad_t + plot_h - ((v - ymin) / span) * plot_h

    zero_y = y_px(0.0)
    hurdle_y = y_px(TARGET_HURDLE_CAGR)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" height="{h}" '
        f'style="width:100%;height:{h}px;display:block;" role="img" aria-label="Annual Returns Grouped Bar">'
    ]

    for tick in (-0.20, 0.0, 0.10, 0.20, 0.40):
        if ymin <= tick <= ymax:
            yp = y_px(tick)
            parts.append(
                f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
                f'stroke="var(--border, rgba(148,163,184,0.28))" stroke-dasharray="3,3" />'
            )
            parts.append(
                f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
                f'fill="var(--muted, #64748b)" font-size="10" font-family="var(--font-mono, monospace)">'
                f"{tick * 100:.0f}%</text>"
            )

    # Zero baseline & 10% target dashed line
    parts.append(
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" '
        f'stroke="var(--muted, #64748b)" stroke-width="1" />'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{hurdle_y:.1f}" x2="{w - pad_r}" y2="{hurdle_y:.1f}" '
        f'stroke="var(--warning, #d97706)" stroke-width="1.6" stroke-dasharray="6,4" />'
    )

    group_w = plot_w / max(1, len(years))
    bar_w = min(22.0, group_w * 0.34)
    for i, yr in enumerate(years):
        cx = pad_l + (i + 0.5) * group_w
        s_val = strat_annual.get(yr, 0.0)
        b_val = bench_annual.get(yr, 0.0)

        for offset, val, color in (
            (-bar_w - 1.5, s_val, "var(--chart-1, #2563eb)"),
            (1.5, b_val, "var(--chart-2, #64748b)"),
        ):
            top_y = y_px(max(0.0, val))
            bot_y = y_px(min(0.0, val))
            bh = max(1.0, bot_y - top_y)
            parts.append(
                f'<rect x="{cx + offset:.1f}" y="{top_y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="2" fill="{color}" />'
            )

        parts.append(
            f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" '
            f'fill="var(--muted, #64748b)" font-size="10.5" font-family="var(--font-mono, monospace)">'
            f"{html.escape(yr)}</text>"
        )

    # Legend
    parts.append('<rect x="54" y="8" width="10" height="10" rx="2" fill="var(--chart-1, #2563eb)" />')
    parts.append('<text x="68" y="16" fill="var(--foreground, #0f172a)" font-size="10.5">Strategy</text>')
    parts.append('<rect x="132" y="8" width="10" height="10" rx="2" fill="var(--chart-2, #64748b)" />')
    parts.append('<text x="146" y="16" fill="var(--foreground, #0f172a)" font-size="10.5">S&amp;P 500</text>')
    parts.append('<line x1="214" y1="13" x2="232" y2="13" stroke="var(--warning, #d97706)" stroke-width="2" stroke-dasharray="4,3" />')
    parts.append('<text x="237" y="16" fill="var(--foreground, #0f172a)" font-size="10.5">10% Target</text>')

    parts.append("</svg>")
    return "".join(parts)


def _normalize_metrics_payload(raw: dict[str, Any], config: StrategyConfig) -> dict[str, Any]:
    """Extract normalized metrics rows, annual returns, and equity/drawdown series."""
    if not raw:
        return {
            "base": {},
            "benchmark": {},
            "rows": [],
            "dates": [],
            "base_eq": [],
            "bench_eq": [],
            "hurdle_eq": [],
            "stress_eq": [],
            "strat_dd": [],
            "bench_dd": [],
            "strat_annual": {},
            "bench_annual": {},
        }

    # Support nested {"metrics": {...}, "curves": {...}} or flat dict
    metrics_src = raw.get("metrics", raw)
    base = (
        metrics_src.get("base")
        or metrics_src.get("strategy")
        or metrics_src.get("full_sample")
        or raw.get("base")
        or {}
    )
    benchmark = (
        metrics_src.get("benchmark_sp500")
        or metrics_src.get("benchmark")
        or metrics_src.get("sp500")
        or raw.get("benchmark")
        or {}
    )

    rows: list[dict[str, Any]] = []
    if isinstance(raw.get("scenarios"), list):
        rows.extend(raw["scenarios"])
    elif isinstance(raw.get("comparison"), list):
        rows.extend(raw["comparison"])
    else:
        for key in (
            "base",
            "strategy",
            "full_sample",
            "static_no_learning",
            "wf_2018_2021",
            "wf_2022_2026",
            "walk_forward",
            "walk_forward_oos",
            "oos",
            "stress_slippage",
            "stress_20bps",
            "stress_survivorship",
            "survivorship_stress",
            "equal_weight_stocks",
            "benchmark_sp500",
            "benchmark",
            "sp500",
            "hurdle_10pct",
        ):
            item = metrics_src.get(key) or raw.get(key)
            if isinstance(item, dict) and "cagr" in item:
                if item not in rows:
                    rows.append(item)

    curves = raw.get("curves") or raw.get("equity_curves") or raw.get("series") or {}
    dates: list[str] = []
    base_eq: list[float] = []
    bench_eq: list[float] = []
    hurdle_eq: list[float] = []
    stress_eq: list[float] = []

    if isinstance(curves, dict):
        if "dates" in curves:
            dates = [str(d) for d in curves["dates"]]
            base_eq = [float(v) for v in (curves.get("strategy") or curves.get("base") or [])]
            bench_eq = [
                float(v)
                for v in (
                    curves.get("benchmark_sp500")
                    or curves.get("benchmark")
                    or curves.get("sp500")
                    or []
                )
            ]
            hurdle_eq = [float(v) for v in (curves.get("hurdle_10pct") or curves.get("hurdle") or [])]
            stress_eq = [
                float(v)
                for v in (
                    curves.get("survivorship_stress")
                    or curves.get("stress_survivorship")
                    or curves.get("stress")
                    or []
                )
            ]
        else:
            d1, base_eq = _extract_series_pair(curves.get("base") or curves.get("strategy"))
            d2, bench_eq = _extract_series_pair(
                curves.get("benchmark_sp500") or curves.get("benchmark") or curves.get("sp500")
            )
            d3, hurdle_eq = _extract_series_pair(curves.get("hurdle_10pct") or curves.get("hurdle"))
            d4, stress_eq = _extract_series_pair(
                curves.get("survivorship_stress") or curves.get("stress_survivorship")
            )
            dates = d1 or d2 or d3 or d4

    if dates and base_eq and (not hurdle_eq or not stress_eq):
        der_hurdle, der_stress = _derive_hurdle_and_stress(
            dates,
            base_eq,
            config.initial_capital,
            config.survivorship_drag_annual,
        )
        if not hurdle_eq:
            hurdle_eq = der_hurdle
        if not stress_eq:
            stress_eq = der_stress

    dd_src = raw.get("drawdowns") or raw.get("drawdown_curves") or {}
    strat_dd: list[float] = []
    bench_dd: list[float] = []
    if isinstance(dd_src, dict) and dd_src:
        _, strat_dd = _extract_series_pair(dd_src.get("strategy") or dd_src.get("base"))
        _, bench_dd = _extract_series_pair(dd_src.get("benchmark") or dd_src.get("sp500"))
    if not strat_dd and isinstance(curves, dict):
        base_curve_obj = curves.get("base") or curves.get("strategy")
        if isinstance(base_curve_obj, dict) and isinstance(base_curve_obj.get("drawdown"), list):
            strat_dd = [float(v) for v in base_curve_obj["drawdown"] if v is not None]
    if not bench_dd and isinstance(curves, dict):
        bench_curve_obj = curves.get("benchmark_sp500") or curves.get("benchmark") or curves.get("sp500")
        if isinstance(bench_curve_obj, dict) and isinstance(bench_curve_obj.get("drawdown"), list):
            bench_dd = [float(v) for v in bench_curve_obj["drawdown"] if v is not None]
    if not strat_dd and base_eq:
        strat_dd = _compute_drawdown_series(base_eq)
    if not bench_dd and bench_eq:
        bench_dd = _compute_drawdown_series(bench_eq)

    strat_annual = (
        base.get("annual_returns")
        or raw.get("annual_returns", {}).get("strategy")
        or {}
    )
    bench_annual = (
        benchmark.get("annual_returns")
        or raw.get("annual_returns", {}).get("benchmark")
        or {}
    )

    return {
        "base": base,
        "benchmark": benchmark,
        "rows": rows,
        "dates": dates,
        "base_eq": base_eq,
        "bench_eq": bench_eq,
        "hurdle_eq": hurdle_eq,
        "stress_eq": stress_eq,
        "strat_dd": strat_dd,
        "bench_dd": bench_dd,
        "strat_annual": {
            str(k): float(v)
            for k, v in strat_annual.items()
            if v is not None and math.isfinite(float(v))
        },
        "bench_annual": {
            str(k): float(v)
            for k, v in bench_annual.items()
            if v is not None and math.isfinite(float(v))
        },
    }


def _render_arena_card_html(config: StrategyConfig) -> str:
    """Render compact 6-Strategy Quant Arena card when reports/arena_metrics.json exists."""
    arena_path = config.reports_dir / "arena_metrics.json"
    if not arena_path.is_file():
        return ""
    try:
        raw = json.loads(arena_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(raw, dict):
        return ""

    try:
        from quantbot.strategies import STRATEGY_PROFILES
    except ImportError:
        STRATEGY_PROFILES = {}

    initial_capital = float(raw.get("initial_capital", config.initial_capital) or config.initial_capital)
    metrics_map = raw.get("metrics") or raw.get("strategies") or {}
    if not isinstance(metrics_map, dict):
        metrics_map = {}
    profiles_map = raw.get("profiles") if isinstance(raw.get("profiles"), dict) else {}
    curves_raw = raw.get("curves") if isinstance(raw.get("curves"), dict) else {}

    strategy_ids: list[str] = list(STRATEGY_PROFILES.keys()) if STRATEGY_PROFILES else []
    for k in profiles_map.keys():
        ks = str(k)
        if ks not in strategy_ids:
            strategy_ids.append(ks)
    for k in metrics_map.keys():
        ks = str(k)
        if ks not in strategy_ids and ks not in ("benchmark_sp500", "sp500", "benchmark", "hurdle_10pct", "hurdle"):
            strategy_ids.append(ks)

    palette = ("#2563eb", "#16a34a", "#7c3aed", "#ea580c", "#0891b2", "#db2777")
    dates: list[str] = []
    curve_tuples: list[tuple[str, list[float], str]] = []
    shared_dates = [str(d) for d in curves_raw["dates"]] if isinstance(curves_raw.get("dates"), list) else []

    def _get_curve_vals(key: str) -> list[float]:
        nonlocal dates
        entry = curves_raw.get(key)
        if isinstance(entry, dict):
            d, v = _extract_series_pair(entry)
            if not dates and d:
                dates = d
            return v
        if isinstance(entry, list) and shared_dates:
            if not dates:
                dates = shared_dates
            return [float(x) for x in entry]
        return []

    def _strat_meta(sid: str, idx: int) -> tuple[str, str]:
        prof = STRATEGY_PROFILES.get(sid) if STRATEGY_PROFILES else None
        p_dict = profiles_map.get(sid) if isinstance(profiles_map.get(sid), dict) else {}
        label = (
            getattr(prof, "short_name", None)
            or getattr(prof, "name", None)
            or p_dict.get("short_name")
            or p_dict.get("name")
            or (metrics_map.get(sid, {}) if isinstance(metrics_map.get(sid), dict) else {}).get("name")
            or sid
        )
        color = getattr(prof, "color", None) or p_dict.get("color") or palette[idx % len(palette)]
        return str(label), str(color)

    for idx, sid in enumerate(strategy_ids):
        label, color = _strat_meta(sid, idx)
        vals = _get_curve_vals(sid)
        if vals:
            curve_tuples.append((label, vals, color))

    sp_vals = _get_curve_vals("benchmark_sp500") or _get_curve_vals("sp500") or _get_curve_vals("benchmark")
    if sp_vals:
        curve_tuples.append(("S&P 500", sp_vals, "var(--chart-2, #64748b)"))

    hurdle_vals = _get_curve_vals("hurdle_10pct") or _get_curve_vals("hurdle")
    if not hurdle_vals and dates and curve_tuples:
        hurdle_vals, _ = _derive_hurdle_and_stress(dates, curve_tuples[0][1], initial_capital, 0.0)
    if hurdle_vals:
        curve_tuples.append(("10% Hurdle", hurdle_vals, "var(--chart-3, #d97706)"))

    arena_svg = _render_equity_svg(
        dates,
        curve_tuples,
        initial_capital=initial_capital,
        height=230,
    )

    row_keys = list(strategy_ids)
    for bkey in ("benchmark_sp500", "sp500", "benchmark"):
        if isinstance(metrics_map.get(bkey), dict):
            row_keys.append(bkey)
            break

    rows_html = ""
    for idx, key in enumerate(row_keys):
        m = metrics_map.get(key)
        if not isinstance(m, dict):
            continue
        is_bench = key in ("benchmark_sp500", "sp500", "benchmark")
        if is_bench:
            label, color = "S&P 500 (^GSPC)", "var(--chart-2, #64748b)"
        else:
            label, color = _strat_meta(key, idx)
        ann = m.get("annual_returns") if isinstance(m.get("annual_returns"), dict) else {}
        r22 = ann.get("2022") if "2022" in ann else ann.get(2022)
        r24 = ann.get("2024") if "2024" in ann else ann.get(2024)
        rows_html += (
            "<tr>"
            f"<td><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:{html.escape(color)};margin-right:6px;'></span>"
            f"<strong>{html.escape(label)}</strong></td>"
            f"<td class='mono'>{_fmt_pct(m.get('cagr'))}</td>"
            f"<td class='mono'>{_fmt_num(m.get('sharpe'))}</td>"
            f"<td class='mono neg'>{_fmt_pct(m.get('max_drawdown'))}</td>"
            f"<td class='mono'>{_fmt_num(m.get('calmar'))}</td>"
            f"<td class='mono'>{_fmt_pct(r22)}</td>"
            f"<td class='mono'>{_fmt_pct(r24)}</td>"
            f"<td class='mono'>{'—' if m.get('total_trades') is None else int(m.get('total_trades'))}</td>"
            "</tr>"
        )

    if not rows_html and not curve_tuples:
        return ""
    if not rows_html:
        rows_html = "<tr><td colspan='8' class='muted'>No arena strategy metrics found.</td></tr>"

    return (
        "<section class='card' style='padding:12px 14px;'>"
        f"<h2 style='margin-bottom:6px;'>6-Strategy Quant Arena (${initial_capital:,.0f} Start, 0% ETFs)</h2>"
        f"{arena_svg}"
        "<div class='table-wrap' style='margin-top:8px;'>"
        "<table>"
        "<thead><tr>"
        "<th>Strategy</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th>"
        "<th>Calmar</th><th>2022</th><th>2024</th><th>Trades</th>"
        "</tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table>"
        "</div>"
        "</section>"
    )


def _render_quant_intel_card_html(config: StrategyConfig) -> str:
    """Render compact Macro & Quant Microstructure Snapshot card when reports/quant_intel.json exists."""
    intel_path = config.reports_dir / "quant_intel.json"
    if not intel_path.is_file():
        return ""
    try:
        raw = json.loads(intel_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(raw, dict):
        return ""

    macro = raw.get("macro") if isinstance(raw.get("macro"), dict) else {}
    symbols = raw.get("symbols") if isinstance(raw.get("symbols"), dict) else {}
    if not macro and not symbols:
        return ""

    raw_order = raw.get("radar_order")
    if isinstance(raw_order, list):
        order = [str(s) for s in raw_order if str(s) in symbols]
        for sym in symbols:
            if sym not in order:
                order.append(sym)
    else:
        order = list(symbols.keys())

    macro_html = ""
    if macro:
        regime = str(macro.get("regime") or "N/A")
        regime_cls = (
            "pos"
            if regime == "EXPANSION_RISK_ON"
            else ("neg" if regime == "CRISIS_RISK_OFF" else "warn")
        )
        vix = _fmt_num(macro.get("vix"), 1)
        vix_ratio = _fmt_num(macro.get("vix_term_ratio"), 2)
        curve = _fmt_num(macro.get("yield_curve_10y_3m"), 2)
        chg_bps = _fmt_num(macro.get("tnx_change_63d_bps"), 0)
        dxy = _fmt_num(macro.get("dxy"), 1)
        wti = _fmt_usd(macro.get("wti_oil"))
        risk_mult = _fmt_pct(macro.get("risk_budget_mult"), 0)
        macro_html = (
            "<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;font-size:0.82rem;'>"
            f"<span class='chip {regime_cls}'><strong>{html.escape(regime)}</strong></span>"
            f"<span class='mono muted'>VIX {vix} (VIX/3M {vix_ratio}) · 10Y-3M {curve}% · 10Y 63d {chg_bps} bps · "
            f"DXY {dxy} · WTI {wti} · Risk Mult {risk_mult}</span>"
            "</div>"
        )

    radar_rows = ""
    for sym in order[:6]:
        snap = symbols.get(sym)
        if not isinstance(snap, dict):
            continue
        gamma = snap.get("gamma") if isinstance(snap.get("gamma"), dict) else {}
        of = snap.get("orderflow") if isinstance(snap.get("orderflow"), dict) else {}
        st = snap.get("structure") if isinstance(snap.get("structure"), dict) else {}

        g_src = str(gamma.get("source") or "unavailable")
        if g_src == "unavailable":
            g_txt, g_cls = "N/A", "muted"
        else:
            g_reg = str(gamma.get("gamma_regime") or "POSITIVE_GAMMA")
            g_txt = "NEGATIVE" if g_reg == "NEGATIVE_GAMMA" else "POSITIVE"
            g_cls = "neg" if g_txt == "NEGATIVE" else "pos"

        cw = _fmt_usd(gamma.get("call_wall")) if gamma.get("call_wall") is not None else "—"
        pw = _fmt_usd(gamma.get("put_wall")) if gamma.get("put_wall") is not None else "—"
        ofi20 = of.get("ofi_20")
        ofi_cls = "pos" if isinstance(ofi20, (int, float)) and ofi20 > 0 else ("neg" if isinstance(ofi20, (int, float)) and ofi20 < 0 else "")
        signal = str(snap.get("combined_signal") or st.get("structure_signal") or "NEUTRAL")

        radar_rows += (
            "<tr>"
            f"<td><strong>{html.escape(str(sym))}</strong></td>"
            f"<td class='mono'>{_fmt_usd(snap.get('spot'))}</td>"
            f"<td class='mono {g_cls}'>{html.escape(g_txt)}</td>"
            f"<td class='mono'>{cw}</td>"
            f"<td class='mono'>{pw}</td>"
            f"<td class='mono'>{_fmt_usd(st.get('vpoc'))}</td>"
            f"<td class='mono {ofi_cls}'>{_fmt_num(ofi20, 3)}</td>"
            f"<td class='mono'>{html.escape(signal)}</td>"
            "</tr>"
        )

    if not radar_rows:
        radar_rows = "<tr><td colspan='8' class='muted'>No equity microstructure rows available.</td></tr>"

    return (
        "<section class='card' style='padding:12px 14px;'>"
        "<h2 style='margin-bottom:6px;'>Macro &amp; Quant Microstructure Snapshot</h2>"
        f"{macro_html}"
        "<div class='table-wrap'>"
        "<table>"
        "<thead><tr>"
        "<th>Symbol</th><th>Spot</th><th>Gamma Regime</th><th>Call Wall</th>"
        "<th>Put Wall</th><th>VPOC</th><th>OFI 20d</th><th>Signal</th>"
        "</tr></thead>"
        f"<tbody>{radar_rows}</tbody>"
        "</table>"
        "</div>"
        "</section>"
    )


def generate_html_report(
    config: StrategyConfig,
    metrics_json_path: Path | None = None,
    output_html_path: Path | None = None,
) -> Path:
    """Generate a self-contained responsive HTML dashboard from backtest & live SQLite state."""
    config.ensure_dirs()
    metrics_path = metrics_json_path or (config.reports_dir / "backtest_metrics.json")
    out_path = output_html_path or (config.reports_dir / "quant_dashboard.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_metrics: dict[str, Any] = {}
    if metrics_path.exists():
        try:
            raw_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            raw_metrics = {}

    parsed = _normalize_metrics_payload(raw_metrics, config)

    broker = LocalPaperBroker(config)
    snapshot = broker.get_snapshot()
    positions = broker.get_positions()
    recent_fills = broker.get_recent_fills(limit=25)
    recent_alerts = broker.get_recent_alerts(limit=15)
    live_learner_state = broker.load_learner_state()
    live_postmortems = broker.get_recent_postmortems(limit=6)
    ram_mb = get_process_ram_mb()

    bt_learning = raw_metrics.get("learning_summary")
    if not isinstance(bt_learning, dict):
        bt_learning = {}

    prior_weights = list(config.prior_factor_weights)
    if live_learner_state is not None:
        learned_weights = [float(w) for w in live_learner_state.factor_weights]
        dynamic_stop_pct = float(live_learner_state.dynamic_stop_pct)
        whipsaw_count = int(live_learner_state.whipsaw_count)
        true_save_count = int(live_learner_state.true_save_count)
        total_postmortems = int(live_learner_state.total_postmortems)
        loss_streaks = dict(live_learner_state.symbol_loss_streaks)
        learning_source = "Live Paper DB"
    else:
        raw_fw = bt_learning.get("factor_weights") or bt_learning.get("final_factor_weights") or prior_weights
        learned_weights = [float(w) for w in raw_fw] if len(raw_fw) == 4 else list(prior_weights)
        dynamic_stop_pct = float(
            bt_learning.get("dynamic_stop_pct")
            or bt_learning.get("final_dynamic_stop_pct")
            or config.stop_loss_min_pct
        )
        whipsaw_count = int(bt_learning.get("whipsaw_count", 0) or 0)
        true_save_count = int(bt_learning.get("true_save_count", 0) or 0)
        total_postmortems = int(bt_learning.get("total_postmortems", 0) or 0)
        loss_streaks = dict(bt_learning.get("symbol_loss_streaks") or {})
        learning_source = "Backtest Summary" if bt_learning else "Prior Defaults"

    recent_postmortems = live_postmortems or (
        bt_learning.get("recent_postmortems") or bt_learning.get("postmortems") or []
    )
    factor_labels = ("Momentum", "Trend", "Stability", "Timing")
    weight_bars_html = ""
    for lbl, cur_w, pri_w in zip(factor_labels, learned_weights, prior_weights):
        pct_cur = max(0.0, min(100.0, cur_w * 100.0))
        pct_pri = max(0.0, min(100.0, pri_w * 100.0))
        weight_bars_html += (
            "<div class='weight-row'>"
            f"<div class='weight-head'><span>{lbl}</span>"
            f"<span class='mono'>{pct_cur:.1f}% <span class='muted'>(prior {pct_pri:.0f}%)</span></span></div>"
            "<div class='bar-track'>"
            f"<div class='bar-fill' style='width:{pct_cur:.1f}%'></div>"
            "</div>"
            "</div>"
        )

    penalized_chips_html = ""
    if loss_streaks:
        chips = []
        for sym, pair in sorted(loss_streaks.items()):
            cnt = int(pair[0]) if isinstance(pair, (list, tuple)) and len(pair) >= 1 else int(pair or 0)
            if cnt >= 2:
                chips.append(f"<span class='chip neg'>{html.escape(str(sym))} ({cnt}L)</span>")
        penalized_chips_html = " ".join(chips)
    if not penalized_chips_html:
        penalized_chips_html = "<span class='muted'>None active</span>"

    pm_rows_html = ""
    if recent_postmortems:
        for pm in recent_postmortems[:5]:
            p21 = pm.get("post_21d_return")
            p21_txt = _fmt_pct(float(p21), 1) if p21 is not None else "Pending"
            pm_rows_html += (
                "<tr>"
                f"<td class='mono'>{html.escape(str(pm.get('exit_date', ''))[:10])}</td>"
                f"<td><strong>{html.escape(str(pm.get('symbol', '')))}</strong></td>"
                f"<td class='mono'>{html.escape(str(pm.get('category', '')))}</td>"
                f"<td class='mono'>{p21_txt}</td>"
                f"<td class='wrap-cell'>{html.escape(str(pm.get('lesson', '')))}</td>"
                "</tr>"
            )
    else:
        pm_rows_html = "<tr><td colspan='5' class='muted'>No closed-trade post-mortems recorded yet.</td></tr>"

    base = parsed["base"]
    benchmark = parsed["benchmark"]
    strat_cagr = base.get("cagr")
    bench_cagr = benchmark.get("cagr")
    strat_sharpe = base.get("sharpe")
    strat_mdd = base.get("max_drawdown")

    equity_svg = _render_equity_svg(
        parsed["dates"],
        [
            ("Base Strategy", parsed["base_eq"], "var(--chart-1, #2563eb)"),
            ("S&P 500 (^GSPC)", parsed["bench_eq"], "var(--chart-2, #64748b)"),
            ("10% Index Hurdle", parsed["hurdle_eq"], "var(--chart-3, #d97706)"),
            ("Survivorship Stress (-2.5%/yr)", parsed["stress_eq"], "var(--chart-4, #dc2626)"),
        ],
        initial_capital=config.initial_capital,
    )
    dd_svg = _render_drawdown_svg(parsed["dates"], parsed["strat_dd"], parsed["bench_dd"])
    annual_svg = _render_annual_bars_svg(parsed["strat_annual"], parsed["bench_annual"])

    # Backtest comparison rows
    bt_rows_html = ""
    if parsed["rows"]:
        for r in parsed["rows"]:
            bt_rows_html += (
                "<tr>"
                f"<td><strong>{html.escape(str(r.get('name', 'Scenario')))}</strong></td>"
                f"<td class='mono'>{_fmt_pct(r.get('cagr'))}</td>"
                f"<td class='mono'>{_fmt_pct(r.get('total_return'))}</td>"
                f"<td class='mono'>{_fmt_pct(r.get('ann_vol'))}</td>"
                f"<td class='mono'>{_fmt_num(r.get('sharpe'))}</td>"
                f"<td class='mono'>{_fmt_num(r.get('sortino'))}</td>"
                f"<td class='mono neg'>{_fmt_pct(r.get('max_drawdown'))}</td>"
                f"<td class='mono'>{_fmt_num(r.get('calmar'))}</td>"
                f"<td class='mono'>{_fmt_pct(r.get('annual_turnover'))}</td>"
                f"<td class='mono'>{'—' if r.get('total_trades') is None else int(r.get('total_trades'))}</td>"
                f"<td class='mono'>{_fmt_pct(r.get('win_rate'))}</td>"
                "</tr>"
            )
    else:
        bt_rows_html = (
            "<tr><td colspan='11' class='muted'>No backtest_metrics.json found yet. "
            "Run <code>python3 -m quantbot backtest</code> to populate metrics.</td></tr>"
        )

    # Live positions rows
    pos_rows_html = ""
    if positions:
        for sym, pos in sorted(positions.items()):
            pnl_cls = "pos" if pos.unrealized_pnl >= 0 else "neg"
            weight = (pos.market_value / snapshot.equity) if snapshot.equity > 0 else 0.0
            pos_rows_html += (
                "<tr>"
                f"<td><strong>{html.escape(sym)}</strong></td>"
                f"<td>{html.escape(pos.sector)}</td>"
                f"<td class='mono'>{pos.quantity:,.4f}</td>"
                f"<td class='mono'>{_fmt_usd(pos.avg_cost)}</td>"
                f"<td class='mono'>{_fmt_usd(pos.last_price)}</td>"
                f"<td class='mono'>{_fmt_usd(pos.peak_price)}</td>"
                f"<td class='mono'>{_fmt_usd(pos.market_value)}</td>"
                f"<td class='mono'>{_fmt_pct(weight, 1)}</td>"
                f"<td class='mono {pnl_cls}'>{_fmt_usd(pos.unrealized_pnl)}</td>"
                "</tr>"
            )
    else:
        pos_rows_html = "<tr><td colspan='9' class='muted'>No open live paper positions.</td></tr>"

    # Recent fills rows
    fills_rows_html = ""
    if recent_fills:
        for f in recent_fills:
            fills_rows_html += (
                "<tr>"
                f"<td class='mono'>{html.escape(f.filled_at[:19])}</td>"
                f"<td><strong>{html.escape(f.symbol)}</strong></td>"
                f"<td>{html.escape(f.side)}</td>"
                f"<td class='mono'>{f.quantity:,.4f}</td>"
                f"<td class='mono'>{_fmt_usd(f.fill_price)}</td>"
                f"<td class='mono'>{f.slippage_bps:.1f} bps</td>"
                f"<td class='mono'>{_fmt_usd(f.fee)}</td>"
                "</tr>"
            )
    else:
        fills_rows_html = "<tr><td colspan='7' class='muted'>No executed fills recorded yet.</td></tr>"

    # Recent RSS news alerts rows
    alerts_rows_html = ""
    if recent_alerts:
        for a in recent_alerts:
            flag_txt = "RED FLAG" if a["red_flag"] else "WATCH"
            flag_cls = "neg" if a["red_flag"] else "warn"
            alerts_rows_html += (
                "<tr>"
                f"<td class='mono'>{html.escape(str(a['timestamp'])[:19])}</td>"
                f"<td><strong>{html.escape(str(a['symbol']))}</strong></td>"
                f"<td class='mono {flag_cls}'>{flag_txt}</td>"
                f"<td class='mono'>{float(a['score']):.2f}</td>"
                f"<td>{html.escape(str(a['headline']))}</td>"
                "</tr>"
            )
    else:
        alerts_rows_html = "<tr><td colspan='5' class='muted'>No RSS risk alerts recorded.</td></tr>"

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    arena_card_html = _render_arena_card_html(config)
    quant_intel_card_html = _render_quant_intel_card_html(config)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>QuantBot Individual Equity Alpha Dashboard</title>
  <style>
    :root {{
      --foreground: #0f172a;
      --muted: #64748b;
      --card: rgba(148, 163, 184, 0.08);
      --border: rgba(148, 163, 184, 0.28);
      --primary: #2563eb;
      --success: #16a34a;
      --destructive: #dc2626;
      --warning: #d97706;
      --chart-1: #2563eb;
      --chart-2: #64748b;
      --chart-3: #d97706;
      --chart-4: #dc2626;
      --radius: 10px;
      --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --foreground: #e2e8f0;
        --muted: #94a3b8;
        --card: rgba(148, 163, 184, 0.10);
        --border: rgba(148, 163, 184, 0.22);
      }}
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      color: var(--foreground);
      font-family: var(--font-sans);
      line-height: 1.45;
    }}
    main.dashboard {{
      width: 100%;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .header-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }}
    .header-bar h1 {{
      margin: 0;
      font-size: 1.25rem;
      font-weight: 700;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
    }}
    .kpi-label {{
      font-size: 0.78rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-val {{
      font-size: 1.35rem;
      font-weight: 700;
      font-family: var(--font-mono);
      margin-top: 4px;
    }}
    .kpi-sub {{
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 2px;
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }}
    .card h2 {{
      margin: 0 0 10px 0;
      font-size: 1rem;
      font-weight: 650;
    }}
    .table-wrap {{
      overflow-x: auto;
      width: 100%;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    th, td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .mono {{ font-family: var(--font-mono); }}
    .pos {{ color: var(--success); }}
    .neg {{ color: var(--destructive); }}
    .warn {{ color: var(--warning); }}
    .muted {{ color: var(--muted); }}
    .badge-ok {{
      color: var(--success);
      font-weight: 700;
    }}
    .learn-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
      align-items: start;
    }}
    .weight-row {{ margin-bottom: 8px; }}
    .weight-head {{
      display: flex;
      justify-content: space-between;
      font-size: 0.82rem;
      margin-bottom: 3px;
    }}
    .bar-track {{
      height: 7px;
      border-radius: 999px;
      background: var(--border);
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: var(--primary);
      border-radius: 999px;
    }}
    .learn-kpis {{
      display: grid;
      grid-template-columns: repeat(3, minmax(90px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }}
    .mini-kpi {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }}
    .mini-kpi .lbl {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }}
    .mini-kpi .val {{ font-size: 1.05rem; font-weight: 700; font-family: var(--font-mono); margin-top: 2px; }}
    .chip {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      font-size: 0.76rem;
      font-family: var(--font-mono);
    }}
    .wrap-cell {{ white-space: normal; max-width: 420px; }}
  </style>
</head>
<body>
  <main class="dashboard">
    <section class="header-bar">
      <h1>QuantBot — Hybrid Individual Equity Alpha &amp; Paper Portfolio</h1>
      <div class="muted" style="font-size:0.82rem;">Generated {html.escape(generated_at)}</div>
    </section>

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Strategy CAGR</div>
        <div class="kpi-val pos">{_fmt_pct(strat_cagr)}</div>
        <div class="kpi-sub">S&amp;P 500: {_fmt_pct(bench_cagr)} | Target: 10.00%</div>
      </div>
      <div class="card">
        <div class="kpi-label">Sharpe Ratio</div>
        <div class="kpi-val">{_fmt_num(strat_sharpe)}</div>
        <div class="kpi-sub">Base Backtest Full Sample</div>
      </div>
      <div class="card">
        <div class="kpi-label">Max Drawdown</div>
        <div class="kpi-val neg">{_fmt_pct(strat_mdd)}</div>
        <div class="kpi-sub">S&amp;P 500: {_fmt_pct(benchmark.get("max_drawdown"))}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Policy Guard</div>
        <div class="kpi-val badge-ok">0 ETFs Enforced</div>
        <div class="kpi-sub">Individual US Equities Only</div>
      </div>
      <div class="card">
        <div class="kpi-label">Paper Equity / RAM</div>
        <div class="kpi-val">{_fmt_usd(snapshot.equity)}</div>
        <div class="kpi-sub">Pos: {snapshot.positions_count} | Bot RAM: {ram_mb:.1f} MB</div>
      </div>
    </section>

    {arena_card_html}

    {quant_intel_card_html}

    <section class="card">
      <h2>Growth of ${config.initial_capital:,.0f}: Strategy vs S&amp;P 500 vs 10% Hurdle vs Survivorship Stress (-2.5%/yr)</h2>
      {equity_svg}
    </section>

    <section class="chart-grid">
      <div class="card">
        <h2>Underwater Drawdown: Strategy vs S&amp;P 500</h2>
        {dd_svg}
      </div>
      <div class="card">
        <h2>Annual Returns (2018–2026) vs 10% Target</h2>
        {annual_svg}
      </div>
    </section>

    <section class="card">
      <h2>Self-Learning &amp; Error Adaptation <span class="muted" style="font-size:0.78rem;font-weight:400;">({html.escape(learning_source)})</span></h2>
      <div class="learn-grid">
        <div>
          {weight_bars_html}
        </div>
        <div>
          <div class="learn-kpis">
            <div class="mini-kpi">
              <div class="lbl">Dynamic Stop</div>
              <div class="val">{_fmt_pct(dynamic_stop_pct, 1)}</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Whipsaws / Saves</div>
              <div class="val">{whipsaw_count} / {true_save_count}</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Post-Mortems</div>
              <div class="val">{total_postmortems}</div>
            </div>
          </div>
          <div style="font-size:0.8rem;margin-top:8px;">
            <span class="muted">Loss-Streak Penalties:</span> {penalized_chips_html}
          </div>
        </div>
      </div>
      <div class="table-wrap" style="margin-top:10px;">
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>Symbol</th>
              <th>Category</th>
              <th>Post-21d</th>
              <th>Lesson</th>
            </tr>
          </thead>
          <tbody>{pm_rows_html}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Backtest, Walk-Forward &amp; Stress Test Comparison</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Scenario</th>
              <th>CAGR</th>
              <th>Total Return</th>
              <th>Ann Vol</th>
              <th>Sharpe</th>
              <th>Sortino</th>
              <th>Max DD</th>
              <th>Calmar</th>
              <th>Turnover/yr</th>
              <th>Trades</th>
              <th>Win Rate</th>
            </tr>
          </thead>
          <tbody>{bt_rows_html}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Live Paper Portfolio (Cash: {_fmt_usd(snapshot.cash)} | Gross Exposure: {_fmt_pct(snapshot.gross_exposure, 1)} | DD: {_fmt_pct(snapshot.drawdown_pct)})</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Symbol</th>
              <th>Sector</th>
              <th>Qty</th>
              <th>Avg Cost</th>
              <th>Last Price</th>
              <th>Peak Price</th>
              <th>Market Value</th>
              <th>Weight</th>
              <th>Unrealized PnL</th>
            </tr>
          </thead>
          <tbody>{pos_rows_html}</tbody>
        </table>
      </div>
    </section>

    <section class="chart-grid">
      <div class="card">
        <h2>Recent Executed Fills</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time (UTC)</th>
                <th>Symbol</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Fill Price</th>
                <th>Slippage</th>
                <th>Fee</th>
              </tr>
            </thead>
            <tbody>{fills_rows_html}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Recent RSS News Risk Alerts</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time (UTC)</th>
                <th>Symbol</th>
                <th>Severity</th>
                <th>Score</th>
                <th>Headline</th>
              </tr>
            </thead>
            <tbody>{alerts_rows_html}</tbody>
          </table>
        </div>
      </div>
    </section>
  </main>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
