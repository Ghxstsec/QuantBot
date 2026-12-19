"""Shared immutable/typed domain models and guard exceptions for quantbot."""

from __future__ import annotations

from dataclasses import dataclass, field


class NonEquityInstrumentError(ValueError):
    """Raised whenever an ETF, index, mutual fund, or non-equity ticker is detected."""


@dataclass(frozen=True)
class UniverseStock:
    symbol: str
    sector: str


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float
    timestamp: str
    instrument_type: str
    volume: float = 0.0


@dataclass(frozen=True)
class NewsItem:
    symbol: str
    title: str
    published: str
    link: str
    sentiment: float
    red_flag: bool
    matched_terms: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NewsRiskSummary:
    symbol: str
    score: float
    red_flag: bool
    headline_count: int
    alerts: list[NewsItem] = field(default_factory=list)


@dataclass(frozen=True)
class StockSignal:
    symbol: str
    sector: str
    date: str
    composite_score: float
    mom_score: float
    trend_score: float
    stability_score: float
    timing_score: float
    news_adjustment: float
    annualized_vol: float
    atr_20: float
    close: float
    above_sma100: bool
    eligible: bool
    rank: int
    reason: str


@dataclass(frozen=True)
class TargetPortfolio:
    date: str
    regime_breadth: float
    gross_exposure: float
    weights: dict[str, float]
    signals: list[StockSignal]
    blocked_by_news: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Order:
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    order_type: str
    ref_price: float
    reason: str
    created_at: str


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    fill_price: float
    slippage_bps: float
    fee: float
    filled_at: str


@dataclass(frozen=True)
class Position:
    symbol: str
    sector: str
    quantity: float
    avg_cost: float
    peak_price: float
    last_price: float
    market_value: float
    unrealized_pnl: float
    entry_date: str


@dataclass(frozen=True)
class AccountSnapshot:
    timestamp: str
    cash: float
    equity: float
    gross_exposure: float
    positions_count: int
    drawdown_pct: float
    ram_mb: float


@dataclass(frozen=True)
class SimulationOrderRecord:
    order_id: str
    symbol: str
    side: str
    requested_qty: float
    signal_date: str
    target_execution_date: str
    reason: str
    status: str
    status_reason: str
    stop_trigger_price: float | None = None
    stop_evaluation_timing: str | None = None


@dataclass(frozen=True)
class SimulationFillRecord:
    fill_id: str
    order_id: str
    symbol: str
    side: str
    quantity: float
    signal_date: str
    execution_date: str
    open_price: float
    fill_price: float
    slippage_bps: float
    fee: float
    notional: float
    reason: str


@dataclass(frozen=True)
class BacktestMetrics:
    name: str
    start_date: str
    end_date: str
    cagr: float | None
    total_return: float | None
    ann_vol: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown: float | None
    calmar: float | None
    annual_turnover: float | None
    total_trades: int
    win_rate: float | None
    profit_factor: float | None
    annual_returns: dict[str, float] = field(default_factory=dict)
    total_orders: int = 0
    total_fills: int = 0
    closed_trades: int = 0
    metric_status: str = "OK"
    null_reasons: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TradePostMortem:
    trade_id: str
    symbol: str
    exit_date: str
    exit_reason: str
    pnl: float
    return_pct: float
    post_21d_return: float | None
    category: str
    lesson: str
    evaluated_at: str


@dataclass(frozen=True)
class LearningEvent:
    timestamp: str
    event_type: str
    summary: str
    details_json: str


@dataclass
class LearnerState:
    factor_weights: tuple[float, float, float, float]
    dynamic_stop_pct: float
    whipsaw_count: int
    true_save_count: int
    total_postmortems: int
    symbol_loss_streaks: dict[str, tuple[int, str]]
    ic_history: list[list[float]]
    last_learn_date: str | None
    updated_at: str
