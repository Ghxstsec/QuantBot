"""Configuration, individual US stock universe (zero ETFs), and runtime asset guards."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from quantbot.models import NonEquityInstrumentError, UniverseStock

_REPO_CANDIDATE = Path(__file__).resolve().parents[2]
PROJECT_ROOT = (
    _REPO_CANDIDATE
    if (_REPO_CANDIDATE / "src" / "quantbot").is_dir()
    else Path.cwd()
)

ETF_DENYLIST: frozenset[str] = frozenset(
    {
        "SPY",
        "QQQ",
        "VOO",
        "VTI",
        "IVV",
        "DIA",
        "IWM",
        "TQQQ",
        "SQQQ",
        "XLK",
        "XLF",
        "XLV",
        "XLE",
        "XLI",
        "XLY",
        "XLP",
        "XLU",
        "XLB",
        "XLC",
        "XLRE",
        "ARKK",
        "SMH",
        "SOXX",
        "SCHD",
        "JEPI",
        "GLD",
        "SLV",
        "TLT",
        "HYG",
        "LQD",
        "VEA",
        "VWO",
        "EEM",
        "EFA",
        "RSP",
        "MDY",
        "VUG",
        "VTV",
        "^GSPC",
        "^IXIC",
        "^DJI",
        "^NDX",
    }
)

BENCHMARK_SYMBOL: str = "^GSPC"
TARGET_HURDLE_CAGR: float = 0.10

# US equity regulatory sell fees (canonical source shared by backtest and local paper broker)
TAF_FEE_PER_SHARE: float = 0.000166
SEC_FEE_PER_DOLLAR: float = 0.0000278


def compute_sell_reg_fee(quantity: float, fill_price: float) -> float:
    """Compute US regulatory TAF + SEC sell fee for a filled equity sell execution."""
    return float(quantity * TAF_FEE_PER_SHARE + quantity * fill_price * SEC_FEE_PER_DOLLAR)

UNIVERSE_STOCKS: tuple[UniverseStock, ...] = (
    # Technology (10)
    UniverseStock("AAPL", "Technology"),
    UniverseStock("MSFT", "Technology"),
    UniverseStock("NVDA", "Technology"),
    UniverseStock("AVGO", "Technology"),
    UniverseStock("ORCL", "Technology"),
    UniverseStock("ADBE", "Technology"),
    UniverseStock("CRM", "Technology"),
    UniverseStock("AMD", "Technology"),
    UniverseStock("TXN", "Technology"),
    UniverseStock("QCOM", "Technology"),
    # Communication Services (5)
    UniverseStock("GOOGL", "Communication Services"),
    UniverseStock("META", "Communication Services"),
    UniverseStock("NFLX", "Communication Services"),
    UniverseStock("TMUS", "Communication Services"),
    UniverseStock("DIS", "Communication Services"),
    # Consumer Discretionary (6)
    UniverseStock("AMZN", "Consumer Discretionary"),
    UniverseStock("TSLA", "Consumer Discretionary"),
    UniverseStock("HD", "Consumer Discretionary"),
    UniverseStock("MCD", "Consumer Discretionary"),
    UniverseStock("BKNG", "Consumer Discretionary"),
    UniverseStock("TJX", "Consumer Discretionary"),
    # Consumer Staples (5)
    UniverseStock("COST", "Consumer Staples"),
    UniverseStock("WMT", "Consumer Staples"),
    UniverseStock("PG", "Consumer Staples"),
    UniverseStock("KO", "Consumer Staples"),
    UniverseStock("PEP", "Consumer Staples"),
    # Healthcare (7)
    UniverseStock("LLY", "Healthcare"),
    UniverseStock("UNH", "Healthcare"),
    UniverseStock("JNJ", "Healthcare"),
    UniverseStock("ABBV", "Healthcare"),
    UniverseStock("MRK", "Healthcare"),
    UniverseStock("TMO", "Healthcare"),
    UniverseStock("ISRG", "Healthcare"),
    # Financials (7)
    UniverseStock("JPM", "Financials"),
    UniverseStock("V", "Financials"),
    UniverseStock("MA", "Financials"),
    UniverseStock("GS", "Financials"),
    UniverseStock("BLK", "Financials"),
    UniverseStock("PGR", "Financials"),
    UniverseStock("SPGI", "Financials"),
    # Industrials (7)
    UniverseStock("CAT", "Industrials"),
    UniverseStock("GE", "Industrials"),
    UniverseStock("RTX", "Industrials"),
    UniverseStock("ETN", "Industrials"),
    UniverseStock("UNP", "Industrials"),
    UniverseStock("DE", "Industrials"),
    UniverseStock("URI", "Industrials"),
    # Energy (4)
    UniverseStock("XOM", "Energy"),
    UniverseStock("CVX", "Energy"),
    UniverseStock("COP", "Energy"),
    UniverseStock("SLB", "Energy"),
    # Utilities & Materials (4)
    UniverseStock("NEE", "Utilities & Materials"),
    UniverseStock("SO", "Utilities & Materials"),
    UniverseStock("LIN", "Utilities & Materials"),
    UniverseStock("SHW", "Utilities & Materials"),
)

SECTOR_MAP: dict[str, str] = {item.symbol: item.sector for item in UNIVERSE_STOCKS}


def assert_tradable_equity(symbol: str, instrument_type: str | None = None) -> None:
    """Enforce zero-ETF / individual-stock-only trading policy at runtime."""
    normalized = symbol.strip().upper()
    if not normalized:
        raise NonEquityInstrumentError("Empty symbol is not a valid tradable equity.")
    if normalized in ETF_DENYLIST or normalized.startswith("^"):
        raise NonEquityInstrumentError(
            f"Instrument '{normalized}' is blocked: ETFs and index tickers are strictly forbidden."
        )
    if instrument_type is not None:
        inst_norm = instrument_type.strip().upper()
        if inst_norm != "EQUITY":
            raise NonEquityInstrumentError(
                f"Instrument '{normalized}' has instrumentType='{inst_norm}'; only 'EQUITY' is permitted."
            )


@dataclass
class StrategyConfig:
    top_k: int = 8
    keep_rank_buffer: int = 18
    rebalance_every_n_days: int = 21
    rebalance_band_pct: float = 0.03
    max_single_weight: float = 0.20
    max_sector_weight: float = 0.40
    target_annual_vol: float = 0.30
    min_price: float = 5.0
    min_dollar_vol_20d: float = 20_000_000.0
    min_history_days: int = 252
    stop_loss_atr_mult: float = 4.5
    stop_loss_min_pct: float = 0.25
    cooldown_days: int = 15
    learning_horizon_days: int = 63
    learning_shrinkage_prior: float = 0.65
    prior_factor_weights: tuple[float, float, float, float] = (0.50, 0.30, 0.15, 0.05)
    base_slippage_bps: float = 5.0
    stress_slippage_bps: float = 20.0
    survivorship_drag_annual: float = 0.025
    initial_capital: float = 3_000.0
    data_dir: Path = PROJECT_ROOT / "data"
    reports_dir: Path = PROJECT_ROOT / "reports"
    cache_db_path: Path = PROJECT_ROOT / "data" / "market_cache.db"
    paper_db_path: Path = PROJECT_ROOT / "data" / "paper_trading.db"
    log_path: Path = PROJECT_ROOT / "data" / "quantbot.log"

    @classmethod
    def from_env(
        cls,
        *,
        initial_capital: float | None = None,
        top_k: int | None = None,
        data_dir: str | Path | None = None,
        reports_dir: str | Path | None = None,
    ) -> StrategyConfig:
        """Build StrategyConfig from QUANTBOT_* environment variables and optional overrides."""
        resolved_data = Path(
            data_dir
            if data_dir is not None
            else os.environ.get("QUANTBOT_DATA_DIR", str(PROJECT_ROOT / "data"))
        ).expanduser()
        resolved_reports = Path(
            reports_dir
            if reports_dir is not None
            else os.environ.get("QUANTBOT_REPORTS_DIR", str(PROJECT_ROOT / "reports"))
        ).expanduser()
        cap = (
            float(initial_capital)
            if initial_capital is not None
            else float(os.environ.get("QUANTBOT_INITIAL_CAPITAL", "3000.0"))
        )
        k = (
            int(top_k)
            if top_k is not None
            else int(os.environ.get("QUANTBOT_TOP_K", "8"))
        )
        reb_days = int(os.environ.get("QUANTBOT_REBALANCE_DAYS", "21"))
        max_single = float(os.environ.get("QUANTBOT_MAX_SINGLE_WEIGHT", "0.20"))
        max_sector = float(os.environ.get("QUANTBOT_MAX_SECTOR_WEIGHT", "0.40"))
        slip_bps = float(os.environ.get("QUANTBOT_SLIPPAGE_BPS", "5.0"))

        return cls(
            top_k=k,
            rebalance_every_n_days=reb_days,
            max_single_weight=max_single,
            max_sector_weight=max_sector,
            base_slippage_bps=slip_bps,
            initial_capital=cap,
            data_dir=resolved_data,
            reports_dir=resolved_reports,
            cache_db_path=resolved_data / "market_cache.db",
            paper_db_path=resolved_data / "paper_trading.db",
            log_path=resolved_data / "quantbot.log",
        )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.paper_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
