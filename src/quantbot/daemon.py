"""24/7 paper-trading daemon loop, risk monitoring, and scheduled rebalancing."""

from __future__ import annotations

import inspect
import logging
import math
import signal
import threading
import time
from datetime import date, datetime, timezone
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from quantbot.broker import BrokerAdapter, LocalPaperBroker, get_process_ram_mb
from quantbot.config import SECTOR_MAP, StrategyConfig, assert_tradable_equity
from quantbot.models import NewsRiskSummary, Order, Position, Quote, TargetPortfolio

if TYPE_CHECKING:
    from quantbot.data_provider import YahooDataProvider
    from quantbot.news_sentiment import YahooRSSNewsAnalyzer
    from quantbot.strategy import HybridEquityAlphaStrategy


def _setup_logger(log_path: Any) -> logging.Logger:
    """Configure rotating file + stdout logger without duplicate handlers."""
    logger = logging.getLogger("quantbot.daemon")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    file_handler = RotatingFileHandler(
        str(log_path),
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


def _call_fetch_universe_panel(
    provider: Any,
    symbols: list[str],
    refresh: bool = False,
) -> Any:
    """Invoke provider.fetch_universe_panel compatibly across sibling signatures."""
    fn = provider.fetch_universe_panel
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "symbols" in params:
        kwargs["symbols"] = symbols
    if "refresh" in params:
        kwargs["refresh"] = refresh
    elif "force_refresh" in params:
        kwargs["force_refresh"] = refresh

    if kwargs:
        result = fn(**kwargs)
    else:
        positional_required = [
            p
            for p in params.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional_required:
            result = fn(symbols)
        else:
            result = fn()

    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict):
        panel_dict, skipped = result
        if skipped:
            logging.getLogger("quantbot.daemon").warning(
                "Skipped symbols while loading universe panel: %s", skipped
            )
        return panel_dict
    return result


def _extract_symbol_df(panel: Any, symbol: str) -> pd.DataFrame | None:
    """Extract OHLCV DataFrame for a single symbol from dict or MultiIndex DataFrame."""
    if panel is None:
        return None
    if isinstance(panel, dict):
        df = panel.get(symbol)
        return df if isinstance(df, pd.DataFrame) and not df.empty else None
    if isinstance(panel, pd.DataFrame) and not panel.empty:
        if isinstance(panel.columns, pd.MultiIndex):
            lvl0 = panel.columns.get_level_values(0)
            lvl1 = panel.columns.get_level_values(1)
            if symbol in lvl0:
                sub = panel[symbol]
                return sub.dropna(how="all") if isinstance(sub, pd.DataFrame) else None
            if symbol in lvl1:
                sub = panel.xs(symbol, axis=1, level=1)
                return sub.dropna(how="all") if isinstance(sub, pd.DataFrame) else None
    return None


def _col_series(df: pd.DataFrame, names: tuple[str, ...]) -> pd.Series | None:
    """Find the first matching column name (case-insensitive) in a DataFrame."""
    lower_map = {str(c).lower(): c for c in df.columns}
    for name in names:
        key = name.lower()
        if key in lower_map:
            return pd.to_numeric(df[lower_map[key]], errors="coerce").dropna()
    return None


def _compute_symbol_risk_metrics(
    df: pd.DataFrame | None,
    quote_price: float | None = None,
) -> tuple[float, float, float]:
    """Return (atr_20, daily_vol_bps, last_day_return) for a symbol."""
    fallback_price = quote_price if quote_price and quote_price > 0 else 100.0
    if df is None or df.empty:
        return 0.02 * fallback_price, 150.0, 0.0

    closes = _col_series(df, ("Adj Close", "Close", "adj_close", "close"))
    if closes is None or closes.empty:
        return 0.02 * fallback_price, 150.0, 0.0

    highs = _col_series(df, ("High", "high"))
    lows = _col_series(df, ("Low", "low"))

    last_close = float(closes.iloc[-1])
    ref_price = quote_price if quote_price and quote_price > 0 else last_close

    # Daily volatility in bps (20d realized)
    rets = closes.pct_change().dropna()
    if len(rets) >= 5:
        vol_20 = float(rets.tail(20).std(ddof=1))
        daily_vol_bps = max(50.0, min(1000.0, vol_20 * 10_000.0)) if math.isfinite(vol_20) else 150.0
    else:
        daily_vol_bps = 150.0

    # Last day return (incorporating live quote if moved from last stored close)
    if quote_price and quote_price > 0 and last_close > 0 and abs(quote_price - last_close) / last_close > 1e-6:
        last_day_return = (quote_price / last_close) - 1.0
    elif len(closes) >= 2 and float(closes.iloc[-2]) > 0:
        last_day_return = (last_close / float(closes.iloc[-2])) - 1.0
    else:
        last_day_return = 0.0

    # 20-day Average True Range
    if highs is not None and lows is not None and len(closes) >= 2:
        aligned = pd.DataFrame({"H": highs, "L": lows, "C": closes}).dropna()
        if len(aligned) >= 2:
            prev_c = aligned["C"].shift(1)
            tr = pd.concat(
                [
                    aligned["H"] - aligned["L"],
                    (aligned["H"] - prev_c).abs(),
                    (aligned["L"] - prev_c).abs(),
                ],
                axis=1,
            ).max(axis=1)
            atr_val = float(tr.tail(20).mean())
            if math.isfinite(atr_val) and atr_val > 0:
                return atr_val, daily_vol_bps, last_day_return

    return max(0.01, 0.02 * ref_price), daily_vol_bps, last_day_return


def _select_candidate_symbols(
    panel: Any,
    held_symbols: set[str],
    universe_symbols: list[str],
    top_n: int = 25,
) -> list[str]:
    """Select held symbols plus top momentum candidates for quotes and news checks."""
    scored: list[tuple[float, str]] = []
    for sym in universe_symbols:
        df = _extract_symbol_df(panel, sym)
        if df is None:
            continue
        closes = _col_series(df, ("Adj Close", "Close", "adj_close", "close"))
        if closes is None or len(closes) < 20:
            continue
        lookback = min(63, len(closes) - 1)
        base = float(closes.iloc[-1 - lookback])
        if base > 0:
            mom = (float(closes.iloc[-1]) / base) - 1.0
            scored.append((mom, sym))
    scored.sort(key=lambda item: item[0], reverse=True)
    candidates = [sym for _, sym in scored[:top_n]]
    if not candidates:
        candidates = universe_symbols[:top_n]
    ordered = sorted(held_symbols | set(candidates))
    return ordered


def _count_trading_days_elapsed(panel: Any, last_rebal_date: str, as_of_date: str) -> int:
    """Count trading days elapsed strictly after last_rebal_date up to as_of_date."""
    if last_rebal_date >= as_of_date:
        return 0
    if isinstance(panel, dict):
        for df in panel.values():
            if isinstance(df, pd.DataFrame) and not df.empty:
                idx = pd.to_datetime(df.index).strftime("%Y-%m-%d")
                days = [d for d in idx if last_rebal_date < d <= as_of_date]
                if days:
                    return len(set(days))
    elif isinstance(panel, pd.DataFrame) and not panel.empty:
        idx = pd.to_datetime(panel.index).strftime("%Y-%m-%d")
        days = [d for d in idx if last_rebal_date < d <= as_of_date]
        if days:
            return len(set(days))
    return int(np.busday_count(last_rebal_date, as_of_date))


class PaperTradingDaemon:
    """Autonomous paper-trading loop managing stops, RSS news guards, and rebalances."""

    def __init__(
        self,
        config: StrategyConfig,
        broker: BrokerAdapter | None = None,
        provider: YahooDataProvider | None = None,
        news_analyzer: YahooRSSNewsAnalyzer | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.logger = _setup_logger(self.config.log_path)
        self.sector_map = dict(SECTOR_MAP)

        if broker is not None:
            self.broker = broker
        else:
            self.broker = LocalPaperBroker(self.config, sector_map=self.sector_map)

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

        self._strategy: HybridEquityAlphaStrategy | None = None
        self._stop_requested: bool = False
        self._register_signals()

    def _get_strategy(self) -> HybridEquityAlphaStrategy:
        if self._strategy is None:
            from quantbot.strategy import HybridEquityAlphaStrategy

            self._strategy = HybridEquityAlphaStrategy(self.config)
        return self._strategy

    def _register_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle_stop(signum: int, _frame: Any) -> None:
            self.logger.info("Received signal %s; requesting graceful shutdown.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

    def _get_last_rebalance_date(self) -> str | None:
        getter = getattr(self.broker, "get_last_rebalance_date", None)
        if callable(getter):
            return getter()
        return None

    def _set_last_rebalance_date(self, date_str: str) -> None:
        setter = getattr(self.broker, "set_last_rebalance_date", None)
        if callable(setter):
            setter(date_str)

    def _init_learner(self, panel: Any) -> Any:
        """Load persisted AdaptiveQuantLearner state or bootstrap from historical panel."""
        try:
            from quantbot.learner import AdaptiveQuantLearner
        except Exception as exc:
            self.logger.warning("AdaptiveQuantLearner unavailable: %s", exc)
            return None

        loader = getattr(self.broker, "load_learner_state", None)
        loaded_state = loader() if callable(loader) else None
        if loaded_state is not None:
            return AdaptiveQuantLearner(self.config, state=loaded_state)

        learner = AdaptiveQuantLearner(self.config)
        state_saver = getattr(self.broker, "save_learner_state", None)
        pm_recorder = getattr(self.broker, "record_postmortem", None)
        ev_recorder = getattr(self.broker, "record_learning_event", None)

        try:
            boot_state, boot_pms, boot_events = learner.bootstrap_from_history(panel, self.sector_map)
            learner = AdaptiveQuantLearner(self.config, state=boot_state)
            if callable(state_saver):
                state_saver(learner.state)
            if callable(pm_recorder):
                for pm in boot_pms:
                    pm_recorder(pm)
            if callable(ev_recorder):
                for ev in boot_events:
                    ev_recorder(ev)
            self.logger.info(
                "Bootstrapped learner state from history (postmortems=%d, events=%d, stop=%.1f%%)",
                len(boot_pms),
                len(boot_events),
                learner.state.dynamic_stop_pct * 100.0,
            )
            return learner
        except Exception as exc:
            self.logger.warning(
                "Learner bootstrap_from_history failed (%s); falling back to default_state.",
                exc,
            )
            default_state = AdaptiveQuantLearner.default_state(self.config)
            learner = AdaptiveQuantLearner(self.config, state=default_state)
            if callable(state_saver):
                try:
                    state_saver(learner.state)
                except Exception:
                    pass
            return learner

    def _record_closed_trade_postmortem(
        self,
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
            pm_recorder = getattr(self.broker, "record_postmortem", None)
            if callable(pm_recorder):
                pm_recorder(pm)
        except Exception as exc:
            self.logger.warning("Failed recording closed-trade postmortem for %s: %s", symbol, exc)

    def run_once(self, force_rebalance: bool = False) -> dict[str, Any]:
        """Execute a single monitoring, risk-guard, and optional rebalance cycle."""
        from quantbot.calendar_us import is_market_open, last_trading_day, ny_now

        now = ny_now()
        market_open = bool(is_market_open(now))
        ltd = last_trading_day(now.date())
        as_of_date = ltd.isoformat() if isinstance(ltd, date) else str(ltd)
        now_iso = datetime.now(timezone.utc).isoformat()

        universe_symbols = list(self.sector_map.keys())
        panel = _call_fetch_universe_panel(self.provider, universe_symbols, refresh=False)

        positions: dict[str, Position] = self.broker.get_positions()
        held_symbols = set(positions.keys())
        candidate_symbols = _select_candidate_symbols(panel, held_symbols, universe_symbols, top_n=25)
        for sym in candidate_symbols:
            assert_tradable_equity(sym, "EQUITY")

        quotes: dict[str, Quote] = self.provider.fetch_live_quotes(candidate_symbols)
        snapshot = self.broker.mark_to_market(quotes)

        news_risks: dict[str, NewsRiskSummary] = self.news_analyzer.fetch_batch_news_risk(
            candidate_symbols
        )
        recorder = getattr(self.broker, "record_news_alerts", None)
        if callable(recorder):
            recorder(news_risks)

        red_flag_symbols = [sym for sym, nr in news_risks.items() if nr.red_flag]
        for sym in red_flag_symbols:
            self.logger.warning(
                "News red flag for %s (score=%.2f, headlines=%d)",
                sym,
                news_risks[sym].score,
                news_risks[sym].headline_count,
            )

        learner = self._init_learner(panel)
        if learner is not None:
            pending_getter = getattr(self.broker, "get_pending_stop_evals", None)
            pending_stops = pending_getter() if callable(pending_getter) else []
            if pending_stops:
                try:
                    matured_pms, matured_evs = learner.evaluate_matured_stops(
                        as_of_date, pending_stops, panel
                    )
                    pm_recorder = getattr(self.broker, "record_postmortem", None)
                    if callable(pm_recorder):
                        for pm in matured_pms:
                            pm_recorder(pm)
                    ev_recorder = getattr(self.broker, "record_learning_event", None)
                    if callable(ev_recorder):
                        for ev in matured_evs:
                            ev_recorder(ev)
                    if matured_pms or matured_evs:
                        state_saver = getattr(self.broker, "save_learner_state", None)
                        if callable(state_saver):
                            state_saver(learner.state)
                except Exception as exc:
                    self.logger.warning("Failed evaluating matured stops: %s", exc)

            try:
                ic_event = learner.update_quarterly_ic(as_of_date, panel, self.sector_map)
                if ic_event is not None:
                    ev_recorder = getattr(self.broker, "record_learning_event", None)
                    if callable(ev_recorder):
                        ev_recorder(ic_event)
            except Exception as exc:
                self.logger.warning("Quarterly IC update failed: %s", exc)

        eff_stop_pct = (
            float(learner.state.dynamic_stop_pct)
            if learner is not None
            else float(self.config.stop_loss_min_pct)
        )

        fills_summary: list[dict[str, Any]] = []
        stops_triggered: list[str] = []
        stopped_today: set[str] = set()

        # 1. Trailing stop & news red-flag defensive exits
        for sym, pos in list(positions.items()):
            quote = quotes.get(sym)
            ref_price = quote.price if (quote and quote.price > 0) else pos.last_price
            inst_type = quote.instrument_type if quote else "EQUITY"
            sym_df = _extract_symbol_df(panel, sym)
            atr_20, daily_vol_bps, last_day_ret = _compute_symbol_risk_metrics(sym_df, ref_price)

            stop_dist = max(
                self.config.stop_loss_atr_mult * atr_20,
                eff_stop_pct * pos.peak_price,
            )
            trailing_hit = ref_price < (pos.peak_price - stop_dist)
            nr = news_risks.get(sym)
            news_hit = bool(nr is not None and nr.red_flag and last_day_ret <= -0.04)

            if trailing_hit or news_hit:
                reason = "trailing_stop" if trailing_hit else "news_red_flag_drop"
                cid = f"{'stop' if trailing_hit else 'news'}-{as_of_date}-{sym}"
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
                    fill = self.broker.submit_order(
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
                    self.logger.warning(
                        "Defensive exit %s (%s): qty=%.4f @ %.2f",
                        sym,
                        reason,
                        fill.quantity,
                        fill.fill_price,
                    )
                except Exception as exc:
                    self.logger.error("Failed defensive exit for %s: %s", sym, exc)

        # 2. Scheduled or forced rebalance
        last_rebal = self._get_last_rebalance_date()
        days_elapsed = (
            _count_trading_days_elapsed(panel, last_rebal, as_of_date)
            if last_rebal is not None
            else self.config.rebalance_every_n_days
        )
        should_rebalance = force_rebalance or last_rebal is None or (
            days_elapsed >= self.config.rebalance_every_n_days
        )

        rebalanced = False
        if should_rebalance:
            positions = self.broker.get_positions()
            snapshot = self.broker.get_snapshot()
            strategy = self._get_strategy()
            sig_params = inspect.signature(strategy.compute_signals).parameters
            if learner is not None and "learner_state" in sig_params:
                target: TargetPortfolio = strategy.compute_signals(
                    as_of_date,
                    panel,
                    self.sector_map,
                    set(positions.keys()),
                    news_risks,
                    learner_state=learner.state,
                )
            else:
                target = strategy.compute_signals(
                    as_of_date,
                    panel,
                    self.sector_map,
                    set(positions.keys()),
                    news_risks,
                )

            target_weights = {
                sym: w
                for sym, w in target.weights.items()
                if sym not in stopped_today and w > 0.0
            }
            for sym in target_weights:
                assert_tradable_equity(sym, "EQUITY")

            missing_quote_syms = [s for s in target_weights if s not in quotes]
            if missing_quote_syms:
                extra_quotes = self.provider.fetch_live_quotes(missing_quote_syms)
                quotes.update(extra_quotes)

            signal_map = {s.symbol: s for s in target.signals}
            min_trade_dollars = max(15.0, 0.005 * snapshot.equity)
            band_dollars = max(min_trade_dollars, self.config.rebalance_band_pct * snapshot.equity)

            sell_orders: list[tuple[Order, float, str | None]] = []
            buy_orders: list[tuple[Order, float, str | None]] = []

            # Build SELL orders (full exits + trims beyond no-trade band)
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
                    sell_qty = pos.quantity if target_w <= 0.0 else min(pos.quantity, (-delta_val) / ref_price)
                    if sell_qty > 1e-6:
                        sig = signal_map.get(sym)
                        sym_df = _extract_symbol_df(panel, sym)
                        _, vol_bps, _ = _compute_symbol_risk_metrics(sym_df, ref_price)
                        if sig and sig.annualized_vol > 0:
                            vol_bps = max(50.0, (sig.annualized_vol / math.sqrt(252.0)) * 10_000.0)
                        sell_orders.append(
                            (
                                Order(
                                    client_order_id=f"rebal-{as_of_date}-{sym}-SELL",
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

            # Execute SELLS first to free cash
            for order, vol_bps, inst_type in sell_orders:
                pre_pos = positions.get(order.symbol)
                try:
                    fill = self.broker.submit_order(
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
                    self.logger.error("Rebalance SELL failed for %s: %s", order.symbol, exc)

            # Refresh snapshot & positions after sells
            snapshot = self.broker.get_snapshot()
            positions = self.broker.get_positions()
            available_cash = snapshot.cash

            # Build BUY orders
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
                                    client_order_id=f"rebal-{as_of_date}-{sym}-BUY",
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
                    fill = self.broker.submit_order(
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
                    self.logger.error("Rebalance BUY failed for %s: %s", order.symbol, exc)

            self._set_last_rebalance_date(as_of_date)
            rebalanced = True
            self.logger.info(
                "Rebalance complete for %s (regime_breadth=%.2f, gross_exposure=%.2f, orders=%d)",
                as_of_date,
                target.regime_breadth,
                target.gross_exposure,
                len(fills_summary),
            )

        # 3. Final mark-to-market, learner persistence & heartbeat
        snapshot = self.broker.mark_to_market(quotes)
        if learner is not None:
            state_saver = getattr(self.broker, "save_learner_state", None)
            if callable(state_saver):
                try:
                    state_saver(learner.state)
                except Exception as exc:
                    self.logger.warning("Failed saving learner state at cycle end: %s", exc)

        ram_mb = get_process_ram_mb()
        hb_note = (
            f"as_of={as_of_date} rebalanced={rebalanced} "
            f"orders={len(fills_summary)} stops={len(stops_triggered)}"
        )
        hb_recorder = getattr(self.broker, "record_heartbeat", None)
        if callable(hb_recorder):
            hb_recorder(market_open=market_open, status="OK", note=hb_note)

        summary = {
            "timestamp": snapshot.timestamp,
            "as_of_date": as_of_date,
            "market_open": market_open,
            "rebalanced": rebalanced,
            "orders_executed": len(fills_summary),
            "fills": fills_summary,
            "stops_triggered": stops_triggered,
            "news_red_flags": red_flag_symbols,
            "equity": snapshot.equity,
            "cash": snapshot.cash,
            "gross_exposure": snapshot.gross_exposure,
            "positions_count": snapshot.positions_count,
            "drawdown_pct": snapshot.drawdown_pct,
            "ram_mb": ram_mb,
            "dynamic_stop_pct": (
                float(learner.state.dynamic_stop_pct)
                if learner is not None
                else float(self.config.stop_loss_min_pct)
            ),
            "factor_weights": (
                [float(w) for w in learner.state.factor_weights]
                if learner is not None
                else [float(w) for w in self.config.prior_factor_weights]
            ),
        }
        self.logger.info(
            "Cycle done: equity=$%.2f cash=$%.2f pos=%d dd=%.2f%% ram=%.1fMB",
            snapshot.equity,
            snapshot.cash,
            snapshot.positions_count,
            snapshot.drawdown_pct * 100.0,
            ram_mb,
        )
        return summary

    def _sleep_interruptible(self, seconds: int) -> None:
        remaining = max(0, int(seconds))
        while remaining > 0 and not self._stop_requested:
            time.sleep(1)
            remaining -= 1

    def run_forever(self, poll_seconds: int = 300, max_cycles: int | None = None) -> None:
        """Continuously run trading cycles until stopped or max_cycles reached."""
        from quantbot.calendar_us import is_market_open, ny_now, seconds_until_next_check

        cycles = 0
        self.logger.info(
            "Starting PaperTradingDaemon (poll_seconds=%d, max_cycles=%s).",
            poll_seconds,
            max_cycles,
        )
        while not self._stop_requested:
            try:
                self.run_once(force_rebalance=False)
            except Exception as exc:
                self.logger.exception("Unhandled error during daemon cycle: %s", exc)
                hb_recorder = getattr(self.broker, "record_heartbeat", None)
                if callable(hb_recorder):
                    try:
                        hb_recorder(
                            market_open=bool(is_market_open(ny_now())),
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

        self.logger.info("PaperTradingDaemon stopped cleanly after %d cycle(s).", cycles)
