# Inventario de Refactorización y Baseline — Pasada 1 (Secciones A y B)

- **Commit `HEAD` previo al refactor:** `f9fbd89bd67c6c1433d098051704ecd47ba557cd`
- **Baseline de tests previo (`pytest -v`):** `57 passed in 9.96s`
- **Fixture determinista offline previo al refactor:** [`tests/fixtures/baseline_f9fbd89.json`](../tests/fixtures/baseline_f9fbd89.json)
  - Sintético (`synthetic: true`), semilla `2026`, `24` acciones balanceadas en los 9 sectores de `UNIVERSE_STOCKS`, `460` sesiones hábiles desde `2023-01-02`, caída inducida en índice `0` (`bars 275:290`, drift `-0.025`), capital inicial `$3,000.00`.
  - `hybrid_alpha`: `2023-12-19..2024-10-04` (`209` sesiones), `eq_sha16 = 247eb97fbdcabf81`, `NAV_final = 3627.079622`, `trades = 9`, `turnover = 1.34702558`.
  - `pure_momentum`: `2023-12-19..2024-10-04` (`209` sesiones), `eq_sha16 = d96b40d8d7ea6f6a`, `NAV_final = 3673.281938`, `trades = 9`, `turnover = 2.03110524`.
  - `equal_weight_stocks`: `2023-12-19..2024-10-04` (`209` sesiones), `eq_sha16 = fe1dee02752a5fa4`, `NAV_final = 3380.541492`, `trades = 106`, `turnover = 0.81943494`.

> **Alcance:** Esta pasada implementa únicamente **A (inventario y baseline)** y **B (una implementación por regla, contratos temporales/contables explícitos, métricas con nulos y artefactos versionados v2)**. Las secciones **C (items 6–10)** y **D (items 11–12)** quedan fuera para pasadas separadas.

---

## 1. Tabla de inventario completo (A.1)

| Símbolo / Archivo | Llamadores verificados | Tipo de duplicación | Diferencia intencional o deriva | Implementación canónica propuesta / aplicada | Test de paridad |
|---|---|---|---|---|---|
| `backtest.run_backtest` vs `arena.run_strategy_backtest` (`src/quantbot/backtest.py`, `src/quantbot/arena.py`) | `cli._cmd_backtest`, `backtest.run_full_evaluation`, `learner.bootstrap_from_history`, `arena.run_arena_backtest`, `tests/test_strategy_and_backtest.py`, `tests/test_arena.py` | **Duplicado semántico** (~180 líneas de bucle diario repetido: warmup, ejecución next-open, MTM, stops/cooldowns, bandas, rebalanceo) | `run_backtest` soporta `annual_drag` y `AdaptiveQuantLearner`; `run_strategy_backtest` parametriza `StrategyProfile` y `macro_panel`. **Deriva menor:** en `arena.py` no había logs de órdenes/fills ni política explícita de `open` faltante | `backtest.run_portfolio_simulation(...)` como único bucle diario; `run_backtest` y `arena.run_strategy_backtest` son adaptadores finos | `test_baseline_parity_against_f9fbd89_fixture`, `test_temporal_order_close_signal_next_open_fill_and_sells_before_buys` |
| `backtest.run_equal_weight_stock_baseline` (`src/quantbot/backtest.py`) | `backtest.run_full_evaluation` (aún **no** integrado en Arena; se hará en C.6) | **Duplicado semántico** (bucle diario propio) | **Diferencia intencional:** cadencia `monthly_calendar_change`, sin warmup (`calendar[0]`), sin stops, sin banda de drift (`min_order=$1`, `0%`), selección por `close >= min_price` | Reutiliza `backtest.run_portfolio_simulation(...)` con `rebalance_mode="monthly_calendar_change"`, `use_warmup=False`, `StopLossPolicy(enabled=False)`, `RebalanceOrderPolicy(min_order_dollars_floor=1.0, use_band_for_existing=False)` | `test_baseline_parity_against_f9fbd89_fixture` |
| `backtest.compute_metrics`, `_execute_pending_orders`, `_build_calendar`, `_compute_atr_20`, `_get_price_at` | `backtest.py`, `arena.py`, `cli.py` (indirecto) | Ninguna (ya reutilizadas desde Arena) | `compute_metrics` devolvía `0.0` y `99.99` en casos degenerados y no separaba órdenes/fills/cierres | Conservadas en `backtest.py`; `compute_metrics` devuelve `None` + `null_reasons` y añade `total_orders`, `total_fills`, `closed_trades`, `metric_status`; `_execute_pending_orders` delega en `_execute_pending_orders_detailed` | `test_compute_metrics_null_states_and_orders_fills_trades_separation`, `test_missing_open_explicit_policies` |
| `project_constrained_weights` (`strategy.py:176-247` vs `strategies.py:147-212`) | `HybridEquityAlphaStrategy._project_weights`, `PureMomentumStrategy`, `QualityReversionStrategy`, `MacroOrderflowGammaStrategy` | **Duplicado exacto** (proyección iterativa de 30 pasos con topes individual, sector y suma ≤ 1.0) | Ninguna (mismo algoritmo y tolerancias) | `strategy.project_constrained_weights(...)`; `strategies.py` la importa directamente | `test_weight_and_sector_constraints`, `test_baseline_parity_against_f9fbd89_fixture` |
| `compute_hybrid_raw_factors` (`strategy.py:65-153` vs `learner.py:111-176`) | `HybridEquityAlphaStrategy._compute_single_metrics`, `AdaptiveQuantLearner.update_quarterly_ic` | **Duplicado exacto** con **deriva sutil** | En `strategy.py` se comprobaba `len(df_slice) < config.min_history_days`; en `learner.py` `max(252, config.min_history_days)` | `strategy.compute_hybrid_raw_factors(...)` con `min_bars = max(252, int(min_history_days))`; `learner._compute_raw_factors_at` delega en ella | `test_baseline_parity_against_f9fbd89_fixture`, `test_learner_zero_lookahead_at_t0` |
| `_get_column`, `_align_ts`, `_slice_as_of`, `_centered_percentile_rank` (`strategy.py` vs `learner.py`) | `strategy.py`, `strategies.py`, `backtest.py`, `arena.py`, `learner.py` | **Duplicado exacto** | Ninguna | Canónicas en `strategy.py`; `learner.py` mantiene wrappers finos por compatibilidad | `test_learner_zero_lookahead_at_t0`, `test_zero_lookahead_at_t0` |
| `strategies._compute_common_metrics` (`src/quantbot/strategies.py`) | Las 5 estrategias no-Hybrid de Arena | **No duplicado con Hybrid** (parecido visual) | **Diferencia intencional:** usa `z_20d` (20 días, clip `[-3, 3]`, `-3.5` bajo `SMA200`), `dvol_20` y `ret_6m`, frente al `z_10d` de Hybrid | **Conservada separada** por diseño; no se unifica por parecido visual | `test_all_arena_strategies_zero_lookahead`, `test_baseline_parity_against_f9fbd89_fixture` |
| `TAF_FEE_PER_SHARE`, `SEC_FEE_PER_DOLLAR`, `compute_sell_reg_fee` (`backtest.py` vs `broker.py:387`) | `backtest._execute_pending_orders_detailed`, `broker.LocalPaperBroker.submit_order` | **Duplicado exacto** (constantes regulatorias de venta `0.000166` y `0.0000278` hardcodeadas en ambos módulos) | Ninguna | Canónicas en `config.py` (`compute_sell_reg_fee`) | `test_temporal_order_close_signal_next_open_fill_and_sells_before_buys` |
| `daemon.py` vs `arena.py` (`PaperTradingDaemon` vs `ArenaDaemon`) | `cli.py` (`run-once`/`daemon` vs `arena-run`/`arena-daemon`), `scripts/start_bot.sh`, `deploy/quant-paper-bot.service` (`arena-daemon`), tests | **Dos entradas públicas** que ya comparten `_call_fetch_universe_panel`, `_compute_symbol_risk_metrics`, `_count_trading_days_elapsed`, `_extract_symbol_df`, `_select_candidate_symbols` | **Diferencia intencional:** `PaperTradingDaemon` gestiona una sola cartera (`LocalPaperBroker` o `AlpacaPaperBroker`); `ArenaDaemon` gestiona 6 carteras locales + macro/GEX/intradía 5m. **Deriva corregida:** `ArenaDaemon` y `get_arena_live_status` sobrescribían `top_k`, `rebalance_every_n_days` y `stop_loss_min_pct` de `hybrid_alpha`; ahora usan `effective_strategy_config` | Se conservan ambas entradas; `effective_strategy_config` elimina la deriva de configuración de `hybrid_alpha` | `test_hybrid_config_diff_backtest_vs_arena_paper`, `test_paper_trading_daemon_cycles_and_red_flag_block`, `test_arena_daemon_and_web_api_endpoints` |
| `report.py` vs `web_panel.py` | `cli._cmd_backtest`, `cli._cmd_arena_backtest`, `cli._cmd_report`, `cli._cmd_web`, `scripts/start_panel.sh`, `deploy/quant-web-panel.service` | **Dos presentaciones** (HTML estático autocontenido vs servidor HTTP `GET`-only LAN) | `report.py` tenía `_compute_drawdown_series` como fallback si el JSON no traía `drawdown`; ahora prioriza el `drawdown` exportado por el motor | Ningún segundo motor de métricas; ambos consumen `metrics` y metadatos v2 verbatim desde JSON | `test_versioned_panel_artifacts_and_no_second_metric_engine`, `test_web_panel_endpoints_and_readonly` |
| `learner.record_closed_trade` (`src/quantbot/learner.py`) | `backtest.run_portfolio_simulation`, `daemon.PaperTradingDaemon`, `arena.ArenaDaemon` | Ninguna (regla única con **deriva de strings**) | **Deriva corregida:** backtest emitía `"STOP_LOSS"` y los daemons live emitían `"trailing_stop"`, por lo que los stops live no entraban en `PENDING_STOP_EVAL` ni actualizaban `symbol_loss_streaks` | `STOP_EXIT_REASONS = ("STOP_LOSS", "TRAILING_STOP")` | `test_hybrid_config_diff_backtest_vs_arena_paper` |
| Normalización OHLCV / fecha efectiva / ATR-20 / serialización | `backtest._normalize_df`, `macro._to_naive_ny_ts`, `strategies._ensure_lowercase_ohlcv`, `daemon._compute_symbol_risk_metrics`, `microstructure._compute_atr_series`, `cli._to_serializable` | **Variantes que divergen** (no unificadas en A/B para no alterar contratos temporales ni live antes de C) | `backtest._compute_atr_20` usa media simple sobre `20` barras previas; `microstructure._compute_atr_series` usa `rolling(20, min_periods=1)`; `daemon._compute_symbol_risk_metrics` mezcla cotización live y `tail(20)`; `macro._to_naive_ny_ts` convierte a `NY_TZ` antes de quitar tzinfo mientras `backtest._normalize_df` solo hace `tz_localize(None)` | Registrado explícitamente; las diferencias temporales se abordarán en Sección C (matriz de disponibilidad y `available_at`) | `test_evaluate_macro_regime_zero_lookahead`, `test_structural_levels_and_orderflow_zero_lookahead` |
| `data_provider.py`, `macro.py`, `microstructure.py`, `news_sentiment.py`, `calendar_us.py` | Proveedores de datos, filtros y calendario | Ninguna en esta pasada (fuera de alcance A/B) | Se auditarán en detalle de disponibilidad, `adjclose`/dividendos, `^SP500TR`, y live-only GEX/5m/RSS en Sección C | Sin cambios de lógica en A/B | Tests existentes sin cambios (`57/57`) |
| `scripts/start_bot.sh`, `scripts/start_panel.sh`, `scripts/install_systemd.sh`, `deploy/*.service` | Lanzadores y servicios `systemd --user` | Ninguna | `quant-paper-bot.service` ejecuta `arena-daemon --poll-seconds 300`; `quant-web-panel.service` ejecuta `web --host 0.0.0.0 --port 8501` | Sin cambios; sintaxis verificada con `bash -n scripts/*.sh` | `test_shell_scripts_syntax` |

---

## 2. Diferencias de configuración y ejecución: Hybrid Backtest vs Arena Paper

Consultable programáticamente vía `arena.inspect_hybrid_backtest_vs_arena_paper_diff(config)`:

### A. Campos de `StrategyConfig`
- **Antes (`f9fbd89`):** `ArenaDaemon.__init__` y `get_arena_live_status` reemplazaban `top_k`, `rebalance_every_n_days` y `stop_loss_min_pct` con los valores fijos de `STRATEGY_PROFILES["hybrid_alpha"]` (`8`, `21`, `0.25`), ignorando overrides CLI/env (`--top-k`, `QUANTBOT_REBALANCE_DAYS`, etc.) que `backtest.run_backtest` sí respetaba.
- **Después (A/B):** `effective_strategy_config(config, "hybrid_alpha")` preserva `config.top_k`, `config.rebalance_every_n_days` y `config.stop_loss_min_pct` (cambiando solo `paper_db_path`). Las otras 5 estrategias de Arena siguen usando los parámetros de su `StrategyProfile`.

### B. Diferencias de ejecución y señal que se conservan explícitas
| Aspecto | `backtest.run_backtest` | `ArenaDaemon` (Paper) | Estado |
|---|---|---|---|
| Slippage | Plano `config.base_slippage_bps` | `max(config.base_slippage_bps, 0.02 * daily_vol_bps)` | Diferencia intencional explícita |
| Evaluación de stop | Al cierre `close[t]`, fill como pronto en `open[t+1]` (`close_trigger_next_open_fill`, **NO intradía**) | Cotización live inmediata con fill `MARKET` simulado | Diferencia intencional explícita |
| Cooldown tras stop | `config.cooldown_days` sesiones bursátiles persistentes | `stopped_today` en memoria (no persistido entre reinicios) | Divergencia conocida pendiente |
| Filtro de noticias RSS | `None` (sin histórico verificable) | Bloqueo `red_flag` + salida defensiva si retorno ≤ `-4%` | Dato solo en vivo |
| Sizing y redondeo de compras | Float exacto hasta efectivo disponible | Margen `0.995` del efectivo + truncado a `6` decimales | Margen de seguridad live intencional |
| Cadencia IC trimestral | `i >= learning_horizon_days and i % learning_horizon_days == 0` | Por ciclo si `trading_days_since_last >= learning_horizon_days` | Diferencia de cadencia conocida |

---

## 3. Convenciones de `compute_metrics` (esquema v2.0)

- **Base de anualización:** `252` sesiones bursátiles.
- **Tasa libre de riesgo (`rf`):** `0.0`.
- **Retorno diario:** `r_t = NAV_t / NAV_{t-1} - 1`.
- **CAGR:** `(NAV_end / NAV_start) ** (252.0 / (N_sessions - 1)) - 1`.
- **Volatilidad anualizada:** `std(r_t, ddof=1) * sqrt(252.0)`.
- **Sharpe convencional diario:** `(mean(r_t) * 252.0) / ann_vol` (`rf=0`, `ddof=1`).
- **Sortino:** `(mean(r_t) * 252.0) / sqrt(mean(min(0, r_t)^2) * 252.0)` (objetivo `0`, **todas** las observaciones en el denominador).
- **Max Drawdown:** `min_t(NAV_t / cummax(NAV_t) - 1)`.
- **Calmar:** `cagr / abs(max_drawdown)`.
- **Turnover anualizado (one-way):** `0.5 * turnover_dollars / (mean(NAV) * ((N_sessions - 1) / 252.0))`.
- **Separación de contadores:**
  - `total_orders`: total de órdenes registradas (`FILLED`, `PARTIAL`, `EXPIRED_MISSING_OPEN`, `REJECTED_MISSING_OPEN`, `CARRIED`, `SKIPPED_*`).
  - `total_fills`: total de ejecuciones (`BUY` + `SELL`).
  - `total_trades`: registros de realización de venta (`REBALANCE_TRIM`, `REBALANCE_EXIT`, `STOP_LOSS`, `EW_TRIM`, `EW_EXIT`).
  - `closed_trades`: subconjunto de `total_trades` con `is_full_exit == True`.
- **Estados nulos explícitos (`metric_status` y `null_reasons`):**
  - Serie vacía o toda `NaN` → `metric_status = "INSUFFICIENT_DATA"`, métricas en `null`.
  - Serie constante (`ann_vol <= 1e-12`) → `metric_status = "DEGENERATE_SERIES"`, `sharpe = null` (`zero_return_volatility`), `sortino = null` (`zero_downside_deviation`), `calmar = null` (`zero_max_drawdown`).
  - Sin operaciones perdedoras (`gross_loss <= 1e-12`) → `profit_factor = null` (`no_losing_trades_zero_gross_loss`), eliminando el antiguo centinela `99.99`.
  - Sin operaciones de venta → `win_rate = null`, `profit_factor = null` (`no_closed_or_sell_trades`).
- **Política de `open` faltante:** explícita y configurable (`"expire"` por defecto para preservar paridad con `f9fbd89`, `"reject"`, o `"retry_next_session"`).

---

## 4. Pendiente para siguientes pasadas (fuera de alcance A/B)

- **Pasada 2 — Sección C (items 6–10):** integración de EW del universo + variante EW escalado por presupuesto macro en Arena; S&P 500 TR (`^SP500TR`) vs precio (`^GSPC`) y auditoría de splits/dividendos; eliminación de `bfill`/`ffill` en gráficos; etiquetado de subperiodos vs walk-forward purgado; matriz completa de señales Macro/OF/GEX (`observed_at`, `available_at`, exacto/proxy/ausente).
- **Pasada 3 — Sección D (items 11–12):** prerregistro, ablaciones, rejilla de costes efectiva (`config.stress_slippage_bps`), intervalos por bootstrap pareado por bloques, White Reality Check y diagnóstico DSR.
