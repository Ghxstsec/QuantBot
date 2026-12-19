# QuantBot Workspace Rules

## Domain Invariants

- **Strictly 0% ETFs / 100% Individual US Equities**: Every tradable symbol must
  pass `assert_tradable_equity(symbol, instrument_type)` (rejecting `ETF_DENYLIST`,
  `^` index tickers, and any `instrumentType != "EQUITY"` by raising
  `NonEquityInstrumentError`). Read-only benchmarks (`^GSPC`) and macro tickers
  (`MACRO_SYMBOLS`) must remain isolated in read-only data paths.
- **Zero Look-Ahead Bias**: All strategies, `AdaptiveQuantLearner`, macro regime
  evaluators, and microstructure/pivot calculations must strictly slice data to
  `<= as_of_date`, execute backtest orders at `open[t+1]`, and keep mutation-based
  zero-look-ahead tests passing.
- **Paper Trading Only**: Keep Alpaca endpoints hardcoded to
  `https://paper-api.alpaca.markets` and never add live-money order execution.

## Architecture & Operations

- **Read-Only Web Panel**: `web_panel.py` must only accept `GET` requests
  (returning `405` on mutating methods) and open SQLite databases strictly with
  `?mode=ro` URI mode so it never blocks WAL writers.
- **Parallel Modular Delegation**: When implementing independent modules in
  parallel, prefer `flash` subagents with concise, exact interface contracts
  and strictly disjoint file assignments.

## Verification & Public Repo Hygiene

- Never commit runtime artifacts (`data/`, `reports/`, `*.db*`, `*.log`),
  `.env` secrets, personal paths, private/Tailscale IPs, or machine-specific
  hardware/OS strings.
- Run `pytest -v` (and `bash -n scripts/*.sh` when editing shell scripts) after
  changes before committing or pushing.
