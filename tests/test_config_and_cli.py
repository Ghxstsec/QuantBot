"""Tests for portable StrategyConfig.from_env, CLI global flags, and shell scripts."""

from __future__ import annotations

from pathlib import Path
import subprocess

from quantbot.cli import build_parser
from quantbot.config import StrategyConfig


def test_strategy_config_from_env(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "custom_data"
    reports_dir = tmp_path / "custom_reports"
    monkeypatch.setenv("QUANTBOT_INITIAL_CAPITAL", "5500")
    monkeypatch.setenv("QUANTBOT_TOP_K", "6")
    monkeypatch.setenv("QUANTBOT_REBALANCE_DAYS", "15")
    monkeypatch.setenv("QUANTBOT_MAX_SINGLE_WEIGHT", "0.25")
    monkeypatch.setenv("QUANTBOT_MAX_SECTOR_WEIGHT", "0.45")
    monkeypatch.setenv("QUANTBOT_SLIPPAGE_BPS", "8.5")
    monkeypatch.setenv("QUANTBOT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("QUANTBOT_REPORTS_DIR", str(reports_dir))

    cfg = StrategyConfig.from_env()
    assert cfg.initial_capital == 5500.0
    assert cfg.top_k == 6
    assert cfg.rebalance_every_n_days == 15
    assert cfg.max_single_weight == 0.25
    assert cfg.max_sector_weight == 0.45
    assert cfg.base_slippage_bps == 8.5
    assert cfg.data_dir == data_dir
    assert cfg.reports_dir == reports_dir
    assert cfg.cache_db_path == data_dir / "market_cache.db"
    assert cfg.paper_db_path == data_dir / "paper_trading.db"


def test_cli_parser_accepts_portable_overrides() -> None:
    parser = build_parser()

    args_bt = parser.parse_args(["backtest", "--capital", "5000", "--top-k", "6"])
    assert args_bt.command == "backtest"
    assert args_bt.capital == 5000.0
    assert args_bt.top_k == 6

    args_root = parser.parse_args(["--capital", "7500", "web", "--port", "9000"])
    assert args_root.command == "web"
    assert args_root.capital == 7500.0
    assert args_root.port == 9000


def test_shell_scripts_syntax() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "scripts/start_bot.sh",
        "scripts/start_panel.sh",
        "scripts/install_systemd.sh",
    ):
        proc = subprocess.run(
            ["bash", "-n", str(repo_root / rel)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {rel}: {proc.stderr}"
