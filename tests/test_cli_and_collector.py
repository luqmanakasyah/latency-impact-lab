import json
from pathlib import Path

import polars as pl
from typer.testing import CliRunner

from latency_lab.cli import app
from latency_lab.collectors.binance import parse_book_ticker

runner = CliRunner()


def test_binance_book_ticker_parser_preserves_exchange_and_receive_times() -> None:
    message = {
        "u": 400900217,
        "s": "BNBUSDT",
        "b": "25.35190000",
        "B": "31.21000000",
        "a": "25.36520000",
        "A": "40.66000000",
        "E": 1_700_000_000_123,
    }
    event = parse_book_ticker(
        message, wall_ts_ns=1_700_000_000_500_000_000, mono_ts_ns=99, capture_id="live-test"
    )
    assert event.sequence_id == 400900217
    assert event.exchange_ts_ns == 1_700_000_000_123_000_000
    assert event.receive_wall_ts_ns == 1_700_000_000_500_000_000
    assert event.bid_price_1 < event.ask_price_1


def test_cli_builds_reproducible_experiment_summary_and_html_report(tmp_path: Path) -> None:
    events = tmp_path / "events.parquet"
    experiment = tmp_path / "experiment.parquet"
    summary = tmp_path / "summary.json"
    report = tmp_path / "report.html"

    result = runner.invoke(
        app, ["generate-synthetic", "--rows", "2000", "--seed", "17", "--output", str(events)]
    )
    assert result.exit_code == 0, result.output
    assert events.exists()

    result = runner.invoke(
        app,
        [
            "experiment",
            "--input",
            str(events),
            "--output",
            str(experiment),
            "--delays",
            "0,1,2,5,10",
        ],
    )
    assert result.exit_code == 0, result.output
    frame = pl.read_parquet(experiment)
    assert frame["scenario_id"].n_unique() == 5

    result = runner.invoke(app, ["analyse", "--input", str(experiment), "--output", str(summary)])
    assert result.exit_code == 0, result.output
    payload = json.loads(summary.read_text())
    assert payload["n_rows"] == frame.height
    assert payload["scenarios"] == [
        "baseline",
        "delay-1ms",
        "delay-2ms",
        "delay-5ms",
        "delay-10ms",
    ]
    assert "paired_effects" in payload
    assert all(effect["block_length"] > 1 for effect in payload["paired_effects"])
    assert "regression" in payload
    assert "ml_ablation" in payload
    assert payload["ml_ablation"]["split"] == "purged_chronological_grouped"

    result = runner.invoke(
        app,
        ["report", "--input", str(experiment), "--summary", str(summary), "--output", str(report)],
    )
    assert result.exit_code == 0, result.output
    html = report.read_text()
    assert "Latency Impact Lab" in html
    assert "Methodology and limitations" in html
    assert "Latency regression" in html
    assert "Chronological ML ablation" in html
