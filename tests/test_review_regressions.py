import asyncio
import json
from pathlib import Path

import polars as pl
import pytest

from latency_lab.analysis.event_study import paired_effect
from latency_lab.analysis.ml import chronological_group_split, prepare_ml_splits
from latency_lab.analysis.regression import fit_latency_regression
from latency_lab.collectors.binance import collect_book_ticker, parse_book_ticker
from latency_lab.replay.impairment import ImpairmentScenario
from latency_lab.replay.runner import run_experiment
from latency_lab.reporting.report import build_html_report
from latency_lab.synthetic.generator import SyntheticConfig, generate_market_events


def test_replay_rejects_unsorted_timestamps_and_excludes_censored_horizons() -> None:
    frame = generate_market_events(SyntheticConfig(rows=30, seed=3))
    unsorted = frame.reverse()
    with pytest.raises(ValueError, match="strictly increasing"):
        run_experiment(unsorted, scenarios=[ImpairmentScenario("baseline")], decision_stride=10)

    result = run_experiment(
        frame,
        scenarios=[ImpairmentScenario("delay-10ms", delay_ms=10)],
        decision_stride=10,
    )
    assert result.height == 1
    assert (result["arrival_ts_ns"] - result["decision_ts_ns"]).min() >= 10_000_000
    assert (result["markout_ts_ns"] - result["arrival_ts_ns"]).min() >= 1_000_000
    assert result["realized_delay_ms"].to_list() == [10.0]


def test_drop_impairment_changes_available_feed_and_is_reported() -> None:
    frame = generate_market_events(SyntheticConfig(rows=2_000, seed=4))
    result = run_experiment(
        frame,
        scenarios=[ImpairmentScenario("drop", drop_probability=0.25, seed=9)],
        decision_stride=50,
    )
    assert result.height > 0
    assert result["dropped_event_count"].min() > 0
    assert result["drop_probability"].unique().to_list() == [0.25]


def test_paired_effect_rejects_duplicate_scenario_decisions() -> None:
    frame = pl.DataFrame(
        {
            "decision_id": [1, 1, 1],
            "scenario_id": ["baseline", "baseline", "delay"],
            "slippage_bps": [0.0, 0.1, 1.0],
        }
    )
    with pytest.raises(ValueError, match="unique"):
        paired_effect(frame, "baseline", "delay", "slippage_bps")


def test_purged_split_and_training_only_label_threshold() -> None:
    rows = []
    for decision_id in range(20):
        for scenario, delay in (("baseline", 0.0), ("delay", 5.0)):
            rows.append(
                {
                    "decision_id": decision_id,
                    "scenario_id": scenario,
                    "decision_ts_ns": decision_id * 10,
                    "markout_ts_ns": decision_id * 10 + 8,
                    "slippage_bps": float(
                        decision_id if scenario == "baseline" else decision_id + delay
                    ),
                    "spread_bps": 1.0,
                    "book_depth": 2.0,
                    "realized_delay_ms": delay,
                }
            )
    frame = pl.DataFrame(rows)
    train, test = chronological_group_split(frame, test_fraction=0.25, embargo_ns=2)
    assert train["markout_ts_ns"].max() < test["decision_ts_ns"].min() - 2

    labelled_train, labelled_test, threshold = prepare_ml_splits(
        frame, test_fraction=0.25, embargo_ns=2
    )
    expected = train.filter(pl.col("scenario_id") == "baseline")["slippage_bps"].quantile(0.9)
    assert threshold == expected
    assert "poor_execution" in labelled_train.columns
    assert "poor_execution" in labelled_test.columns


def test_regression_uses_time_block_clustered_covariance() -> None:
    frame = generate_market_events(SyntheticConfig(rows=3_000, seed=5))
    experiment = run_experiment(
        frame,
        scenarios=[ImpairmentScenario("baseline"), ImpairmentScenario("delay", delay_ms=5)],
        decision_stride=20,
    ).with_columns((pl.col("volatility_regime") == "volatile").cast(pl.Float64).alias("volatility"))
    result = fit_latency_regression(experiment, target="slippage_bps", cluster_size=10)
    assert result.covariance_method == "time_block_clustered"
    assert result.cluster_size == 10
    assert result.n_clusters > 1


def test_missing_exchange_timestamp_stays_missing() -> None:
    event = parse_book_ticker(
        {"u": 1, "s": "BTCUSDT", "b": "99", "B": "1", "a": "101", "A": "2"},
        wall_ts_ns=2_000_000_000,
        mono_ts_ns=1_000,
        capture_id="capture",
    )
    assert event.exchange_ts_ns is None


def test_collector_treats_timeout_as_completion_and_persists_partial_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid = json.dumps({"u": 1, "s": "BTCUSDT", "b": "99", "B": "1", "a": "101", "A": "2"})

    class FakeSocket:
        def __init__(self, messages: list[object]) -> None:
            self.messages = iter(messages)

        async def recv(self) -> object:
            value = next(self.messages)
            if isinstance(value, BaseException):
                raise value
            return value

    class FakeConnection:
        def __init__(self, messages: list[object]) -> None:
            self.socket = FakeSocket(messages)

        async def __aenter__(self) -> FakeSocket:
            return self.socket

        async def __aexit__(self, *_: object) -> None:
            return None

    output = tmp_path / "partial.parquet"
    monkeypatch.setattr(
        "latency_lab.collectors.binance.websockets.connect",
        lambda *_args, **_kwargs: FakeConnection([valid, TimeoutError()]),
    )
    count = asyncio.run(collect_book_ticker("BTCUSDT", 1.0, output))
    assert count == 1
    assert pl.read_parquet(output).height == 1

    malformed_output = tmp_path / "malformed.parquet"
    monkeypatch.setattr(
        "latency_lab.collectors.binance.websockets.connect",
        lambda *_args, **_kwargs: FakeConnection([valid, "[]"]),
    )
    with pytest.raises(ValueError, match="JSON object"):
        asyncio.run(collect_book_ticker("BTCUSDT", 1.0, malformed_output))
    assert pl.read_parquet(malformed_output).height == 1


def test_report_escapes_text_and_embeds_plotly(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "configured_delay_ms": [0.0, 1.0],
            "realized_delay_ms": [0.0, 1.0],
            "slippage_bps": [0.0, 1.0],
            "volatility_regime": ["calm", "calm"],
            "scenario_id": ["baseline", "evil"],
        }
    )
    summary = {
        "n_rows": 2,
        "paired_effects": [
            {
                "scenario": "<img src=x onerror=alert(1)>",
                "mean_difference": 1.0,
                "ci_low": 0.5,
                "ci_high": 1.5,
                "n_pairs": 1,
                "block_length": 1,
            }
        ],
        "regression": {
            "coefficients": {"realized_delay_ms": 1.0},
            "p_values": {"realized_delay_ms": 0.1},
            "r_squared": 0.5,
            "covariance_method": "time_block_clustered",
        },
        "ml_ablation": {
            "market_only_auc": 0.5,
            "market_plus_infrastructure_auc": 0.6,
            "split": "purged_chronological_grouped",
        },
    }
    summary_path = tmp_path / "summary.json"
    output = tmp_path / "report.html"
    summary_path.write_text(json.dumps(summary))
    build_html_report(frame, summary_path, output)
    repeated_output = tmp_path / "report-repeated.html"
    build_html_report(frame, summary_path, repeated_output)
    html = output.read_text()
    assert repeated_output.read_bytes() == output.read_bytes()
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert '<script src="https://cdn.plot.ly' not in html
    assert "plotly.js" in html
