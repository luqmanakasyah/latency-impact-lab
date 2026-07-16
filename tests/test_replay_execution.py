import polars as pl
import pytest

from latency_lab.execution.aggressive import execute_aggressive
from latency_lab.replay.impairment import ImpairmentScenario, apply_impairment
from latency_lab.replay.orderbook import OrderBook
from latency_lab.replay.runner import run_experiment
from latency_lab.synthetic.generator import SyntheticConfig, generate_market_events


def test_orderbook_updates_deletes_and_rejects_crossed_state() -> None:
    book = OrderBook()
    book.apply_snapshot(bids=[(100.0, 2.0), (99.0, 3.0)], asks=[(101.0, 1.0), (102.0, 4.0)])
    assert book.top() == (100.0, 2.0, 101.0, 1.0)
    book.update("bid", 100.0, 0.0)
    assert book.top()[0] == 99.0
    with pytest.raises(ValueError, match="crossed"):
        book.update("bid", 103.0, 1.0)


def test_aggressive_buy_walks_ask_levels() -> None:
    result = execute_aggressive("buy", 3.0, bids=[(100.0, 9.0)], asks=[(101.0, 1.0), (102.0, 2.0)])
    assert result.executed_qty == 3.0
    assert result.average_fill_price == pytest.approx((101.0 + 204.0) / 3.0)
    assert result.depth_consumed == 2


def test_impairment_is_deterministic_and_preserves_source_timestamps() -> None:
    frame = pl.DataFrame(
        {"receive_mono_ts_ns": [0, 1_000_000, 2_000_000], "sequence_id": [1, 2, 3]}
    )
    scenario = ImpairmentScenario("jitter", delay_ms=2.0, jitter_ms=0.1, seed=9)
    first = apply_impairment(frame, scenario)
    second = apply_impairment(frame, scenario)
    assert first.equals(second)
    assert first["receive_mono_ts_ns"].to_list() == frame["receive_mono_ts_ns"].to_list()
    assert (first["impaired_receive_mono_ts_ns"] >= first["receive_mono_ts_ns"]).all()


def test_experiment_pairs_identical_decisions_across_scenarios() -> None:
    frame = generate_market_events(SyntheticConfig(rows=1_000, seed=11))
    scenarios = [ImpairmentScenario("baseline"), ImpairmentScenario("delay-5ms", delay_ms=5.0)]
    result = run_experiment(frame, scenarios=scenarios, decision_stride=20, order_quantity=0.5)
    counts = result.group_by("scenario_id").len().sort("scenario_id")
    assert counts["len"].n_unique() == 1
    assert set(result["scenario_id"]) == {"baseline", "delay-5ms"}
    assert {"slippage_bps", "markout_1ms_bps", "volatility_regime", "decision_id"} <= set(
        result.columns
    )


def test_synthetic_process_contains_recoverable_latency_effect() -> None:
    frame = generate_market_events(SyntheticConfig(rows=10_000, seed=23))
    result = run_experiment(
        frame,
        scenarios=[ImpairmentScenario("baseline"), ImpairmentScenario("delay-5ms", delay_ms=5.0)],
        decision_stride=10,
    )
    means = dict(result.group_by("scenario_id").agg(pl.col("slippage_bps").mean()).iter_rows())
    assert means["delay-5ms"] > means["baseline"] + 0.05
