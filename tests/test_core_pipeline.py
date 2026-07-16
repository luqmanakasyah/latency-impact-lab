from pathlib import Path

import polars as pl
import pytest

from latency_lab.schemas import MarketEvent
from latency_lab.storage.parquet import read_events, write_events
from latency_lab.synthetic.generator import SyntheticConfig, generate_market_events


def test_market_event_rejects_non_positive_price() -> None:
    with pytest.raises(ValueError):
        MarketEvent(
            venue="SYNTH",
            symbol="BTCUSDT",
            event_type="book",
            exchange_ts_ns=1,
            receive_wall_ts_ns=2,
            receive_mono_ts_ns=2,
            sequence_id=1,
            side="bid",
            price=0.0,
            quantity=1.0,
            bid_price_1=99.0,
            bid_size_1=1.0,
            ask_price_1=101.0,
            ask_size_1=1.0,
            capture_id="x",
        )


def test_synthetic_generation_is_deterministic_and_writes_parquet(tmp_path: Path) -> None:
    config = SyntheticConfig(rows=200, seed=7, capture_id="fixture")
    first = generate_market_events(config)
    second = generate_market_events(config)
    assert first.equals(second)
    assert first.height == 200
    assert first["sequence_id"].to_list() == list(range(1, 201))
    assert (first["ask_price_1"] > first["bid_price_1"]).all()
    output = write_events(first, tmp_path)
    restored = read_events(output)
    assert isinstance(restored, pl.DataFrame)
    assert restored.equals(first)
