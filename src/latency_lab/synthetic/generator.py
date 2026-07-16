from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class SyntheticConfig:
    rows: int = 10_000
    seed: int = 42
    capture_id: str = "synthetic-v1"
    symbol: str = "BTCUSDT"
    start_price: float = 60_000.0
    interval_ns: int = 1_000_000


def generate_market_events(config: SyntheticConfig) -> pl.DataFrame:
    """Generate deterministic, ordered top-of-book events with regime changes."""
    if config.rows < 2:
        raise ValueError("rows must be at least 2")
    rng = np.random.default_rng(config.seed)
    regime = np.where((np.arange(config.rows) // max(config.rows // 4, 1)) % 2 == 0, 0, 1)
    sigma = np.where(regime == 0, 0.8, 3.2)
    innovations = rng.normal(0.0, sigma * np.sqrt(1.0 - 0.85**2))
    increments = np.empty(config.rows, dtype=float)
    increments[0] = innovations[0]
    for index in range(1, config.rows):
        increments[index] = 0.85 * increments[index - 1] + innovations[index]
    mid = config.start_price + np.cumsum(increments)
    spread = np.where(regime == 0, 1.0, 2.5) + rng.uniform(0.0, 0.5, config.rows)
    bid = mid - spread / 2.0
    ask = mid + spread / 2.0
    bid_size = rng.lognormal(0.2, 0.5, config.rows)
    ask_size = rng.lognormal(0.2, 0.5, config.rows)
    exchange_ts = 1_700_000_000_000_000_000 + np.arange(config.rows) * config.interval_ns
    arrival_proxy_ns = rng.integers(100_000, 900_000, config.rows)
    wall_ts = exchange_ts + arrival_proxy_ns
    mono_ts = np.arange(config.rows, dtype=np.int64) * config.interval_ns
    sides = np.where(np.arange(config.rows) % 2 == 0, "bid", "ask")
    price = np.where(sides == "bid", bid, ask)
    quantity = np.where(sides == "bid", bid_size, ask_size)
    return pl.DataFrame(
        {
            "venue": ["SYNTH"] * config.rows,
            "symbol": [config.symbol] * config.rows,
            "event_type": ["book"] * config.rows,
            "exchange_ts_ns": exchange_ts,
            "receive_wall_ts_ns": wall_ts,
            "receive_mono_ts_ns": mono_ts,
            "sequence_id": np.arange(1, config.rows + 1, dtype=np.int64),
            "side": sides,
            "price": price,
            "quantity": quantity,
            "bid_price_1": bid,
            "bid_size_1": bid_size,
            "ask_price_1": ask,
            "ask_size_1": ask_size,
            "capture_id": [config.capture_id] * config.rows,
            "volatility_regime": np.where(regime == 0, "calm", "volatile"),
        }
    )
