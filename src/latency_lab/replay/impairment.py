from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class ImpairmentScenario:
    scenario_id: str
    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    drop_probability: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.delay_ms < 0 or self.jitter_ms < 0:
            raise ValueError("delay and jitter must be non-negative")
        if not 0 <= self.drop_probability < 1:
            raise ValueError("drop_probability must be in [0, 1)")


def apply_impairment(frame: pl.DataFrame, scenario: ImpairmentScenario) -> pl.DataFrame:
    rng = np.random.default_rng(scenario.seed)
    count = frame.height
    jitter = np.abs(rng.normal(0.0, scenario.jitter_ms, count))
    added_ns = np.rint((scenario.delay_ms + jitter) * 1_000_000).astype(np.int64)
    keep = rng.random(count) >= scenario.drop_probability
    return (
        frame.with_columns(
            pl.Series("added_delay_ns", added_ns),
            (pl.col("receive_mono_ts_ns") + pl.Series(added_ns)).alias(
                "impaired_receive_mono_ts_ns"
            ),
            pl.lit(scenario.scenario_id).alias("scenario_id"),
        )
        .filter(pl.Series(keep))
        .sort("impaired_receive_mono_ts_ns")
    )
