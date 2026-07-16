from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class PairedEffect:
    baseline: str
    variant: str
    metric: str
    mean_difference: float
    ci_low: float
    ci_high: float
    n_pairs: int
    block_length: int


def paired_effect(
    frame: pl.DataFrame,
    baseline: str,
    variant: str,
    metric: str,
    *,
    seed: int = 42,
    bootstrap_samples: int = 2_000,
    block_length: int | None = None,
) -> PairedEffect:
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if block_length is not None and block_length < 1:
        raise ValueError("block_length must be positive")
    base = frame.filter(pl.col("scenario_id") == baseline).select(
        "decision_id", pl.col(metric).alias("baseline_value")
    )
    changed = frame.filter(pl.col("scenario_id") == variant).select(
        "decision_id", pl.col(metric).alias("variant_value")
    )
    if (
        base["decision_id"].n_unique() != base.height
        or changed["decision_id"].n_unique() != changed.height
    ):
        raise ValueError("scenario-decision keys must be unique")
    paired = base.join(changed, on="decision_id", how="inner").sort("decision_id")
    if paired.is_empty():
        raise ValueError("no paired decisions")
    differences = (paired["variant_value"] - paired["baseline_value"]).to_numpy()
    n_pairs = len(differences)
    selected_block_length = block_length or max(2, round(n_pairs ** (1 / 3)))
    selected_block_length = min(selected_block_length, n_pairs)
    if selected_block_length < 1:
        raise ValueError("block_length must be positive")

    rng = np.random.default_rng(seed)
    blocks_per_sample = int(np.ceil(n_pairs / selected_block_length))
    starts = rng.integers(0, n_pairs, size=(bootstrap_samples, blocks_per_sample))
    offsets = np.arange(selected_block_length)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_pairs
    indices = indices.reshape(bootstrap_samples, -1)[:, :n_pairs]
    means = differences[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return PairedEffect(
        baseline=baseline,
        variant=variant,
        metric=metric,
        mean_difference=float(differences.mean()),
        ci_low=float(low),
        ci_high=float(high),
        n_pairs=n_pairs,
        block_length=selected_block_length,
    )
