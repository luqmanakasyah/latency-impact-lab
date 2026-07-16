import numpy as np
import polars as pl
import pytest

from latency_lab.analysis.event_study import paired_effect
from latency_lab.analysis.ml import chronological_group_split, evaluate_feature_ablation
from latency_lab.analysis.regression import fit_latency_regression


def test_paired_effect_recovers_known_scenario_difference() -> None:
    rows = []
    for decision_id in range(100):
        rows.append({"decision_id": decision_id, "scenario_id": "baseline", "slippage_bps": 1.0})
        rows.append({"decision_id": decision_id, "scenario_id": "delay", "slippage_bps": 3.0})
    effect = paired_effect(pl.DataFrame(rows), "baseline", "delay", "slippage_bps", seed=7)
    assert effect.mean_difference == pytest.approx(2.0)
    assert effect.ci_low == pytest.approx(2.0)
    assert effect.ci_high == pytest.approx(2.0)
    assert effect.n_pairs == 100
    assert effect.block_length > 1
    assert paired_effect(pl.DataFrame(rows), "baseline", "delay", "slippage_bps", seed=7) == effect
    with pytest.raises(ValueError, match="bootstrap_samples"):
        paired_effect(
            pl.DataFrame(rows),
            "baseline",
            "delay",
            "slippage_bps",
            bootstrap_samples=0,
        )
    with pytest.raises(ValueError, match="block_length"):
        paired_effect(
            pl.DataFrame(rows),
            "baseline",
            "delay",
            "slippage_bps",
            block_length=0,
        )


def test_latency_regression_controls_for_market_features() -> None:
    rng = np.random.default_rng(3)
    delay = rng.uniform(0, 10, 500)
    spread = rng.uniform(0.5, 3.0, 500)
    volatility = rng.normal(0, 1, 500)
    y = 0.4 * delay + 1.2 * spread + 0.2 * volatility + rng.normal(0, 0.2, 500)
    frame = pl.DataFrame(
        {"slippage_bps": y, "added_delay_ms": delay, "spread_bps": spread, "volatility": volatility}
    )
    result = fit_latency_regression(frame, target="slippage_bps")
    assert result.coefficients["added_delay_ms"] == pytest.approx(0.4, abs=0.04)
    assert result.r_squared > 0.95


def test_regression_clusters_by_chronological_decision_timestamp() -> None:
    frame = pl.DataFrame(
        {
            "decision_id": [90, 10, 70, 30, 10, 90, 30, 70],
            "decision_ts_ns": [300, 0, 200, 100, 0, 300, 100, 200],
            "realized_delay_ms": [3.0, 0.0, 2.0, 1.0, 1.0, 4.0, 2.0, 3.0],
            "slippage_bps": [3.1, 0.1, 2.1, 1.1, 1.0, 4.0, 2.0, 3.0],
        }
    )
    result = fit_latency_regression(frame, target="slippage_bps", cluster_size=2)
    assert result.n_clusters == 2

    malformed = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 4)
        .then(pl.lit(999))
        .otherwise(pl.col("decision_ts_ns"))
        .alias("decision_ts_ns")
    )
    with pytest.raises(ValueError, match="exactly one decision timestamp"):
        fit_latency_regression(malformed, target="slippage_bps", cluster_size=2)


def test_chronological_split_keeps_decision_groups_together() -> None:
    frame = pl.DataFrame(
        {
            "decision_id": [i for i in range(20) for _ in range(2)],
            "decision_ts_ns": [i * 100 for i in range(20) for _ in range(2)],
            "scenario_id": ["a", "b"] * 20,
        }
    )
    train, test = chronological_group_split(frame, test_fraction=0.25)
    assert set(train["decision_id"]).isdisjoint(set(test["decision_id"]))
    assert train["decision_ts_ns"].max() < test["decision_ts_ns"].min()


def test_infrastructure_features_improve_out_of_sample_auc() -> None:
    rng = np.random.default_rng(13)
    n = 1_000
    delay = rng.uniform(0, 10, n)
    spread = rng.normal(1.0, 0.1, n)
    label = (delay + rng.normal(0, 0.8, n) > 5).astype(int)
    frame = pl.DataFrame(
        {
            "decision_id": np.arange(n),
            "decision_ts_ns": np.arange(n),
            "spread_bps": spread,
            "book_depth": rng.lognormal(0, 0.3, n),
            "added_delay_ms": delay,
            "poor_execution": label,
        }
    )
    metrics = evaluate_feature_ablation(frame, target="poor_execution")
    assert metrics["market_plus_infrastructure_auc"] > 0.9
    assert metrics["market_plus_infrastructure_auc"] > metrics["market_only_auc"] + 0.25
