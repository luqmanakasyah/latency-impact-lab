from dataclasses import dataclass

import numpy as np
import polars as pl
import statsmodels.api as sm


@dataclass(frozen=True)
class RegressionResult:
    coefficients: dict[str, float]
    p_values: dict[str, float]
    r_squared: float
    n_observations: int
    covariance_method: str
    cluster_size: int
    n_clusters: int
    delay_feature: str


def _time_block_groups(clean: pl.DataFrame, cluster_size: int) -> np.ndarray:
    if "decision_ts_ns" in clean.columns and "decision_id" in clean.columns:
        decision_times = (
            clean.group_by("decision_id")
            .agg(
                pl.col("decision_ts_ns").min().alias("first_ts"),
                pl.col("decision_ts_ns").max().alias("last_ts"),
            )
            .sort(["first_ts", "decision_id"])
        )
        if decision_times.filter(pl.col("first_ts") != pl.col("last_ts")).height:
            raise ValueError("each decision_id must map to exactly one decision timestamp")
        ranked = decision_times.with_row_index("chronological_rank").select(
            "decision_id", "chronological_rank"
        )
        rows = clean.with_row_index("row_order").join(
            ranked, on="decision_id", how="left", validate="m:1"
        )
        return (
            rows.sort("row_order")["chronological_rank"].to_numpy().astype(np.int64) // cluster_size
        )
    if "decision_ts_ns" in clean.columns:
        ranks = clean["decision_ts_ns"].rank(method="dense").to_numpy().astype(np.int64) - 1
        return ranks // cluster_size
    if "decision_id" in clean.columns:
        ordered_ids = clean["decision_id"].unique().sort()
        rank_by_id = pl.DataFrame(
            {"decision_id": ordered_ids, "chronological_rank": np.arange(len(ordered_ids))}
        )
        rows = clean.with_row_index("row_order").join(
            rank_by_id, on="decision_id", how="left", validate="m:1"
        )
        return (
            rows.sort("row_order")["chronological_rank"].to_numpy().astype(np.int64) // cluster_size
        )
    return np.arange(clean.height, dtype=np.int64) // cluster_size


def fit_latency_regression(
    frame: pl.DataFrame, *, target: str, cluster_size: int = 25
) -> RegressionResult:
    if cluster_size < 2:
        raise ValueError("cluster_size must be at least two decisions")
    delay_feature = (
        "realized_delay_ms" if "realized_delay_ms" in frame.columns else "added_delay_ms"
    )
    features = [
        name
        for name in (delay_feature, "spread_bps", "volatility", "book_depth")
        if name in frame.columns
    ]
    if delay_feature not in features or target not in frame.columns:
        raise ValueError("target and a realized delay feature are required")
    identifiers = [name for name in ("decision_id", "decision_ts_ns") if name in frame.columns]
    clean = frame.select([*identifiers, target, *features]).drop_nulls()
    x = sm.add_constant(clean.select(features).to_numpy(), has_constant="add")

    cluster_groups = _time_block_groups(clean, cluster_size)
    n_clusters = int(np.unique(cluster_groups).size)
    if n_clusters < 2:
        raise ValueError("at least two time-block clusters are required")

    model = sm.OLS(clean[target].to_numpy(), x).fit(
        cov_type="cluster", cov_kwds={"groups": cluster_groups, "use_correction": True}
    )
    names = ["const", *features]
    return RegressionResult(
        coefficients={name: float(value) for name, value in zip(names, model.params, strict=True)},
        p_values={name: float(value) for name, value in zip(names, model.pvalues, strict=True)},
        r_squared=float(model.rsquared),
        n_observations=clean.height,
        covariance_method="time_block_clustered",
        cluster_size=cluster_size,
        n_clusters=n_clusters,
        delay_feature=delay_feature,
    )
