from collections.abc import Sequence
from typing import cast

import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def chronological_group_split(
    frame: pl.DataFrame,
    *,
    test_fraction: float = 0.25,
    embargo_ns: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if embargo_ns < 0:
        raise ValueError("embargo_ns must be non-negative")
    aggregations = [pl.col("decision_ts_ns").min().alias("first_ts")]
    if "markout_ts_ns" in frame.columns:
        aggregations.append(pl.col("markout_ts_ns").max().alias("outcome_end_ts"))
    else:
        aggregations.append(pl.col("decision_ts_ns").max().alias("outcome_end_ts"))
    groups = frame.group_by("decision_id").agg(aggregations).sort("first_ts")
    if groups.height < 2:
        raise ValueError("at least two decision groups are required")
    cut = max(1, min(groups.height - 1, int(groups.height * (1 - test_fraction))))
    test_start = int(groups[cut, "first_ts"])
    train_groups = groups[:cut].filter(pl.col("outcome_end_ts") < test_start - embargo_ns)
    test_groups = groups[cut:]
    if train_groups.is_empty() or test_groups.is_empty():
        raise ValueError("purge and embargo left an empty train or test split")
    train_ids = train_groups["decision_id"].to_list()
    test_ids = test_groups["decision_id"].to_list()
    return (
        frame.filter(pl.col("decision_id").is_in(train_ids)),
        frame.filter(pl.col("decision_id").is_in(test_ids)),
    )


def prepare_ml_splits(
    frame: pl.DataFrame,
    *,
    test_fraction: float = 0.25,
    embargo_ns: int = 0,
    quantile: float = 0.90,
) -> tuple[pl.DataFrame, pl.DataFrame, float]:
    train, test = chronological_group_split(
        frame, test_fraction=test_fraction, embargo_ns=embargo_ns
    )
    baseline = train.filter(pl.col("scenario_id") == "baseline")["slippage_bps"]
    if baseline.is_empty():
        raise ValueError("training split requires baseline observations")
    value = baseline.quantile(quantile)
    if value is None:
        raise ValueError("unable to estimate training label threshold")
    threshold = float(value)

    def label(partition: pl.DataFrame) -> pl.DataFrame:
        return partition.with_columns(
            (pl.col("slippage_bps") >= threshold).cast(pl.Int8).alias("poor_execution")
        )

    return label(train), label(test), threshold


def _fit_scores(
    train: pl.DataFrame, test: pl.DataFrame, features: Sequence[str], target: str
) -> tuple[float, float]:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42))
    y_train = train[target].to_numpy()
    y_test = test[target].to_numpy()
    if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
        raise ValueError("both train and test targets must contain two classes")
    model.fit(train.select(features).to_numpy(), y_train)
    probabilities = model.predict_proba(test.select(features).to_numpy())[:, 1]
    return (
        float(roc_auc_score(y_test, probabilities)),
        float(average_precision_score(y_test, probabilities)),
    )


def evaluate_feature_ablation_split(
    train: pl.DataFrame, test: pl.DataFrame, *, target: str
) -> dict[str, float]:
    market = [name for name in ("spread_bps", "book_depth", "volatility") if name in train.columns]
    delay_feature = (
        "realized_delay_ms" if "realized_delay_ms" in train.columns else "added_delay_ms"
    )
    infrastructure = [
        name
        for name in (
            delay_feature,
            "sampled_jitter_ms",
            "drop_probability",
            "event_loop_lag_ms",
            "websocket_rtt_ms",
        )
        if name in train.columns
    ]
    if not market or not infrastructure:
        raise ValueError("market and infrastructure features are required")
    market_auc, market_pr_auc = _fit_scores(train, test, market, target)
    full_auc, full_pr_auc = _fit_scores(train, test, [*market, *infrastructure], target)
    return {
        "market_only_auc": market_auc,
        "market_only_pr_auc": market_pr_auc,
        "market_plus_infrastructure_auc": full_auc,
        "market_plus_infrastructure_pr_auc": full_pr_auc,
        "train_prevalence": cast(float, train[target].mean()),
        "test_prevalence": cast(float, test[target].mean()),
    }


def evaluate_feature_ablation(frame: pl.DataFrame, *, target: str) -> dict[str, float]:
    train, test = chronological_group_split(frame)
    return evaluate_feature_ablation_split(train, test, target=target)
