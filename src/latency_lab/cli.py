import asyncio
import json
from pathlib import Path
from typing import Annotated, cast

import polars as pl
import typer

from latency_lab.analysis.event_study import paired_effect
from latency_lab.analysis.ml import evaluate_feature_ablation_split, prepare_ml_splits
from latency_lab.analysis.regression import fit_latency_regression
from latency_lab.collectors.binance import collect_book_ticker
from latency_lab.replay.impairment import ImpairmentScenario
from latency_lab.replay.runner import run_experiment
from latency_lab.reporting.report import build_html_report
from latency_lab.synthetic.generator import SyntheticConfig, generate_market_events

app = typer.Typer(help="Research infrastructure latency effects on execution quality.")


@app.command("generate-synthetic")
def generate_synthetic(
    output: Annotated[Path, typer.Option()],
    rows: Annotated[int, typer.Option()] = 10_000,
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    frame = generate_market_events(SyntheticConfig(rows=rows, seed=seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(output, compression="zstd")
    typer.echo(f"wrote {frame.height:,} events to {output}")


@app.command()
def experiment(
    input: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    delays: Annotated[str, typer.Option()] = "0,0.5,1,2,5,10",
    stride: Annotated[int, typer.Option()] = 20,
) -> None:
    frame = pl.read_parquet(input)
    values = [float(value.strip()) for value in delays.split(",")]
    scenarios = [
        ImpairmentScenario("baseline" if delay == 0 else f"delay-{delay:g}ms", delay_ms=delay)
        for delay in values
    ]
    results = run_experiment(frame, scenarios=scenarios, decision_stride=stride)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.write_parquet(output, compression="zstd")
    typer.echo(f"wrote {results.height:,} scenario decisions to {output}")


@app.command()
def analyse(
    input: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
) -> None:
    frame = pl.read_parquet(input)
    scenario_order = (
        frame.group_by("scenario_id")
        .agg(pl.col("configured_delay_ms").mean().alias("mean_delay_ms"))
        .sort(["mean_delay_ms", "scenario_id"])
    )
    scenarios = scenario_order["scenario_id"].to_list()
    baseline = "baseline"
    effects = []
    for scenario in scenarios:
        if scenario == baseline:
            continue
        effect = paired_effect(frame, baseline, scenario, "slippage_bps")
        sensitivity = {
            f"block_{block_length}": {
                "ci_low": alternative.ci_low,
                "ci_high": alternative.ci_high,
            }
            for block_length in (10, 25)
            if (
                alternative := paired_effect(
                    frame,
                    baseline,
                    scenario,
                    "slippage_bps",
                    block_length=block_length,
                )
            )
        }
        effects.append(
            {
                "scenario": scenario,
                "mean_difference": effect.mean_difference,
                "ci_low": effect.ci_low,
                "ci_high": effect.ci_high,
                "n_pairs": effect.n_pairs,
                "block_length": effect.block_length,
                "block_length_sensitivity": sensitivity,
            }
        )
    model_frame = frame.with_columns(
        (pl.col("volatility_regime") == "volatile").cast(pl.Float64).alias("volatility")
    )
    maximum_outcome_horizon_ns = cast(
        int, (model_frame["markout_ts_ns"] - model_frame["decision_ts_ns"]).max()
    )
    train_frame, test_frame, poor_execution_threshold = prepare_ml_splits(
        model_frame, embargo_ns=maximum_outcome_horizon_ns
    )
    regression = fit_latency_regression(model_frame, target="slippage_bps")
    ml_metrics = evaluate_feature_ablation_split(train_frame, test_frame, target="poor_execution")
    summary = {
        "n_rows": frame.height,
        "n_decisions": frame["decision_id"].n_unique(),
        "scenarios": scenarios,
        "slippage_bps": {
            "mean": cast(float, frame["slippage_bps"].mean()),
            "p95": cast(float, frame["slippage_bps"].quantile(0.95)),
            "p99": cast(float, frame["slippage_bps"].quantile(0.99)),
        },
        "paired_effects": effects,
        "regression": {
            "target": "slippage_bps",
            "coefficients": regression.coefficients,
            "p_values": regression.p_values,
            "r_squared": regression.r_squared,
            "n_observations": regression.n_observations,
            "covariance_method": regression.covariance_method,
            "cluster_size": regression.cluster_size,
            "n_clusters": regression.n_clusters,
            "delay_feature": regression.delay_feature,
        },
        "ml_ablation": {
            **ml_metrics,
            "target": "poor_execution",
            "threshold_bps": poor_execution_threshold,
            "threshold_source": "training_baseline_only",
            "embargo_ns": maximum_outcome_horizon_ns,
            "split": "purged_chronological_grouped",
        },
        "caveat": "Synthetic aggressive-execution proxies; not live fills or causal proof.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(output)
    typer.echo(f"wrote analysis summary to {output}")


@app.command()
def report(
    input: Annotated[Path, typer.Option(exists=True)],
    summary: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
) -> None:
    build_html_report(pl.read_parquet(input), summary, output)
    typer.echo(f"wrote research report to {output}")


@app.command()
def collect(
    output: Annotated[Path, typer.Option()],
    symbol: Annotated[str, typer.Option()] = "BTCUSDT",
    seconds: Annotated[float, typer.Option()] = 30.0,
) -> None:
    count = asyncio.run(collect_book_ticker(symbol, seconds, output))
    typer.echo(f"captured {count:,} public bookTicker events to {output}")


if __name__ == "__main__":
    app()
