import json
from pathlib import Path

import duckdb
import polars as pl

from latency_lab.benchmarks import run_benchmark
from latency_lab.collectors.telemetry import sample_host_telemetry
from latency_lab.execution.passive_proxy import passive_fill_proxy


def test_passive_proxy_is_explicitly_bounded_and_latency_sensitive() -> None:
    fast = passive_fill_proxy(
        queue_ahead=2.0, traded_at_price=3.0, cancelled_ahead=0.0, latency_ms=0.0
    )
    slow = passive_fill_proxy(
        queue_ahead=2.0, traded_at_price=3.0, cancelled_ahead=0.0, latency_ms=5.0
    )
    assert 0 <= slow <= fast <= 1


def test_host_telemetry_has_monotonic_timestamp_and_nonnegative_metrics() -> None:
    snapshot = sample_host_telemetry(capture_id="test")
    assert snapshot["mono_ts_ns"] > 0
    assert snapshot["cpu_percent"] >= 0
    assert snapshot["memory_percent"] >= 0


def test_duckdb_sql_summary_queries_parquet(tmp_path: Path) -> None:
    parquet = tmp_path / "results.parquet"
    pl.DataFrame(
        {
            "scenario_id": ["a", "a", "b"],
            "slippage_bps": [1.0, 2.0, 4.0],
            "realized_delay_ms": [0.0, 0.0, 1.0],
        }
    ).write_parquet(parquet)
    sql = Path("sql/session_summary.sql").read_text().replace("{{RESULTS_PATH}}", str(parquet))
    rows = duckdb.sql(sql).fetchall()
    assert len(rows) == 2


def test_checked_in_claims_match_machine_readable_artifacts() -> None:
    summary = json.loads(Path("reports/summary.json").read_text())
    udp = json.loads(Path("benchmarks/udp_results.json").read_text())
    readme = Path("README.md").read_text()
    report = Path("reports/research_report.md").read_text()

    assert f"{summary['n_rows']:,}" in readme
    assert f"{summary['n_decisions']:,}" in report
    for effect in summary["paired_effects"]:
        if effect["scenario"] in {"delay-5ms", "delay-10ms"}:
            value = effect["mean_difference"]
            assert f"+{value:.3f} bps" in readme
            assert f"{value:.4f}" in report
    coefficient = summary["regression"]["coefficients"]["realized_delay_ms"]
    assert f"{coefficient:.4f}" in report
    assert f"{summary['ml_ablation']['market_only_auc']:.3f}" in report
    assert f"{summary['ml_ablation']['market_plus_infrastructure_auc']:.3f}" in report
    assert f"{udp['p50_send_to_receive_ns'] / 1_000:.2f} μs" in readme
    assert f"{udp['p99_send_to_receive_ns'] / 1_000:.2f} μs" in readme


def test_scale_benchmark_reports_actual_rows_and_positive_throughput() -> None:
    metrics = run_benchmark(rows=10_000, seed=1)
    assert metrics["rows"] == 10_000
    assert metrics["scan_rows_per_second"] > 0
    assert metrics["group_rows_per_second"] > 0
    assert metrics["parquet_write_rows_per_second"] > 0
    assert metrics["parquet_scan_rows_per_second"] > 0
    assert metrics["join_rows_per_second"] > 0
