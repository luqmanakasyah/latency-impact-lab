import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl


def _throughput(rows: int, start: float) -> float:
    return rows / max(time.perf_counter() - start, 1e-12)


def run_benchmark(*, rows: int, seed: int = 42) -> dict[str, float | int]:
    if rows < 1:
        raise ValueError("rows must be positive")
    rng = np.random.default_rng(seed)
    frame = pl.DataFrame(
        {
            "decision_id": np.arange(rows, dtype=np.int64),
            "scenario_id": rng.choice(["baseline", "delay-1ms", "delay-5ms"], rows),
            "slippage_bps": rng.normal(0.5, 1.0, rows),
            "added_delay_ms": rng.choice([0.0, 1.0, 5.0], rows),
        }
    )
    start = time.perf_counter()
    frame.lazy().select(pl.col("slippage_bps").mean()).collect()
    scan_rate = _throughput(rows, start)

    start = time.perf_counter()
    frame.lazy().group_by("scenario_id").agg(pl.col("slippage_bps").mean()).collect()
    group_rate = _throughput(rows, start)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "benchmark.parquet"
        start = time.perf_counter()
        frame.write_parquet(path, compression="zstd")
        parquet_write_rate = _throughput(rows, start)

        start = time.perf_counter()
        pl.scan_parquet(path).filter(pl.col("added_delay_ms") >= 0).select(
            pl.col("slippage_bps").mean()
        ).collect()
        parquet_scan_rate = _throughput(rows, start)

    dimension = pl.DataFrame(
        {"scenario_id": ["baseline", "delay-1ms", "delay-5ms"], "severity": [0, 1, 5]}
    )
    start = time.perf_counter()
    frame.lazy().join(dimension.lazy(), on="scenario_id").select(
        (pl.col("slippage_bps") * pl.col("severity")).sum()
    ).collect()
    join_rate = _throughput(rows, start)

    return {
        "rows": rows,
        "scan_rows_per_second": scan_rate,
        "group_rows_per_second": group_rate,
        "parquet_write_rows_per_second": parquet_write_rate,
        "parquet_scan_rows_per_second": parquet_scan_rate,
        "join_rows_per_second": join_rate,
    }
