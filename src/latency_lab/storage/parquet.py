from pathlib import Path

import polars as pl


def write_events(frame: pl.DataFrame, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    output = root / "events.parquet"
    frame.write_parquet(output, compression="zstd", statistics=True)
    return output


def read_events(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)
