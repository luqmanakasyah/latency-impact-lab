import argparse
import json
import platform
from pathlib import Path

import polars as pl

from latency_lab.benchmarks import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Measured Polars scaling benchmark")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args()
    results = run_benchmark(rows=args.rows, seed=args.seed)
    payload = {
        **results,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "polars": pl.__version__,
        "claim": "Measured on the stated host and row count; no billion-row claim is made.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
