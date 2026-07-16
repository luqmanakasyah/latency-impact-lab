# Scale benchmark

Run `make benchmark` to measure exact scan and grouped-aggregation throughput on one million generated rows. `results.json` records the row count, Python/Polars versions and host platform.

The project deliberately does not claim billion-row processing unless such a run is actually measured. Parquet partitioning, Polars lazy scans and DuckDB predicate pushdown provide the scalable architecture; the benchmark records evidence rather than extrapolation.
