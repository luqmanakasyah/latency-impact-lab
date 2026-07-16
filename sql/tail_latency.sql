SELECT
    scenario_id,
    QUANTILE_CONT(realized_delay_ms, 0.50) AS p50_realized_delay_ms,
    QUANTILE_CONT(realized_delay_ms, 0.95) AS p95_realized_delay_ms,
    QUANTILE_CONT(realized_delay_ms, 0.99) AS p99_realized_delay_ms
FROM read_parquet('{{RESULTS_PATH}}')
GROUP BY scenario_id;
