SELECT
    scenario_id,
    COUNT(*) AS observations,
    AVG(slippage_bps) AS mean_slippage_bps,
    QUANTILE_CONT(slippage_bps, 0.95) AS p95_slippage_bps,
    AVG(realized_delay_ms) AS mean_realized_delay_ms
FROM read_parquet('{{RESULTS_PATH}}')
GROUP BY scenario_id
ORDER BY mean_realized_delay_ms;
