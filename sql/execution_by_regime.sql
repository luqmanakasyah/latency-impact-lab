SELECT
    scenario_id,
    volatility_regime,
    COUNT(*) AS observations,
    AVG(slippage_bps) AS mean_slippage_bps,
    AVG(markout_1ms_bps) AS mean_markout_1ms_bps
FROM read_parquet('{{RESULTS_PATH}}')
GROUP BY scenario_id, volatility_regime
ORDER BY scenario_id, volatility_regime;
