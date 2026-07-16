# Research Report: Infrastructure Latency and Execution Quality

## Executive summary

This controlled synthetic experiment pairs **4,998 identical decisions** across six infrastructure scenarios, producing **29,988 scenario-decision observations** after excluding right-edge decisions without complete arrival and 1 ms markout horizons.

1. Added latency increased the aggressive-execution slippage proxy monotonically: **+0.824 bps at configured 5 ms** and **+1.191 bps at configured 10 ms**.
2. Paired moving-block-bootstrap intervals excluded zero for every non-baseline event-grid scenario. Block-length sensitivity at 10, 17 and 25 decisions is recorded in `summary.json`.
3. A time-block-clustered regression estimated an average **+0.1159 bps per millisecond of realised event-time delay** over the configured grid.
4. On a purged chronological holdout, adding infrastructure features increased ROC-AUC from **0.569 to 0.658**, but PR-AUC changed from **0.740 to 0.735** amid material prevalence shift. The mixed result is disclosed rather than characterised as a general predictive edge.

These findings validate recovery of a documented, planted short-horizon persistence effect. They are not live-fill evidence, causal proof in a real venue or a profitability claim.

## Research question and estimand

How do controlled message-arrival impairments change execution-quality proxies, conditional on the documented synthetic market process?

The paired estimand is the mean within-decision change in slippage between baseline and each impairment scenario. Moving-block intervals describe variability under repeated dependent blocks from this synthetic process; they do not provide coverage for an unspecified live-market population.

## Experimental design

- Generate 50,000 deterministic top-of-book events with calm and volatile regimes.
- Plant AR(1) short-horizon return persistence with coefficient 0.85 and regime-dependent innovation scale.
- Use a momentum decision rule based only on current and prior mid-price information.
- Pair decisions across configured 0, 0.5, 1, 2, 5 and 10 ms delay scenarios.
- Store configured, sampled-jitter, requested and realised event-time delay separately.
- Exclude decisions without complete arrival and markout horizons across all scenarios.
- Simulate execution at the arrival top of book; no orders are placed.
- Compute signed slippage relative to decision mid and signed 1 ms markout.
- Estimate paired moving-block-bootstrap intervals with 2,000 resamples and block-length sensitivity.
- Fit an OLS dose-response with contiguous decision-time-block-clustered covariance.
- Estimate the poor-execution threshold from training-period baselines only.
- Purge training outcomes and apply an embargo equal to the maximum execution-plus-markout horizon before the chronological test period.

## Paired effects

| Configured scenario | Mean Δ slippage (bps) | 95% moving-block CI, block 17 | Pairs |
|---|---:|---:|---:|
| 0.5 ms | 0.2227 | [0.2061, 0.2405] | 4,998 |
| 1 ms | 0.2227 | [0.2061, 0.2405] | 4,998 |
| 2 ms | 0.4066 | [0.3752, 0.4398] | 4,998 |
| 5 ms | 0.8239 | [0.7566, 0.8914] | 4,998 |
| 10 ms | 1.1906 | [1.0854, 1.3049] | 4,998 |

The fixture uses a 1 ms event grid, so configured 0.5 ms and 1 ms map to the same next event and both realise 1 ms. Regression uses `realized_delay_ms`, not the configured scenario label.

## Dependence-robust regression

Target: slippage in basis points; 29,988 observations. Standard errors are clustered over **200 contiguous blocks of 25 decision IDs**, accounting jointly for repeated scenarios per decision and local serial dependence.

| Variable | Coefficient | Block-cluster-robust p-value |
|---|---:|---:|
| Realised delay (ms) | 0.1159 | 6.84e-73 |
| Spread (bps) | -0.3033 | 0.521 |
| Volatile regime | 0.7682 | 7.31e-11 |
| Book depth | -0.0041 | 0.726 |

$R^2 = 0.147$. The realised-delay coefficient is an average linear dose-response over this discrete synthetic grid, not a universal live-market slope. Scenario indicators or splines are appropriate extensions.

## Purged machine-learning ablation

The baseline 90th-percentile label threshold, **0.2315 bps**, is estimated from training-period baseline observations only. All scenarios for one decision remain in one partition. Training outcomes are purged and an 11 ms embargo precedes the test boundary.

| Feature set | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|
| Market features only | 0.569 | 0.740 |
| Market + infrastructure features | 0.658 | 0.735 |

Training prevalence was 0.511 and test prevalence 0.673, indicating temporal distribution shift. Infrastructure features improved ranking by ROC-AUC but not precision-recall performance; this is evidence for further investigation, not a deployable-model claim.

## Metric definitions

For direction $d \in \{-1,+1\}$:

$$\text{slippage}_{bps}=d\frac{P_{fill,arrival}-M_{decision}}{M_{decision}}10^4$$

$$\text{markout}_{bps}=d\frac{M_{arrival+1ms}-P_{fill,arrival}}{M_{decision}}10^4$$

The current experiment executes up to available top-of-book quantity at one price level. It records requested and executed quantity but does not walk deeper levels or model queue position. Passive fill output is explicitly heuristic.

## Measured scalability

One-million-row benchmark on Linux, Python 3.11.15 and Polars 1.42.1:

| Operation | Throughput |
|---|---:|
| Zstd Parquet write | 20.3 million rows/s |
| Filtered Parquet scan | 82.8 million rows/s |
| Join and aggregation | 40.7 million rows/s |

The checked-in paced C++20 localhost UDP run sent and received 100,000 packets with no sequence gaps. p50 **send-to-receive latency** was 25.19 μs and p99 50.52 μs at a requested 1 μs send interval. The timer includes sender syscall, kernel loopback delivery, scheduling and receiver handling; it is not isolated parser latency. Results are host- and scheduler-specific.

## Limitations

- Synthetic persistence is planted and documented.
- Top-of-book execution is simpler than venue routing, queueing and depth consumption.
- Public crypto data is not equivalent to a proprietary HFT feed.
- Missing exchange timestamps remain null; one-way latency requires clock synchronisation.
- Block length, clustering and embargo choices are modelling decisions with sensitivity implications.
- One chronological ML holdout is not equivalent to repeated walk-forward validation.
- No billion-row, live alpha or causal live-market claim is made.

## Next experiments

1. Repeat evaluation across walk-forward folds with confidence intervals and calibration.
2. Model nonlinear delay response with scenario indicators or splines and decision fixed effects.
3. Exercise jitter and feed-drop scenarios through the integrated impairment path.
4. Replace the top-of-book proxy with validated L2 depth and queue models.
5. Benchmark C++ parsing separately from network send-to-receive latency under CPU affinity.

For interactive charts, open the self-contained [`research_report.html`](research_report.html). Machine-readable results and block-length sensitivity are in [`summary.json`](summary.json).
