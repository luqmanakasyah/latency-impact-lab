# Latency Impact Lab

**Post-trade attribution of infrastructure conditions to execution-quality proxies**

Latency Impact Lab is a reproducible quantitative research system that asks:

> How do controlled changes in latency, jitter and feed integrity affect slippage and short-horizon markout across market regimes?

It pairs identical decisions across infrastructure scenarios, processes events through Parquet/Polars/DuckDB, estimates uncertainty with paired moving-block bootstraps, and provides purged chronological ML utilities with training-only label construction. It never places orders.

## Headline result from the deterministic 50,000-event fixture

After excluding right-edge observations without complete horizons, the analysis pairs **4,998 decisions** across six scenarios (**29,988 scenario-decision rows**).

| Configured delay | Mean change in slippage | 95% paired moving-block-bootstrap CI |
|---:|---:|---:|
| 0.5 ms* | +0.223 bps | [0.206, 0.241] |
| 2 ms | +0.407 bps | [0.375, 0.440] |
| 5 ms | +0.824 bps | [0.757, 0.891] |
| 10 ms | +1.191 bps | [1.085, 1.305] |

\*The fixture has a 1 ms event grid, so configured 0.5 ms and 1 ms both realise 1 ms and map to the same next-event state. Configured, requested and realised delay are stored separately; regression uses realised delay.

These are **synthetic aggressive-execution proxies**, not live fills, causal proof or a claim of profitable alpha. The generator intentionally includes short-horizon persistence so a known latency effect can be recovered and tested.

## What this demonstrates

- Python quantitative research and test-driven engineering
- high-frequency event schemas and nanosecond timestamp semantics
- deterministic order-book replay and infrastructure impairment experiments
- paired statistical attribution and moving-block-bootstrap uncertainty
- purged chronological grouped train/test splitting, training-only labels and ML feature ablation
- Polars, Parquet, DuckDB SQL and measured scale benchmarks
- public websocket parsing with no credentials or order endpoints
- optional C++20/UDP localhost latency benchmark

## Architecture

```mermaid
flowchart LR
  A[Synthetic fixture or public bookTicker] --> B[Validated event schema]
  B --> C[Zstd Parquet]
  C --> D[Deterministic replay]
  D --> E[Delay / jitter / feed impairment]
  E --> F[Execution-quality proxies]
  F --> G[Paired moving-block bootstrap / block-clustered regression]
  F --> H[Purged chronological ML ablation]
  G --> I[HTML research report]
  H --> I
  C --> J[DuckDB SQL]
  K[C++ UDP benchmark] --> I
```

## Sixty-second reviewer path

```bash
python3 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements.lock
.venv/bin/pip install -e . --no-deps
make demo
```

Open the self-contained `reports/research_report.html`; it makes no external network requests.

## Core commands

```bash
# Deterministic fixture
latency-lab generate-synthetic --rows 50000 --seed 42 --output data/sample/events.parquet

# Paired infrastructure scenarios
latency-lab experiment --input data/sample/events.parquet \
  --output data/experiments/results.parquet --delays 0,0.5,1,2,5,10 --stride 10

# Statistical summary and report
latency-lab analyse --input data/experiments/results.parquet --output reports/summary.json
latency-lab report --input data/experiments/results.parquet \
  --summary reports/summary.json --output reports/research_report.html

# Optional public data capture: no credentials, no order submission
latency-lab collect --symbol BTCUSDT --seconds 30 --output data/raw/btcusdt.parquet
```

## Timestamp discipline

Both wall-clock and monotonic local timestamps are captured. Missing exchange timestamps remain null rather than being fabricated. `local_receive_time - exchange_time` may be used only as an **arrival-delay proxy** when an exchange timestamp exists, because unsynchronised clocks prevent true one-way latency measurement. Controlled replay comparisons use local monotonic time and store configured, requested and realised delay separately.

## Statistical design

- identical decisions are paired across baseline and impaired scenarios;
- right-edge decisions without complete arrival and markout horizons are excluded;
- configured, requested and realised delay are stored separately, with regression using realised delay;
- moving-block-bootstrap confidence intervals on paired differences preserve local serial dependence, with block-length sensitivity in `summary.json`;
- time-block-clustered regression accounts for repeated scenarios and local serial dependence;
- purged chronological grouped splits prevent decision and outcome-horizon overlap;
- the poor-execution threshold is estimated from training-period baselines only;
- market-only versus market-plus-infrastructure feature ablation;
- explicit distinction between association, planted synthetic recovery and causal evidence.

## SQL example

```bash
duckdb -c "$(sed "s|{{RESULTS_PATH}}|data/experiments/results.parquet|" sql/session_summary.sql)"
```

## C++/UDP extension

```bash
make cpp-benchmark
./build/udp_replay 100000
```

The benchmark sends binary timestamped packets over localhost UDP and reports complete receipt, sequence gaps, and p50/p99 **send-to-receive latency**. This includes sender syscall, kernel loopback delivery, scheduling and receiver handling; it is not isolated parser latency or a substitute for production multicast-feed testing.

## Measured performance snapshot

On the current Linux host, the checked-in one-million-row benchmark measured:

| Operation | Throughput |
|---|---:|
| Zstd Parquet write | 20.3 million rows/s |
| Filtered Parquet scan | 82.8 million rows/s |
| Polars join and aggregation | 40.7 million rows/s |

The checked-in paced C++20 localhost UDP run sent and received 100,000/100,000 packets with no sequence gaps; p50 send-to-receive latency was **25.19 μs** and p99 **50.52 μs** at a requested 1 μs send interval. These are host- and scheduler-specific measured results, not general performance guarantees. Machine-readable evidence is in `benchmarks/results.json` and `benchmarks/udp_results.json`.

## Quality gates

```bash
make test
make lint
make typecheck
make benchmark
```

## Limitations

1. Public crypto top-of-book data is an accessible proxy, not a proprietary exchange feed.
2. Simulated aggressive executions ignore queue position; passive results are labelled heuristic proxies.
3. Synthetic persistence is planted and documented to test effect recovery.
4. Results do not establish a profitable strategy or causal live-market edge.
5. Billion-row capability is not claimed unless actually measured; benchmark output reports exact rows and host details.

## Ethics and data

The collector uses public market-data endpoints only. It contains no trading or order-submission code, no credentials, and no mechanism for manipulating markets. Review exchange terms and local requirements before collecting data.

## Licence

MIT. See [LICENSE](LICENSE).
