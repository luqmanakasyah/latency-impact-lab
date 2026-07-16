import json
from html import escape
from pathlib import Path

import plotly.express as px
import polars as pl


def build_html_report(frame: pl.DataFrame, summary_path: Path, output: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    delay_column = "realized_delay_ms" if "realized_delay_ms" in frame.columns else "added_delay_ms"
    pdf = frame.to_pandas()
    aggregated = (
        frame.group_by([delay_column, "volatility_regime"])
        .agg(pl.col("slippage_bps").mean())
        .sort(["volatility_regime", delay_column])
        .to_pandas()
    )
    fig_effect = px.line(
        aggregated,
        x=delay_column,
        y="slippage_bps",
        color="volatility_regime",
        markers=True,
        title="Mean execution slippage by realised delay and volatility regime",
        labels={delay_column: "Realised delay (ms)", "slippage_bps": "Slippage (bps)"},
    )
    sample_stride = max(len(pdf) // 2_000, 1)
    fig_tail = px.ecdf(
        pdf.iloc[::sample_stride],
        x="slippage_bps",
        color="scenario_id",
        title="Slippage distribution by infrastructure scenario",
        render_mode="svg",
    )
    effects = summary.get("paired_effects", [])
    effect_rows = "".join(
        f"<tr><td>{escape(str(item['scenario']))}</td>"
        f"<td>{item['mean_difference']:.4f}</td>"
        f"<td>[{item['ci_low']:.4f}, {item['ci_high']:.4f}]</td>"
        f"<td>{item['n_pairs']}</td><td>{item['block_length']}</td></tr>"
        for item in effects
    )
    regression = summary["regression"]
    ml_ablation = summary["ml_ablation"]
    regression_delay = str(regression.get("delay_feature", "realized_delay_ms"))
    model_results = (
        "<h2>Latency regression (dependence-robust)</h2>"
        f"<p>Realised-delay coefficient: <strong>"
        f"{regression['coefficients'][regression_delay]:.4f} bps/ms</strong>; "
        f"block-cluster-robust p={regression['p_values'][regression_delay]:.3g}; "
        f"R²={regression['r_squared']:.3f}. The model uses contiguous decision-time "
        "blocks to account for repeated scenarios and local serial dependence.</p>"
        "<h2>Chronological ML ablation (purged)</h2>"
        f"<p>Market-only ROC-AUC: <strong>{ml_ablation['market_only_auc']:.3f}</strong>; "
        f"market plus infrastructure ROC-AUC: <strong>"
        f"{ml_ablation['market_plus_infrastructure_auc']:.3f}</strong>. "
        "The label threshold is estimated from training baselines only, and training "
        "outcome horizons are purged before the test boundary.</p>"
    )
    effect_html = fig_effect.to_html(
        full_html=False, include_plotlyjs=True, div_id="latency-effect-chart"
    )
    tail_html = fig_tail.to_html(
        full_html=False, include_plotlyjs=False, div_id="slippage-ecdf-chart"
    )
    html = (
        "<!doctype html>\n<html><head><meta charset='utf-8'>"
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; "
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;\">"
        "<title>Latency Impact Lab</title>\n<style>"
        "body{font-family:Inter,Arial,sans-serif;max-width:1100px;"
        "margin:40px auto;color:#172033;line-height:1.55}"
        "h1,h2{color:#33206b}"
        ".hero{padding:28px;background:#f3f0ff;border-left:6px solid #5b3aa8}"
        "table{border-collapse:collapse;width:100%}"
        "th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}"
        "th:first-child,td:first-child{text-align:left}"
        "code{background:#eee;padding:2px 5px}</style>\n"
        "</head><body><div class='hero'><h1>Latency Impact Lab</h1>"
        "<p>Post-trade attribution of infrastructure conditions to "
        "execution-quality proxies.</p>"
        f"<p><strong>{int(summary['n_rows']):,}</strong> scenario-decision observations "
        "analysed. Results are simulated and are not claims of live fills or "
        "profitable alpha.</p></div>"
        "<h2>Executive results</h2><table><tr><th>Scenario</th>"
        "<th>Mean Δ slippage (bps)</th><th>95% block-bootstrap CI</th>"
        "<th>Pairs</th><th>Block length</th></tr>"
        f"{effect_rows}</table>"
        f"{model_results}"
        f"{effect_html}"
        f"{tail_html}"
        "<h2>Methodology and limitations</h2><ul>"
        "<li>Identical decisions with complete arrival and markout horizons are "
        "paired across scenarios; right-edge observations are excluded.</li>"
        "<li>Configured, requested and realised delays are stored separately; analysis "
        "uses realised event-time delay.</li>"
        "<li>Execution uses public or synthetic top-of-book data and an "
        "aggressive-order proxy; no real orders are submitted.</li>"
        "<li>Missing exchange timestamps remain null. A one-way latency estimate "
        "requires clock synchronisation.</li>"
        "<li>Moving-block bootstrap intervals preserve local serial dependence and "
        "describe repeated samples from the documented synthetic process.</li>"
        "<li>Purged chronological grouped splits prevent decision and outcome-horizon "
        "overlap between model training and test sets.</li></ul>"
        "<h2>Reproducibility</h2><p>Run <code>make demo</code> from a clean checkout "
        "to regenerate the fixture, experiment, summary and this self-contained report.</p>"
        "</body></html>"
    )
    html = "\n".join(line.rstrip() for line in html.splitlines())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(output)
