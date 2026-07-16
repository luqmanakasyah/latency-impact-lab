from pathlib import Path

import plotly.express as px
import polars as pl
import streamlit as st

st.set_page_config(page_title="Latency Impact Lab", layout="wide")
st.title("Latency Impact Lab")
st.caption("Execution-quality proxies under controlled infrastructure scenarios")

path = Path(st.sidebar.text_input("Experiment parquet", "data/experiments/results.parquet"))
if not path.exists():
    st.info("Run `make demo` first, or provide an experiment Parquet path.")
    st.stop()

frame = pl.read_parquet(path)
scenarios = st.sidebar.multiselect(
    "Scenarios",
    sorted(frame["scenario_id"].unique().to_list()),
    default=sorted(frame["scenario_id"].unique().to_list()),
)
filtered = frame.filter(pl.col("scenario_id").is_in(scenarios)).to_pandas()
left, middle, right = st.columns(3)
left.metric("Observations", f"{len(filtered):,}")
middle.metric("Decisions", f"{filtered['decision_id'].nunique():,}")
right.metric("Mean slippage", f"{filtered['slippage_bps'].mean():.3f} bps")
st.plotly_chart(
    px.box(filtered, x="scenario_id", y="slippage_bps", color="volatility_regime", points=False),
    use_container_width=True,
)
st.plotly_chart(
    px.scatter(
        filtered,
        x="realized_delay_ms",
        y="slippage_bps",
        color="volatility_regime",
        opacity=0.25,
        trendline="lowess",
    ),
    use_container_width=True,
)
st.warning("Simulated execution proxies only; no live fills or profitability claim.")
