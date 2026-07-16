from collections.abc import Sequence

import numpy as np
import polars as pl

from latency_lab.replay.impairment import ImpairmentScenario

_REQUIRED_COLUMNS = {
    "receive_mono_ts_ns",
    "bid_price_1",
    "ask_price_1",
    "bid_size_1",
    "ask_size_1",
}
_MARKOUT_HORIZON_NS = 1_000_000


def _validate_input(frame: pl.DataFrame, scenarios: Sequence[ImpairmentScenario]) -> None:
    missing = sorted(_REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame.is_empty():
        raise ValueError("market-event frame must not be empty")
    timestamps = frame["receive_mono_ts_ns"].to_numpy()
    if len(timestamps) < 3 or not np.all(np.diff(timestamps) > 0):
        raise ValueError("receive_mono_ts_ns must be strictly increasing")
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("scenario IDs must be non-empty and unique")
    for column in ("bid_price_1", "ask_price_1", "bid_size_1", "ask_size_1"):
        values = frame[column].to_numpy()
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{column} must contain finite values")


def _feed_indices(size: int, scenario: ImpairmentScenario, rng: np.random.Generator) -> np.ndarray:
    if scenario.drop_probability == 0:
        return np.arange(size)
    return np.flatnonzero(rng.random(size) >= scenario.drop_probability)


def _lookup_available(
    timestamps: np.ndarray, available_indices: np.ndarray, target: int
) -> int | None:
    if available_indices.size == 0:
        return None
    available_ts = timestamps[available_indices]
    position = int(np.searchsorted(available_ts, target, side="left"))
    if position >= available_indices.size:
        return None
    return int(available_indices[position])


def run_experiment(
    frame: pl.DataFrame,
    *,
    scenarios: Sequence[ImpairmentScenario],
    decision_stride: int = 20,
    order_quantity: float = 0.5,
) -> pl.DataFrame:
    if decision_stride < 1 or order_quantity <= 0:
        raise ValueError("decision_stride and order_quantity must be positive")
    _validate_input(frame, scenarios)

    ts = frame["receive_mono_ts_ns"].to_numpy()
    bid = frame["bid_price_1"].to_numpy()
    ask = frame["ask_price_1"].to_numpy()
    bid_size = frame["bid_size_1"].to_numpy()
    ask_size = frame["ask_size_1"].to_numpy()
    regimes = (
        frame["volatility_regime"].to_list()
        if "volatility_regime" in frame.columns
        else ["unknown"] * frame.height
    )
    mid = (bid + ask) / 2.0
    decision_indices = list(range(decision_stride, frame.height - 1, decision_stride))
    scenario_rows: dict[str, dict[int, dict[str, object]]] = {}

    for scenario in scenarios:
        rng = np.random.default_rng(scenario.seed)
        available_indices = _feed_indices(frame.height, scenario, rng)
        dropped_count = frame.height - int(available_indices.size)
        candidates: dict[int, dict[str, object]] = {}
        for decision_id, idx in enumerate(decision_indices):
            sampled_jitter_ms = abs(float(rng.normal(0.0, scenario.jitter_ms)))
            requested_delay_ms = scenario.delay_ms + sampled_jitter_ms
            target_arrival = int(ts[idx]) + int(round(requested_delay_ms * 1_000_000))
            arrival_idx = _lookup_available(ts, available_indices, target_arrival)
            if arrival_idx is None:
                continue
            target_markout = int(ts[arrival_idx]) + _MARKOUT_HORIZON_NS
            future_idx = _lookup_available(ts, available_indices, target_markout)
            if future_idx is None:
                continue

            direction = 1.0 if mid[idx] >= mid[idx - 1] else -1.0
            side = "buy" if direction > 0 else "sell"
            fill_price = float(ask[arrival_idx] if side == "buy" else bid[arrival_idx])
            available = float(ask_size[arrival_idx] if side == "buy" else bid_size[arrival_idx])
            executed = min(order_quantity, available)
            slippage = direction * (fill_price - mid[idx]) / mid[idx] * 10_000.0
            markout = direction * (mid[future_idx] - fill_price) / mid[idx] * 10_000.0
            realized_delay_ms = (int(ts[arrival_idx]) - int(ts[idx])) / 1_000_000.0
            candidates[decision_id] = {
                "scenario_id": scenario.scenario_id,
                "decision_id": decision_id,
                "decision_ts_ns": int(ts[idx]),
                "arrival_ts_ns": int(ts[arrival_idx]),
                "markout_ts_ns": int(ts[future_idx]),
                "configured_delay_ms": float(scenario.delay_ms),
                "sampled_jitter_ms": sampled_jitter_ms,
                "requested_delay_ms": requested_delay_ms,
                "realized_delay_ms": realized_delay_ms,
                "added_delay_ms": realized_delay_ms,
                "drop_probability": float(scenario.drop_probability),
                "dropped_event_count": dropped_count,
                "side": side,
                "requested_qty": order_quantity,
                "executed_qty": executed,
                "decision_mid": float(mid[idx]),
                "arrival_mid": float(mid[arrival_idx]),
                "average_fill_price": fill_price,
                "spread_bps": float((ask[idx] - bid[idx]) / mid[idx] * 10_000.0),
                "slippage_bps": float(slippage),
                "markout_1ms_bps": float(markout),
                "book_depth": float(bid_size[idx] + ask_size[idx]),
                "volatility_regime": regimes[idx],
            }
        scenario_rows[scenario.scenario_id] = candidates

    common_ids = set.intersection(*(set(rows) for rows in scenario_rows.values()))
    if not common_ids:
        raise ValueError("no decisions have complete arrival and markout horizons across scenarios")
    output_rows = [
        scenario_rows[scenario.scenario_id][decision_id]
        for scenario in scenarios
        for decision_id in sorted(common_ids)
    ]
    return pl.DataFrame(output_rows)
