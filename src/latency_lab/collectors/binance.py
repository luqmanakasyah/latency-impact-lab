import asyncio
import json
import time
from pathlib import Path

import polars as pl
import websockets

from latency_lab.schemas import MarketEvent


def _numeric(message: dict[str, object], key: str) -> float:
    value = message.get(key)
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{key} must be numeric")
    return float(value)


def _integer(message: dict[str, object], key: str) -> int:
    value = message.get(key)
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{key} must be an integer")
    converted = int(value)
    if isinstance(value, float) and value != converted:
        raise ValueError(f"{key} must be an integer")
    return converted


def parse_book_ticker(
    message: dict[str, object], *, wall_ts_ns: int, mono_ts_ns: int, capture_id: str
) -> MarketEvent:
    symbol = message.get("s")
    if not isinstance(symbol, str):
        raise ValueError("s must be a symbol string")
    exchange_value = message.get("E")
    exchange_ns = _integer(message, "E") * 1_000_000 if exchange_value is not None else None
    bid = _numeric(message, "b")
    ask = _numeric(message, "a")
    bid_size = _numeric(message, "B")
    ask_size = _numeric(message, "A")
    return MarketEvent(
        venue="BINANCE",
        symbol=symbol,
        event_type="bookTicker",
        exchange_ts_ns=exchange_ns,
        receive_wall_ts_ns=wall_ts_ns,
        receive_mono_ts_ns=mono_ts_ns,
        sequence_id=_integer(message, "u"),
        side="bid",
        price=bid,
        quantity=bid_size,
        bid_price_1=bid,
        bid_size_1=bid_size,
        ask_price_1=ask,
        ask_size_1=ask_size,
        capture_id=capture_id,
    )


def _event_frame(events: list[dict[str, object]]) -> pl.DataFrame:
    if events:
        return pl.DataFrame(events)
    return pl.DataFrame(
        schema={
            "venue": pl.String,
            "symbol": pl.String,
            "event_type": pl.String,
            "exchange_ts_ns": pl.Int64,
            "receive_wall_ts_ns": pl.Int64,
            "receive_mono_ts_ns": pl.Int64,
            "sequence_id": pl.Int64,
            "side": pl.String,
            "price": pl.Float64,
            "quantity": pl.Float64,
            "bid_price_1": pl.Float64,
            "bid_size_1": pl.Float64,
            "ask_price_1": pl.Float64,
            "ask_size_1": pl.Float64,
            "capture_id": pl.String,
        }
    )


def _persist_events(events: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    _event_frame(events).write_parquet(temporary, compression="zstd")
    temporary.replace(output)


async def collect_book_ticker(symbol: str, duration_seconds: float, output: Path) -> int:
    """Collect public top-of-book data, atomically preserving partial captures."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    stream = f"wss://stream.binance.com:9443/ws/{symbol.lower()}@bookTicker"
    capture_id = f"binance-{symbol.lower()}-{int(time.time())}"
    events: list[dict[str, object]] = []
    deadline = time.monotonic() + duration_seconds
    try:
        async with websockets.connect(stream, ping_interval=20, ping_timeout=20) as socket:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    raw = await asyncio.wait_for(socket.recv(), timeout=remaining)
                except TimeoutError:
                    break
                decoded = json.loads(raw)
                if not isinstance(decoded, dict):
                    raise ValueError("bookTicker message must be a JSON object")
                message: dict[str, object] = {str(key): value for key, value in decoded.items()}
                wall, mono = time.time_ns(), time.monotonic_ns()
                event = parse_book_ticker(
                    message, wall_ts_ns=wall, mono_ts_ns=mono, capture_id=capture_id
                )
                events.append(event.model_dump())
    finally:
        _persist_events(events, output)
    return len(events)
