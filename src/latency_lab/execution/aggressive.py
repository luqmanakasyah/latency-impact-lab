from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionFill:
    requested_qty: float
    executed_qty: float
    average_fill_price: float
    depth_consumed: int


def execute_aggressive(
    side: str,
    quantity: float,
    *,
    bids: Sequence[tuple[float, float]],
    asks: Sequence[tuple[float, float]],
) -> ExecutionFill:
    if side not in {"buy", "sell"} or quantity <= 0:
        raise ValueError("side must be buy/sell and quantity must be positive")
    levels = sorted(asks) if side == "buy" else sorted(bids, reverse=True)
    remaining = quantity
    notional = 0.0
    executed = 0.0
    depth = 0
    for price, available in levels:
        if available <= 0:
            continue
        fill = min(remaining, available)
        notional += fill * price
        executed += fill
        remaining -= fill
        depth += 1
        if remaining <= 1e-12:
            break
    if executed == 0:
        raise ValueError("no liquidity")
    return ExecutionFill(quantity, executed, notional / executed, depth)
