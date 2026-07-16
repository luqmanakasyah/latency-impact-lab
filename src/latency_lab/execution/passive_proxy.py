import math


def passive_fill_proxy(
    *, queue_ahead: float, traded_at_price: float, cancelled_ahead: float, latency_ms: float
) -> float:
    """Heuristic opportunity proxy, not a real queue-position or fill model."""
    if min(queue_ahead, traded_at_price, cancelled_ahead, latency_ms) < 0:
        raise ValueError("proxy inputs must be non-negative")
    effective_queue = max(queue_ahead - cancelled_ahead, 0.0)
    base = min(1.0, traded_at_price / max(effective_queue, 1e-12))
    return float(base * math.exp(-0.08 * latency_ms))
