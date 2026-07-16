from collections.abc import Iterable


class OrderBook:
    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}

    def apply_snapshot(
        self, bids: Iterable[tuple[float, float]], asks: Iterable[tuple[float, float]]
    ) -> None:
        self.bids = {price: size for price, size in bids if size > 0}
        self.asks = {price: size for price, size in asks if size > 0}
        self._validate()

    def update(self, side: str, price: float, size: float) -> None:
        if price <= 0 or size < 0 or side not in {"bid", "ask"}:
            raise ValueError("invalid book update")
        levels = self.bids if side == "bid" else self.asks
        previous = levels.get(price)
        if size == 0:
            levels.pop(price, None)
        else:
            levels[price] = size
        try:
            self._validate()
        except ValueError:
            if previous is None:
                levels.pop(price, None)
            else:
                levels[price] = previous
            raise

    def top(self) -> tuple[float, float, float, float]:
        if not self.bids or not self.asks:
            raise ValueError("book is incomplete")
        bid_price = max(self.bids)
        ask_price = min(self.asks)
        return bid_price, self.bids[bid_price], ask_price, self.asks[ask_price]

    def _validate(self) -> None:
        if self.bids and self.asks and max(self.bids) >= min(self.asks):
            raise ValueError("crossed order book")
