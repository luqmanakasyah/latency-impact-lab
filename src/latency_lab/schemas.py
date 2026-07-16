from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MarketEvent(BaseModel):
    """Normalised market event. Exchange-to-local time is only a delay proxy."""

    model_config = ConfigDict(frozen=True)

    venue: str
    symbol: str
    event_type: str
    exchange_ts_ns: int | None = Field(default=None, ge=0)
    receive_wall_ts_ns: int = Field(ge=0)
    receive_mono_ts_ns: int = Field(ge=0)
    sequence_id: int = Field(ge=0)
    side: Literal["bid", "ask", "trade"]
    price: float = Field(gt=0)
    quantity: float = Field(ge=0)
    bid_price_1: float = Field(gt=0)
    bid_size_1: float = Field(ge=0)
    ask_price_1: float = Field(gt=0)
    ask_size_1: float = Field(ge=0)
    capture_id: str

    @model_validator(mode="after")
    def validate_book(self) -> "MarketEvent":
        if self.bid_price_1 >= self.ask_price_1:
            raise ValueError("best bid must be below best ask")
        return self
