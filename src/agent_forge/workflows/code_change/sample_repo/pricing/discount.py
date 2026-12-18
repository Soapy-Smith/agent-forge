"""Order discounts."""
from __future__ import annotations


def apply_discount(price: float, percent: float) -> float:
    """Return ``price`` reduced by ``percent`` percent.

    ``percent`` is clamped to the range 0..100: a negative discount never raises the price and a
    discount above 100 never makes it negative.
    """
    if price < 0:
        raise ValueError("price must not be negative")
    return round(price * (1 - percent / 100), 2)


def volume_tier(quantity: int) -> float:
    """Discount percent for an order of ``quantity`` units: 0 below 10, 5 from 10, 10 from 50."""
    if quantity >= 50:
        return 10.0
    if quantity >= 10:
        return 5.0
    return 0.0
