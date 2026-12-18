import pytest
from pricing.discount import apply_discount, volume_tier


def test_plain_discount():
    assert apply_discount(200.0, 15) == 170.0


def test_discount_is_clamped_to_100_percent():
    assert apply_discount(80.0, 150) == 0.0


def test_negative_discount_does_not_raise_the_price():
    assert apply_discount(80.0, -20) == 80.0


def test_negative_price_is_rejected():
    with pytest.raises(ValueError):
        apply_discount(-1.0, 10)


def test_volume_tiers():
    assert [volume_tier(q) for q in (1, 10, 49, 50)] == [0.0, 5.0, 5.0, 10.0]
