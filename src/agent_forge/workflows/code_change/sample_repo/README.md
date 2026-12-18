# pricing (demo repository)

`apply_discount` documents that the percentage is clamped to 0..100, but the code does not clamp.
Two tests fail until that is fixed. Run them with `python -m pytest -q`.
