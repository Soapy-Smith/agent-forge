"""Entry point: `python tests/regression_suite.py` runs the offline regression suite."""
import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).parent / "regression"), "-q", *sys.argv[1:]]))
