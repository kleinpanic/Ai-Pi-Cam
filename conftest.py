import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "perf: timing/performance tests excluded from host verification gate (use -m 'not perf' to skip)",
    )
