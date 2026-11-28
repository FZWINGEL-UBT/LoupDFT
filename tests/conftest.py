import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "qe: needs the Quantum ESPRESSO oracle (pw.x)")
    config.addinivalue_line("markers", "slow: takes more than about ten seconds")
