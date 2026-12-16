"""Put the repository root on sys.path so `tests/` can import `qtiming`
without the package being installed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
