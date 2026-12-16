"""Make shared paths available when invoking an experiment directly by filename."""

import sys
from pathlib import Path

root = str(Path(__file__).resolve().parents[2])
if root not in sys.path:
    sys.path.insert(0, root)

from utils import paths as paths
