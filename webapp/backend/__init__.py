"""Judge Playground backend. Puts the repository root on sys.path so `run_all_datasets` and the
`judges` package import the same way they do for the batch runner."""

import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
