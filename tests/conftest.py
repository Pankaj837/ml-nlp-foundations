"""Make the course folders importable: their names start with digits, so they cannot be packages."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("01-python-ml-basics", "02-text-vectorization", "04-gpt2-next-word"):
    sys.path.insert(0, str(ROOT / folder))
