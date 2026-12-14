"""Execute from the repository root with experiment dependencies installed."""

import json
from pathlib import Path

from metaadapt import command

if __name__ == "__main__":
    Path("benchmarks/summary.json").write_text(
        json.dumps(command("benchmark"), indent=2, allow_nan=False), encoding="utf8"
    )
