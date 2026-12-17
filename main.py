#!/usr/bin/env python3
"""
Download and set up the Spider dataset.

This is a thin wrapper around scripts/download_spider.py and accepts the same
arguments, for example:

    python main.py --full            # full Spider with SQLite databases
    python main.py --verify          # only check an existing download
    python main.py --explore         # show sample questions afterwards

Run it from the project root.
"""

import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    script = PROJECT_ROOT / "scripts" / "download_spider.py"
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
