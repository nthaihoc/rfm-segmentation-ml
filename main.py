"""Backward-compatible entrypoint for `python main.py` and `spark-submit main.py`."""

from __future__ import annotations

from src.pipeline.runner import main

if __name__ == "__main__":
    main()
