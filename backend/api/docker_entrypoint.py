"""Container entrypoint for Render / Railway / Fly.io / Docker Compose.

On a fresh persistent disk where data/generated/promo_planner.db does not yet
exist, runs the deterministic synthetic data generator before starting uvicorn.
Honors the PORT env var (default 8000).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    db_path = Path("data/generated/promo_planner.db")
    if not db_path.exists():
        print("[entrypoint] data/generated/promo_planner.db missing — generating synthetic data...", flush=True)
        subprocess.check_call([sys.executable, "-m", "backend.data.generator"])
        print("[entrypoint] Synthetic data generated.", flush=True)

    port = os.environ.get("PORT", "8000")
    os.execvp(
        sys.executable,
        [sys.executable, "-m", "uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", str(port)],
    )


if __name__ == "__main__":
    main()
