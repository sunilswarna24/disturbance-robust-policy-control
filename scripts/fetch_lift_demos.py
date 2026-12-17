"""Download Lift PH low-dim demos (accessory; no policy / bridge)."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Modern robomimic-hosted low_dim (~18 MB). Falls back to v141 name if needed.
URLS = [
    "http://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/low_dim.hdf5",
    "http://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/low_dim_v141.hdf5",
]
NAME = "lift_ph_low_dim.hdf5"


def main() -> int:
    dest_dir = ROOT / "data" / "lift_ph"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / NAME
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"already present: {dest} ({dest.stat().st_size} bytes)")
        return 0

    last_err: Exception | None = None
    for url in URLS:
        try:
            print(f"fetching {url}")
            urllib.request.urlretrieve(url, filename=str(dest))
            size = dest.stat().st_size
            print(f"wrote {dest} ({size} bytes)")
            if size < 1_000_000:
                raise RuntimeError("file too small")
            return 0
        except Exception as e:  # noqa: BLE001 — try next mirror
            last_err = e
            print(f"failed: {e}", file=sys.stderr)
            if dest.exists():
                dest.unlink()

    print(f"all mirrors failed: {last_err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
