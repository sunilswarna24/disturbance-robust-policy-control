"""Download Lift PH low-dim BC-RNN zoo checkpoint (accessory; no rollout)."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "http://downloads.cs.stanford.edu/downloads/rt_benchmark/model_zoo/"
    "lift/bc_rnn/lift_ph_low_dim_epoch_1000_succ_100.pth"
)
NAME = "lift_ph_low_dim_epoch_1000_succ_100.pth"
# Published by roboscope-kit / community mirrors; verify after download if you pin SHA.
# Leave None to skip hash check on first fetch.
EXPECTED_SHA256 = None


def main() -> int:
    dest_dir = ROOT / "checkpoints"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / NAME
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"already present: {dest} ({dest.stat().st_size} bytes)")
        return 0

    print(f"fetching {URL}")
    urllib.request.urlretrieve(URL, filename=str(dest))
    size = dest.stat().st_size
    print(f"wrote {dest} ({size} bytes)")
    if size < 1_000_000:
        print("file looks too small — download may have failed", file=sys.stderr)
        return 1
    if EXPECTED_SHA256:
        h = hashlib.sha256(dest.read_bytes()).hexdigest()
        if h != EXPECTED_SHA256:
            print(f"sha256 mismatch: {h}", file=sys.stderr)
            return 1
        print("sha256 ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
