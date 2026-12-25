"""Run the frozen three-method NDVI comparison on all 14 June 2026 RAWs."""
from __future__ import annotations

import argparse
from pathlib import Path

from mira220 import DEFAULT_OPENRGBIR_REPO, MIRA_RAW_SIZE
from .historical_ndvi_run import ARCHIVE, CCM_REPO, ROOT, run


DATES = ("20260604", "20260605", "20260606")


def june_captures(archive):
    captures = []
    for date, n in zip(DATES, (4, 4, 6)):
        stamp = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        paths = sorted(p for p in (archive / date).rglob("*.raw")
                       if p.stat().st_size == MIRA_RAW_SIZE and stamp in p.name)
        if len(paths) != n:
            raise RuntimeError(f"Expected {n} June RAWs for {stamp}, found {len(paths)}")
        captures.extend((p.stem[p.stem.index(stamp):], p) for p in paths)
    return captures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--isp-repo", type=Path, default=DEFAULT_OPENRGBIR_REPO)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--ccm-repo", type=Path, default=CCM_REPO)
    p.add_argument("--physics-report", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/physics_v3/physics_report.json")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/june_ndvi_v1")
    args = p.parse_args()
    run(args.isp_repo, args.archive, args.ccm_repo, args.physics_report, args.out,
        captures=june_captures(args.archive), dataset_prefix="june",
        dataset_title="June 4–6, 2026 captures")


if __name__ == "__main__":
    main()
