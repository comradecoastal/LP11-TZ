#!/usr/bin/env python3
"""Compatibility wrapper for the canonical working-point search."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analyze_lp11_sweep import main as analyze_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-index", type=float, default=1.450)
    parser.add_argument("--core-radius-um", type=float, default=4.1)
    parser.add_argument("--profile-end-um", type=float, default=10.0)
    parser.add_argument("--width-over-core", type=float, default=0.2)
    parser.add_argument("--rip-nodes", type=int, default=4)
    parser.add_argument("--max-radius-um", type=float, default=300.0)
    parser.add_argument("--field-points", type=int, default=1000)
    parser.add_argument("--scan-points", type=int, default=240)
    parser.add_argument("--samples-per-feature", type=int, default=64)
    parser.add_argument("--min-samples", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=16384)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return analyze_main(
        [
            "--search-two-mode",
            "--output",
            str(args.output),
            "--width-over-core",
            str(args.width_over_core),
            "--core-index",
            str(args.core_index),
            "--core-radius-um",
            str(args.core_radius_um),
            "--profile-end-um",
            str(args.profile_end_um),
            "--rip-nodes",
            str(args.rip_nodes),
            "--max-radius-um",
            str(args.max_radius_um),
            "--field-points",
            str(args.field_points),
            "--scan-points",
            str(args.scan_points),
            "--samples-per-feature",
            str(args.samples_per_feature),
            "--min-samples",
            str(args.min_samples),
            "--max-samples",
            str(args.max_samples),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
