#!/usr/bin/env python3
"""Unified CLI entry point for Sea Radar Reinforcement Learning Feature Selection (Radar-RL-FS).

Examples:
    python run.py --list
    python run.py --config configs/e1_binary_clean.json
    python run.py --config configs/e7_seastate_high_low.json --device auto
    python run.py --config configs/e8_mlp_classifier.json --device cuda
    python run.py --suite all --device auto
    python run.py --plot-figures
    python run.py --plot-flowcharts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
EXP_DIR = PROJECT_ROOT / "experiments"
for p in (str(SRC_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_suite import run_from_config  # noqa: E402

SUITE_ORDER = [
    "configs/e1_binary_clean.json",
    "configs/e1_binary_noise.json",
    "configs/e6_env_slices.json",
    "configs/e2_e3_sixclass.json",
    "configs/e7_seastate_high_low.json",
    "configs/e7_seastate_4level.json",
    "configs/e8_mlp_classifier.json",
    "configs/e9_common_input.json",
    "configs/e1_stability.json",
]


def list_configs() -> None:
    cfg_dir = PROJECT_ROOT / "configs"
    print("Available experiment configurations:\n")
    for cfg_path in sorted(cfg_dir.glob("*.json")):
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        rel = cfg_path.relative_to(PROJECT_ROOT).as_posix()
        print(f"  {rel:<36s} | {data.get('description', '')}")
    print("\nRun a single experiment:")
    print("  python run.py --config configs/e1_binary_clean.json")
    print("\nRun the full benchmark suite:")
    print("  python run.py --suite all --device auto")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sea Radar Reinforcement Learning Feature Selection (Radar-RL-FS)",
    )
    parser.add_argument("--list", action="store_true", help="List all available experiment configs.")
    parser.add_argument("--config", type=str, default=None, help="Path to an experiment config JSON file.")
    parser.add_argument(
        "--suite",
        type=str,
        choices=["all", "core"],
        default=None,
        help="Run a predefined suite: 'all' (E1-E9) or 'core' (E1, E6, E7).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset directory (default: data/v3_261202).")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory (default: results/runs).")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch compute device: auto | cpu | cuda.")
    parser.add_argument("--plot-figures", action="store_true", help="Generate Section 2.2.5 experimental figures.")
    parser.add_argument("--plot-flowcharts", action="store_true", help="Generate method architecture flowcharts (PNG/SVG).")
    args = parser.parse_args()

    if args.list or (not args.config and not args.suite and not args.plot_figures and not args.plot_flowcharts):
        list_configs()
        return

    data_dir = Path(args.data_dir) if args.data_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "results" / "runs")

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            cfg_path = PROJECT_ROOT / args.config
        print(f"=== Running config: {cfg_path} | device={args.device} ===", flush=True)
        run_from_config(cfg_path, out_dir=out_dir, data_dir=data_dir, device=args.device)

    if args.suite:
        targets = SUITE_ORDER if args.suite == "all" else [
            "configs/e1_binary_clean.json",
            "configs/e1_binary_noise.json",
            "configs/e6_env_slices.json",
            "configs/e7_seastate_high_low.json",
            "configs/e7_seastate_4level.json",
        ]
        for rel in targets:
            cfg_path = PROJECT_ROOT / rel
            print(f"\n=== Suite step: {rel} | device={args.device} ===", flush=True)
            run_from_config(cfg_path, out_dir=out_dir, data_dir=data_dir, device=args.device)

    if args.plot_figures:
        import plot_figures

        plot_figures.main()

    if args.plot_flowcharts:
        import plot_flowcharts

        plot_flowcharts.main()


if __name__ == "__main__":
    main()
