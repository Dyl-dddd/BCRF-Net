#!/usr/bin/env python3
"""Run controlled BCRF-Net ablations from the current model implementation.

Each variant changes exactly one of the three enabled design choices relative
 to `full`: route cooperation, lightweight decoder refinement, or efficient
CSRR branches. Runs are sequential and receive independent output folders.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

VARIANTS: dict[str, list[str]] = {
    "full": [],
    "no_route_cooperation": ["--no_route_cooperation"],
    "standard_refinement": ["--standard_refinement"],
    "dense_csrr": ["--fusion_type", "msf"],
}
DEFAULT_DATA_DIR = "/mnt/proj/BraTS2021_Training_Data/BraTS2021_Training_Data"
DEFAULT_JSON_LIST = "/mnt/proj/brats21_folds.json"
DEFAULT_OUTPUT_ROOT = "/mnt/proj/BCRF-Net/ablation_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--json-list", default=DEFAULT_JSON_LIST)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-ch", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.val_every < 1:
        parser.error("--epochs and --val-every must be positive")
    return args


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    model_script = script_dir / "PMFNet_modified.py"
    output_root = Path(args.output_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    for variant in args.variants:
        output_dir = output_root / f"{variant}_fold{args.fold}_seed{args.seed}"
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty run directory: {output_dir}. "
                "Choose a new --output-root."
            )
        command = [
            sys.executable, str(model_script),
            "--mode", "train",
            "--data_dir", args.data_dir,
            "--json_list", args.json_list,
            "--output_dir", str(output_dir),
            "--fold", str(args.fold),
            "--seed", str(args.seed),
            "--max_epochs", str(args.epochs),
            "--val_every", str(args.val_every),
            "--roi_size", "128", "128", "128",
            "--batch_size", str(args.batch_size),
            "--base_ch", str(args.base_ch),
            *VARIANTS[variant],
        ]
        print(f"\n=== {variant}: {' '.join(command)} ===", flush=True)
        subprocess.run(command, check=True, cwd=script_dir)


if __name__ == "__main__":
    main()
