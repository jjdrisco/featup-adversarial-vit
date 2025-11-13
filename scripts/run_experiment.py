#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from src.trainer import ExperimentRunner
from src.utils.config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run ViT adversarial robustness experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved configuration before running.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    console = Console()
    config = load_config(args.config)

    if args.print_config:
        console.print_json(json.dumps(config, indent=2))

    runner = ExperimentRunner(config)
    results = runner.run()
    console.print("[bold green]Finished.")
    console.print_json(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
