"""Train and evaluate NeuroMAS-3 or Single-LLM RL on ARC-Challenge."""

import argparse
import json

from neuromas.config import configuration
from neuromas.experiment import run
from neuromas.prepare import verified_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["nma3", "single"], default="nma3")
    parser.add_argument("--data", default="data/arc")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = configuration(
        args.method,
        data_dir=args.data,
        output_dir=args.output or f"runs/{args.method}",
        device=args.device,
        dtype="float32" if args.device == "cpu" else "float16",
    )
    splits, fingerprint = verified_splits(config.data_dir)
    result = run(config, splits, fingerprint)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
