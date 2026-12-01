"""Download and prepare ARC-Challenge."""

import argparse

from neuromas.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/arc")
    parser.add_argument(
        "--source-dir", help="Directory containing the pinned source parquet files"
    )
    args = parser.parse_args()
    fingerprint = prepare(args.output, args.source_dir)
    print(f"Prepared data in {args.output}; fingerprint {fingerprint}")


if __name__ == "__main__":
    main()
