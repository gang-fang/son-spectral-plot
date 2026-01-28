from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import process_batch


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="son-spectral",
        description="Parameter-free Spectral Signal-over-Noise (SoN) clustering (scaffold).",
    )
    p.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input file path or directory containing TSV files (tab-separated: id, x, y).",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Output directory to write per-file signal IDs and summary.tsv.",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="Number of parallel jobs (default: CPU count).",
    )
    p.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="Limit number of files (directory mode).",
    )
    p.add_argument(
        "--pattern",
        default="*",
        help="File glob pattern in directory mode (default: *).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    input_path = Path(args.input)
    if input_path.is_file():
        file_list = [input_path]
    elif input_path.is_dir():
        file_list = sorted([f for f in input_path.glob(args.pattern) if f.is_file()])
    else:
        print(f"ERROR: {args.input} not found", file=sys.stderr)
        return 1

    if not file_list:
        print(f"ERROR: No files found matching pattern '{args.pattern}'", file=sys.stderr)
        return 1

    if args.limit is not None:
        file_list = file_list[: args.limit]

    results = process_batch(file_list, output_dir=args.output, n_workers=args.jobs)

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.tsv"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("file\tn_total\tn_signal\tn_noise\ttime_sec\tsuccess\n")
            for r in results:
                f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.4f}\t{r[5]}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
