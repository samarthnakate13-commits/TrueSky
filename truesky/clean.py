"""
Command-line entrypoint for TrueSky Phase 1 cleaning pipeline.

Usage:
    python -m truesky.clean <input_file> <output_folder>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from truesky.backend.pipeline.runner import run_cleaning_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m truesky.clean",
        description="Clean a night-sky photo and save every intermediate step.",
    )
    parser.add_argument("input_file", type=Path, help="Path to FITS, RAW, JPEG, PNG, or TIFF image")
    parser.add_argument("output_folder", type=Path, help="Folder where intermediate results will be saved")
    parser.add_argument("--ai-background", action="store_true", help="Use GraXpert AI background extraction")
    parser.add_argument("--no-graxpert", action="store_true", help="Force classic Background2D method")
    args = parser.parse_args(argv)

    use_ai = bool(args.ai_background) and not bool(args.no_graxpert)
    result = run_cleaning_pipeline(
        input_path=args.input_file,
        output_dir=args.output_folder,
        use_graxpert=use_ai,
    )

    print(f"Input: {args.input_file} ({result.loaded.width}x{result.loaded.height}, {result.loaded.file_format})")
    print(f"Method: {result.background.method_label} | Full-res checks: {result.used_full_res}")
    print("-" * 74)
    print(f"{'Metric':<34} | {'Before':<16} | {'After':<16}")
    print("-" * 74)
    print(f"{'Hot pixels found & fixed':<34} | {result.hot_pixels.count:<16} | {0:<16}")
    print(f"{'Satellite trails found & filled':<34} | {result.trails.count:<16} | {0:<16}")
    print(
        f"{'Background unevenness':<34} | {result.background.unevenness_before:<16.4f} | "
        f"{result.background.unevenness_after:<16.4f}"
    )
    print(
        f"{'Noise sigma (background)':<34} | {result.denoise.sigma_before:<16.6f} | "
        f"{result.denoise.sigma_after:<16.6f}"
    )
    print("-" * 74)
    print(
        f"Brightest sky side: {result.background.brightest_side} "
        f"(+{result.background.brightest_pct:.1f}%)"
    )
    print(f"Noise reduced: {result.denoise.noise_reduction_pct:.1f}% | Time: {result.elapsed_seconds:.2f}s")
    print(f"Outputs saved to: {args.output_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
