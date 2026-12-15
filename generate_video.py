#!/usr/bin/env python3
"""Prepare and run an LTX-2.3 distilled video generation job."""

import argparse
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, help="optional conditioning image")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gemma", type=Path, help="local Gemma model directory")
    parser.add_argument("--output", type=Path, default=Path("output.mp4"))
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="print the command without loading models")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt cannot be empty")
    if min(args.width, args.height) < 64 or args.width % 64 or args.height % 64:
        parser.error("width and height must be positive multiples of 64")
    if args.frames < 9 or (args.frames - 1) % 8 or args.fps <= 0:
        parser.error("frames must be 8n+1 (at least 9) and fps must be positive")
    if args.output.suffix.lower() != ".mp4":
        parser.error("output must have an .mp4 extension")
    return args


def main():
    args = parse_args()
    checkpoint = args.models / "ltx-2.3-22b-distilled.safetensors"
    upsampler = args.models / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
    gemma = args.gemma or args.models / "gemma"
    command = [
        sys.executable, "-m", "ltx_pipelines.distilled",
        "--distilled-checkpoint-path", str(checkpoint.resolve()),
        "--spatial-upsampler-path", str(upsampler.resolve()),
        "--gemma-root", str(gemma.resolve()), "--output-path", str(args.output.resolve()),
        "--prompt", args.prompt, "--seed", str(args.seed), "--width", str(args.width),
        "--height", str(args.height), "--num-frames", str(args.frames),
        "--frame-rate", str(args.fps),
    ]
    if args.image:
        command.extend(["--image", str(args.image.resolve()), "0", "1.0", "33"])
    if args.dry_run:
        print(shlex.join(command))
        return

    if not args.output.parent.is_dir() or args.output.exists():
        raise SystemExit("Choose a new output file in an existing directory.")
    required_files = [checkpoint, upsampler]
    if args.image:
        required_files.append(args.image)
    missing = [str(path) for path in required_files if not path.is_file()]
    if not gemma.is_dir():
        missing.append(str(gemma))
    if missing:
        raise SystemExit("Missing model or input files: " + ", ".join(missing))
    if importlib.util.find_spec("ltx_pipelines") is None:
        raise SystemExit("Install the upstream ltx-pipelines package first.")
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
    if not args.output.is_file() or not args.output.stat().st_size:
        raise SystemExit("The pipeline exited without writing a video.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
