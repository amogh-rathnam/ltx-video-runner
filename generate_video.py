#!/usr/bin/env python3
"""Prepare and run reproducible LTX-2.3 video generation jobs."""

import argparse
import importlib.util
from pathlib import Path
import shlex
import subprocess

from jobs import ModelFiles, RenderJob, command_for, load_batch
from renderer import render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="generate one video")
    mode.add_argument("--batch", type=Path, help="load multiple renders from a JSON file")
    parser.add_argument("--image", type=Path, help="conditioning image for a single render")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gemma", type=Path, help="local Gemma model directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true", help="print commands without loading models")
    parser.add_argument("--resume", action="store_true", help="reuse completed outputs whose manifest matches")
    args = parser.parse_args(argv)
    settings = {
        field: getattr(args, field) for field in ("image", "output", "width", "height", "frames", "fps", "seed")
        if getattr(args, field) is not None
    }
    if args.batch and settings:
        parser.error("Set individual output and rendering options inside the batch file.")
    try:
        jobs = load_batch(args.batch) if args.batch else [RenderJob(args.prompt, **settings)]
        models = ModelFiles(args.models, args.gemma or args.models / "gemma")
        if args.dry_run:
            for job in jobs:
                print(shlex.join(command_for(job, models)))
            return
        if importlib.util.find_spec("ltx_pipelines") is None:
            raise ValueError("Install the upstream ltx-pipelines package first.")
        for job in jobs:
            created = render(job, models, resume=args.resume)
            print(f"{'Saved' if created else 'Already verified'} {job.output}")
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode if error.returncode > 0 else 1, f"Upstream render exited with {error.returncode}.\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
