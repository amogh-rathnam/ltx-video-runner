"""Validate render jobs and translate them to the upstream LTX command line."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import sys


@dataclass(frozen=True)
class RenderJob:
    prompt: str
    output: Path = Path("output.mp4")
    image: Path | None = None
    width: int = 768
    height: int = 512
    frames: int = 121
    fps: float = 25.0
    seed: int = 42

    def __post_init__(self):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Prompt must contain text.")
        if not all(type(value) is int and value >= 64 and value % 64 == 0 for value in (self.width, self.height)):
            raise ValueError("Width and height must be positive multiples of 64.")
        if type(self.frames) is not int or self.frames < 9 or (self.frames - 1) % 8:
            raise ValueError("Frame count must be 8n+1 and at least 9.")
        if type(self.fps) not in (int, float) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Frame rate must be positive and finite.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Seed must be a nonnegative 63-bit integer.")
        if self.output.suffix.lower() != ".mp4":
            raise ValueError("Output must have an .mp4 extension.")

    def parameters(self):
        return {**asdict(self), "output": str(self.output.resolve()),
                "image": str(self.image.resolve()) if self.image else None}


@dataclass(frozen=True)
class ModelFiles:
    directory: Path
    gemma: Path

    @property
    def checkpoint(self):
        return self.directory / "ltx-2.3-22b-distilled.safetensors"

    @property
    def upsampler(self):
        return self.directory / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"


def load_batch(path: Path) -> list[RenderJob]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values:
        raise ValueError("Batch must contain a JSON array of render jobs.")
    jobs = []
    seen = set()
    for index, entry in enumerate(values, 1):
        try:
            if not isinstance(entry, dict) or not entry.get("output"):
                raise ValueError("Each batch job needs an output.")
            row = dict(entry)
            row["output"] = (path.parent / row["output"]).resolve()
            if row.get("image") is not None:
                row["image"] = (path.parent / row["image"]).resolve()
            job = RenderJob(**row)
            if job.output in seen:
                raise ValueError("Output path already appears in this batch.")
            seen.add(job.output)
            jobs.append(job)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Batch job {index}: {error}") from error
    return jobs


def command_for(job: RenderJob, models: ModelFiles, output: Path | None = None) -> list[str]:
    args = [
        sys.executable, "-m", "ltx_pipelines.distilled",
        "--distilled-checkpoint-path", str(models.checkpoint.resolve()),
        "--spatial-upsampler-path", str(models.upsampler.resolve()),
        "--gemma-root", str(models.gemma.resolve()), "--output-path", str((output or job.output).resolve()),
        "--prompt", job.prompt, "--seed", str(job.seed), "--width", str(job.width),
        "--height", str(job.height), "--num-frames", str(job.frames), "--frame-rate", str(job.fps),
    ]
    if job.image:
        args.extend(["--image", str(job.image.resolve()), "0", "1.0", "33"])
    return args
