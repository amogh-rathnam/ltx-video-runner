"""Run a validated render and publish completed output files."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from jobs import ModelFiles, RenderJob, command_for


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_signature(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "modified_ns": stat.st_mtime_ns}


def job_signature(job: RenderJob, models: ModelFiles) -> dict:
    required_files = [models.checkpoint, models.upsampler]
    if job.image:
        required_files.append(job.image)
    missing = [str(path) for path in required_files if not path.is_file()]
    if not models.gemma.is_dir():
        missing.append(str(models.gemma))
    if missing:
        raise ValueError("Missing model or input files: " + ", ".join(missing))
    return {
        "pipeline": "ltx_pipelines.distilled",
        "parameters": job.parameters(),
        "checkpoint": file_signature(models.checkpoint),
        "upsampler": file_signature(models.upsampler),
        "gemma": [file_signature(path) for path in sorted(models.gemma.rglob("*")) if path.is_file()],
        "image_sha256": sha256(job.image) if job.image else None,
    }


def render(job: RenderJob, models: ModelFiles, *, resume=False) -> bool:
    if not job.output.parent.is_dir():
        raise ValueError("The output directory does not exist.")
    metadata = job.output.with_suffix(".render.json")
    signature = job_signature(job, models)
    if job.output.exists() or metadata.exists():
        if resume and job.output.is_file() and metadata.is_file():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            if saved.get("job") == signature and saved.get("output_sha256") == sha256(job.output):
                return False
        raise FileExistsError(f"Output already exists with a different or missing manifest: {job.output}")

    with TemporaryDirectory(prefix=".ltx-render-", dir=job.output.parent) as temp:
        staged = Path(temp) / job.output.name
        subprocess.run(command_for(job, models, staged), check=True)
        if not staged.is_file() or not staged.stat().st_size:
            raise ValueError("The upstream pipeline did not produce a video.")
        staged_manifest = Path(temp) / metadata.name
        staged_manifest.write_text(json.dumps({"job": signature, "output_sha256": sha256(staged)}, indent=2) + "\n")
        os.link(staged, job.output)
        os.link(staged_manifest, metadata)
    return True
