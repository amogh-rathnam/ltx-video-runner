import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jobs import ModelFiles, RenderJob, command_for, load_batch
from renderer import render


class JobTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.models = ModelFiles(self.root, self.root / "gemma")
        self.models.gemma.mkdir()
        for path in (self.models.checkpoint, self.models.upsampler, self.models.gemma / "weights"):
            path.write_text("test fixture")
        self.job = RenderJob("Test prompt", output=self.root / "out.mp4")

    def test_manifest_paths_are_resolved_and_duplicate_outputs_are_rejected(self):
        manifest = self.root / "batch.json"
        rows = [{"prompt": "One", "output": "a.mp4", "image": "input.png"}]
        manifest.write_text(json.dumps(rows))
        [job] = load_batch(manifest)
        self.assertEqual(job.image, self.root / "input.png")
        self.assertEqual(command_for(job, self.models)[-5:], ["--image", str(job.image), "0", "1.0", "33"])
        manifest.write_text(json.dumps(rows * 2))
        with self.assertRaisesRegex(ValueError, "already appears"):
            load_batch(manifest)

    def test_rejects_incompatible_dimensions_and_nonfinite_fps(self):
        with self.assertRaisesRegex(ValueError, "multiples"):
            RenderJob("test", height=510)
        with self.assertRaisesRegex(ValueError, "finite"):
            RenderJob("test", fps=float("nan"))

    @patch("renderer.subprocess.run")
    def test_failed_render_never_exposes_partial_output(self, upstream):
        def fail(command, check):
            Path(command[command.index("--output-path") + 1]).write_bytes(b"partial")
            raise subprocess.CalledProcessError(3, command)
        upstream.side_effect = fail
        with self.assertRaises(subprocess.CalledProcessError):
            render(self.job, self.models)
        self.assertFalse(self.job.output.exists())
        self.assertEqual(list(self.root.glob(".ltx-render-*")), [])

    @patch("renderer.subprocess.run")
    def test_resume_reuses_only_intact_matching_output(self, upstream):
        def finish(command, check):
            Path(command[command.index("--output-path") + 1]).write_bytes(b"video fixture")
        upstream.side_effect = finish
        self.assertTrue(render(self.job, self.models))
        self.assertFalse(render(self.job, self.models, resume=True))
        self.job.output.write_bytes(b"unrelated file")
        with self.assertRaises(FileExistsError):
            render(self.job, self.models, resume=True)
        self.assertEqual(upstream.call_count, 1)
