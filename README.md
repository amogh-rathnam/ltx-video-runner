# LTX Video Runner

[![Checks](https://github.com/amogh-rathnam/ltx-video-runner/actions/workflows/ci.yml/badge.svg)](https://github.com/amogh-rathnam/ltx-video-runner/actions/workflows/ci.yml)

A job runner for the LTX-2.3 distilled video pipeline. It compiles single jobs or repeatable batches, records the model and render settings, and verifies previous output before resuming a batch.

## Preview a job

```sh
python3 generate_video.py --dry-run --prompt "Rain ripples across a lake at dawn"
```

## Render

Set up the [official LTX-2 pipeline](https://github.com/Lightricks/LTX-2) in a compatible CUDA environment. This wrapper targets the interface at upstream commit `ae855f853884`. Download the two weight files named below and a compatible Gemma encoder according to the upstream model instructions. Model weights and third-party source are separate from this project.

```text
models/
├── ltx-2.3-22b-distilled.safetensors
├── ltx-2.3-spatial-upscaler-x2-1.1.safetensors
└── gemma/
```

```sh
python3 generate_video.py --prompt "Clouds drift over a quiet mountain lake" \
  --image input.png --output lake.mp4
```

Use `--help` for size, frame count, frame rate, and seed. The wrapper and command generation can be checked without model weights. Full rendering requires the upstream runtime, compatible weights, and a supported GPU.


## Run a batch

```sh
python3 generate_video.py --batch examples/batch.json --dry-run
python3 generate_video.py --batch examples/batch.json --resume
```

Specify a prompt and output for each job. The manifest resolves output and image paths relative to its own directory. The runner renders to a temporary file, then publishes the MP4 after the upstream process succeeds. Its accompanying `.render.json` records rendering parameters, local model file signatures, and output SHA-256. Resume checks the manifest and file digest before skipping a job.

```sh
python3 -m unittest discover -s tests -v
```

The tests simulate the upstream process and exercise batch validation, failed renders, and resume behavior.
