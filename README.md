# LTX Video Runner

A command-line wrapper for running the LTX-2.3 distilled pipeline with reproducible settings. It supports text prompts and optional image conditioning, validates local inputs, and asks the upstream pipeline to encode an MP4 with video and audio.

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
