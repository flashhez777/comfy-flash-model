# GitHub Copilot instructions — COMFY-FLASH OMNI

## Project identity and architecture

- This repository maintains an architecture-aware ComfyUI generation and training stack.
- It routes between distinct engines and workflows: MiniMax H3 Singularity Ref2VA, Wan 2.2, and a separate Flash Cinematic SDXL LoRA track.
- This is a routed multi-engine system, not a merged checkpoint. Do not merge unrelated H3, Wan, and SDXL tensors or describe their weights/adapters as interchangeable.
- Read `README.md`, `MODEL_CARD.md`, and the relevant architecture/runtime documentation before changing model routing, installers, workflows, kernels, or training.
- Preserve explicit distinctions between on-disk checkpoint size, peak VRAM, system RAM, and measured end-to-end performance.

## Engineering method

- Inspect the target machine and installed software rather than assuming a GPU, CUDA, PyTorch, ComfyUI, or model version.
- Treat hardware-probe output as informational unless a real benchmark has measured the workload. Separate detected capabilities from verified compatibility.
- Preserve conservative, explicit model selection. Do not silently download every model profile or change an existing ComfyUI installation.
- Keep model downloads selective, path-safe, atomic, hash-verified, and accompanied by accurate installation metadata.
- Preserve CPU/GPU backend boundaries and per-device VRAM accounting. Do not assume VRAM from separate GPUs is pooled for ordinary model-fit calculations.
- Keep training targets explicit: the current LoRA trainer targets SDXL, not H3 or Wan.
- Treat generated profiles and benchmark artifacts as measurement data, not model weights or executable kernels.

## Validation

Use the repository's documented checks where applicable:

- Python syntax: `python -m py_compile scripts/*.py`
- Unit tests: `python -m unittest discover -s tests -v`
- Hardware probe: `python scripts/flash_hardware.py --profile wan-ti2v-5b --json`

Run focused tests first, then broader checks. Do not claim real model inference, CUDA execution, GPU compatibility, peak memory, or speedups unless they were measured on compatible hardware with the relevant assets. Automated tests do not substitute for end-to-end ComfyUI workflow validation.

## Security, licensing, and reproducibility

- Never commit Hugging Face tokens, credentials, private keys, or other secrets. Use environment variables and avoid exposing tokens in shell history or logs.
- Validate dataset inputs and paths. Use rights-cleared datasets and preserve dataset provenance.
- Review the exact upstream terms for MiniMax H3, Singularity, Wan 2.2, SDXL, dependencies, and training data; this repository's code license does not override them.
- Record model revisions, prompts, seeds, sampler settings, precision, dimensions, duration, hardware, measured RAM/VRAM, and output hashes for reproducible evaluations.
- Do not claim a model, kernel, workflow, or training artifact exists or is validated unless the corresponding artifact and validation are present.

## Git discipline

- Make focused changes and preserve existing workflows, configuration, and user data.
- Avoid unrelated rewrites, dependency additions, destructive cleanup, force-pushes, or history rewriting.
- Review the complete diff and report exact changes, commands run, observed results, and remaining hardware/upstream limitations.
