# Comfy-Flash-Omni — Project Model Card

## Project status

Architecture-aware ComfyUI stack and SDXL LoRA training framework. This repository does not yet contain original trained Flash Omni video weights. It installs compatible upstream engines and maintains a separate Flash Cinematic SDXL still-image LoRA workflow.

## Intended capability

- MiniMax H3 Singularity Ref2VA for multimodal reference-driven video and audio-aware workflows.
- Wan 2.2 for alternate text/image-to-video generation, including TI2V-5B and optional 14B high/low-noise expert pairs.
- Flash Cinematic SDXL LoRA for still images and keyframes.
- Shared prompt/shot metadata for camera language, lighting, atmosphere, composition and motion.
- Hardware-aware installation and ComfyUI launch recommendations for CPU, system RAM, GPU backend and VRAM.

## Architecture boundary

Singularity is a community fine-tune of MiniMax H3 Ref2VA. Wan 2.2 is a separate video architecture. SDXL LoRA weights are not automatically compatible with H3 or Wan. Flash integrates them through ComfyUI workflows and media hand-offs; it does not merge unrelated weight tensors.

## Preferred upstream models

- Singularity V2 pruned INT8 Ref2VA or V1.3 pruned INT8 fallback: `WarmBloodAban/Minimax-h3_Singularity`
- H3 Qwen3-VL text encoder and audio/video VAEs: `Comfy-Org/MiniMax-H3`
- Wan 2.2 TI2V-5B and optional 14B T2V/I2V: `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`
- Wan UMT5 text encoder and 14B VAE: `Comfy-Org/Wan_2.1_ComfyUI_repackaged`
- Flash Cinematic image adapter: future SDXL LoRA output, after training on a rights-cleared dataset.

## Hardware behavior and limitations

- The hardware probe is informational and does not benchmark or guarantee model fit.
- The Wan 2.2 TI2V-5B route is documented by ComfyUI for native offloading down to 8 GB VRAM; resolution, frame count, model precision, ComfyUI version and other running applications affect actual fit.
- The Singularity V2 pruned INT8 diffusion file is approximately 21 GB on disk. This is not a minimum or peak VRAM measurement.
- H3 requires companion text-encoder and VAE assets, increasing disk, RAM and runtime requirements beyond the diffusion file.
- Wan 2.2 14B routes use paired high-noise/low-noise experts and are substantially heavier than TI2V-5B.
- CPU offloading uses system RAM and may be very slow. Swap is not a substitute for physical RAM or GPU compute.
- CUDA, ROCm, Intel XPU and Apple Metal support depends on matching PyTorch, driver/runtime and ComfyUI builds.
- The current trainer targets SDXL only; it does not train H3 or Wan adapters.

## Visual direction

Photorealistic cinematic frames, natural skin/material response, realistic exposure, motivated lighting, atmospheric depth, controlled contrast, nuanced filmic color, intentional camera language and coherent subject motion.

## Evaluation plan

Run fixed prompts and reference assets on each engine. Include close portraits, full-body subjects, wide environments, daylight, mixed practical lighting, night exteriors, slow camera moves, fast action and multi-shot continuity. For H3, test audio/video timing, speech quality and reference conditioning. For Wan, test motion stability, temporal flicker, action coherence and subject consistency. Record model revisions, prompts, seeds, sampler settings, precision, resolution, duration, measured peak VRAM/RAM and output hashes.

## Licensing

Check exact upstream terms for MiniMax H3, the Singularity release, Wan 2.2, SDXL and every training image before commercial use or redistribution. This repository's code license does not override upstream model licenses or grant rights to any training images.

## Release checklist

- [ ] Model asset revisions and file hashes recorded
- [ ] Exact ComfyUI version and dependency versions pinned
- [ ] Native H3 Singularity Ref2VA workflow verified
- [ ] Native Wan 2.2 TI2V-5B workflow verified
- [ ] Optional 14B Wan routes verified with the matched expert pair
- [ ] Hardware report captured for each benchmark device
- [ ] Peak RAM and VRAM measured at each workflow stage
- [ ] Fixed prompt/reference benchmark run for each route
- [ ] SDXL LoRA evaluated separately from video engines
- [ ] Dataset provenance and licenses reviewed
- [ ] No incompatible or synthetic weight merge represented as a model


## Flash runtime and weight artifacts

The runtime toolkit adds FlashPyTorch attention benchmarks, optional PyTorch compile measurements, FlashCUDA C++/CUDA kernel sources, ComfyUI workflow VRAM benchmarking, conservative OOM retries, and independent multi-GPU worker dispatch.

The existing SDXL LoRA trainer emits a real Safetensors checkpoint only after training completes on a compatible GPU with a rights-cleared dataset. No trained H3 or Wan weights are produced by the runtime utilities.

The optional files ending in .profile.safetensors are numeric benchmark profiles. Their metadata identifies them as profiling data and not model weights. Safetensors is a tensor serialization format: CUDA functions, compiled extensions and executable kernels remain in source/build artifacts and are not embedded into these files.

The first FlashCUDA fused SiLU-gate kernel is a standalone primitive validated against PyTorch. It is not automatically substituted into an H3/Wan transformer graph and no end-to-end model speedup is claimed until a compatible model integration and real workflow benchmark are available.
