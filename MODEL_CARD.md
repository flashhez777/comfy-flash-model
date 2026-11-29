# Comfy-Flash-Omni — Project Model Card

## Status
Hybrid ComfyUI stack and training framework. This repository does not yet contain original trained Flash Omni weights. It installs compatible upstream engines and keeps a separate SDXL still-image LoRA training workflow.

## Intended capability
- MiniMax H3 Singularity Ref2VA for multimodal reference-driven video and audio-aware workflows.
- Wan 2.2 for alternate text/image-to-video generation, including TI2V-5B and optional 14B high/low-noise expert pairs.
- Flash Cinematic SDXL LoRA for still images and keyframes.
- Shared prompt/shot metadata for consistent camera language, lighting, atmosphere, composition and motion across engines.

## Architecture boundary
Singularity is a community fine-tune of MiniMax H3 Ref2VA. Wan 2.2 is a separate video architecture. SDXL LoRA weights are not automatically compatible with H3 or Wan. Flash integrates them through ComfyUI workflows and common media/prompt interfaces; it does not merge their weight tensors.

## Preferred upstream models
- Singularity V2 pruned INT8 Ref2VA (preferred) or V1.3 pruned INT8 (fallback): `WarmBloodAban/Minimax-h3_Singularity`
- H3 Qwen3-VL text encoder and audio/video VAEs: `Comfy-Org/MiniMax-H3`
- Wan 2.2 TI2V-5B and optional 14B T2V/I2V: `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`
- Wan UMT5 text encoder and 14B VAE: `Comfy-Org/Wan_2.1_ComfyUI_repackaged`
- Flash Cinematic image adapter: future SDXL LoRA output, after training on a rights-cleared dataset.

## Visual direction
Photorealistic cinematic frames, natural skin/material response, realistic exposure, motivated lighting, atmospheric depth, controlled contrast, nuanced filmic color, intentional camera language and coherent subject motion.

## Evaluation plan
Run fixed prompts and reference assets on each engine. Include close portraits, full-body subjects, wide environments, daylight, mixed practical lighting, night exteriors, slow camera moves, fast action and multi-shot continuity. For H3, test audio/video timing, speech quality and reference conditioning. For Wan, test motion stability, temporal flicker, action coherence and subject consistency. Record model revisions, prompts, seeds, sampler settings, resolution, durations and output hashes.

## Limitations
- The upstream model families are not tensor-compatible.
- H3 Singularity Ref2VA and H3 FL2VA are different variants; load the correct workflow for the installed checkpoint.
- Wan 2.2 14B T2V/I2V workflows use matched high-noise and low-noise experts.
- Current `train_colab.ipynb` trains an SDXL LoRA only; it does not train H3 or Wan adapters.
- Hardware requirements depend on exact model precision, ComfyUI/PyTorch/CUDA build, and system RAM/VRAM.

## Distribution and licensing
Review the MiniMax H3 Community License, Singularity repository terms, Wan 2.2 Apache 2.0 license, SDXL license and the rights for every training image before distributing outputs or derived weights. This repository's code license does not override upstream model terms.

## Release checklist
- [ ] Model asset revisions and file hashes recorded
- [ ] Exact ComfyUI version and dependency versions pinned
- [ ] Native H3 Singularity Ref2VA workflow verified
- [ ] Native Wan 2.2 TI2V-5B workflow verified
- [ ] Optional 14B Wan routes verified with the matched expert pair
- [ ] Fixed prompt/reference benchmark run for each route
- [ ] SDXL LoRA evaluated separately from video engines
- [ ] Dataset provenance and licenses reviewed
- [ ] No incompatible or synthetic weight merge represented as a model
