# COMFY-FLASH OMNI — Hybrid Generative Architecture

## Executive design

Flash Omni is a **multi-engine generation system**, not a tensor-level checkpoint merge. MiniMax H3, its Singularity fine-tune, and Wan 2.2 do not share one interchangeable architecture. The reliable way to combine them is to route a shared creative specification into the right engine and compose outputs in ComfyUI.

| Engine | Role | Use |
|---|---|---|
| MiniMax H3 Singularity Ref2VA V2 | Primary multimodal video engine | Reference-driven video, subject/scene continuity, audio-aware scenes |
| MiniMax H3 components | Supporting encoder and VAEs | H3 text, video-latent and audio-latent processing |
| Wan 2.2 TI2V-5B | Secondary video engine | Lighter single-model text-to-video/image-to-video |
| Wan 2.2 14B | Optional specialist | Matched high-noise/low-noise T2V or I2V passes |
| Flash Cinematic SDXL LoRA | Still-image branch | Photorealistic stills, posters, keyframes and concept frames |
| Flash Cinema Prompt Compiler | Shared creative control | Consistent camera, lighting, color, motion and negative constraints |

## MiniMax H3 and Singularity relationship

Singularity is already a community fine-tune of MiniMax H3 Ref2VA. It is not a third independent architecture to merge into H3 again. The preferred default is the V2 pruned INT8 Ref2VA checkpoint from `WarmBloodAban/Minimax-h3_Singularity`, with the matching ComfyUI H3 text encoder and audio/video VAE dependencies. The V1.3 pruned INT8 checkpoint is available as a fallback. Do not mix V1.3 and V2 weights in one file.

## Why weights stay separate

- H3 uses its own multimodal transformer and modality-specific encoders/VAEs.
- Wan 2.2 has a different video diffusion architecture. Its 14B route divides denoising between high-noise and low-noise experts; these are a matched pair, not interchangeable alternatives.
- The SDXL LoRA in this repository is trained for SDXL. It cannot be attached to H3 or Wan as if it were a compatible adapter.
- Averaging or concatenating unrelated `.safetensors` tensors does not create a meaningful hybrid model and may corrupt both checkpoints.

Flash Omni combines workflows, model routing, prompt conditioning and post-processing while preserving architecture-specific weights. The local Flash Cinema Prompt Compiler provides structured shot-brief normalization; it is not the official hosted H3-Context-IR system or a reproduction of its internal implementation.

## Generation graph

1. **Creative brief:** subject, scene, action, aspect ratio, duration, mood and reference assets.
2. **Flash Cinema Prompt Compiler:** normalize the brief into subject identity, environment, lens/camera movement, lighting, color, motion and negative constraints.
3. **Engine selection:** H3 Singularity for multimodal reference-to-video/audio-aware scenes; Wan TI2V-5B for lighter T2V/I2V; Wan 14B for specialist runs; SDXL + Flash LoRA for stills.
4. **Generation:** use the official native ComfyUI template. Do not feed one engine's latent tensors directly into another.
5. **Finishing:** assemble shots, synchronize/replace audio where needed, upscale/interpolate if appropriate, then export.
6. **Evaluation:** compare fixed prompts and references; log model revision, seed, adapter strength, sampler, steps, resolution and output metadata.

## Recommended first install

Start with `h3-singularity-v2` for the flagship multimodal route. Add `wan-ti2v-5b` for an alternate video engine. The official ComfyUI guide describes Wan TI2V-5B as suitable for native offloading on an 8 GB VRAM device. The Wan 14B profiles are optional and substantially heavier.

```bash
python -m pip install --upgrade huggingface_hub
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile h3-singularity-v2
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-ti2v-5b
```

The installer downloads from named Hugging Face repositories into standard ComfyUI model folders. It does not auto-download several dozen gigabytes unless you explicitly select a profile. Review the source model cards and accept any required terms before downloading.

## Training strategy for Flash identity

The existing `train_colab.ipynb` remains the SDXL still-image LoRA training track. It is not an H3/Wan trainer. To transfer Flash's visual identity to video engines, use separate training experiments and compatible tooling for each target model. Do not claim a shared LoRA is cross-compatible until the target loader accepts it and controlled tests demonstrate that it works.

## Evaluation matrix

Test close-up portraits, full-body subjects and wide environments; daylight, tungsten interiors, mixed neon, blue hour and night; slow dolly, handheld tracking, orbit and fast action; static and moving camera; subject/wardrobe/prop continuity; skin and materials without waxiness; H3 audio-video synchronization; and Wan temporal stability.

## Upstream references

- [MiniMax H3 official repository](https://github.com/MiniMax-AI/MiniMax-H3)
- [MiniMax H3 architecture/release](https://www.minimax.io/news/minimax-h3-open-source)
- [Singularity V2 model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity)
- [Comfy-Org MiniMax H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3)
- [ComfyUI Wan 2.2 guide](https://docs.comfy.org/tutorials/video/wan/wan2_2)
- [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
