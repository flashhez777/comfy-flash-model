# COMFY-FLASH OMNI — Architecture, Hardware and Evaluation

## System design

Flash Omni is an architecture-aware multi-engine generation system, not a tensor-level checkpoint merge. MiniMax H3, Wan 2.2 and SDXL do not share interchangeable transformer, latent, VAE or adapter architectures. The reliable integration boundary is a shared creative specification plus compatible ComfyUI workflows and decoded media outputs.

| Engine | Role | Resource profile |
|---|---|---|
| MiniMax H3 Singularity Ref2VA V2 | Primary multimodal/reference video branch | Large diffusion checkpoint plus text encoder and audio/video VAEs |
| MiniMax H3 components | Encoder and modality-specific VAEs | Load only when the H3 workflow needs them |
| Wan 2.2 TI2V-5B | Lower-footprint T2V/I2V route | Native model offloading; best first route for constrained GPUs |
| Wan 2.2 14B | Specialist T2V/I2V route | Matched high-noise/low-noise experts; heavier model and RAM/VRAM pressure |
| Flash Cinematic SDXL LoRA | Still-image branch | Independent image model and training stack |
| Flash Cinema Prompt Compiler | Shared creative control | Lightweight CPU-side prompt construction |

## H3 and Singularity

Singularity is a community fine-tune of MiniMax H3 Ref2VA. It is not an additional architecture and should not be merged into H3 a second time. The preferred profile is the V2 pruned INT8 Ref2VA checkpoint; V1.3 pruned INT8 is a fallback. The installer keeps the diffusion checkpoint, Qwen3-VL text encoder, video VAE and audio VAE in their respective ComfyUI folders.

Use the native H3 Ref2VA graph. Ref2VA and FL2VA are different variants; a Ref2VA model must not be loaded as though it were FL2VA.

## Why model weights stay separate

- H3 has its own multimodal transformer and modality-specific encoders/VAEs.
- Wan 2.2 is a separate video diffusion architecture. Its 14B route uses separate high-noise and low-noise experts as a matched pair.
- The SDXL LoRA is trained for SDXL. It cannot be attached to H3 or Wan as if it were a compatible adapter.
- Averaging or concatenating unrelated Safetensors tensors does not create a meaningful hybrid model and may corrupt checkpoints.

Flash combines workflow routing, a common shot brief, prompt conditioning and decoded media post-processing. It does not pass incompatible latent tensors between model families.

## NVIDIA RTX 20/30/40/50 and mixed-GPU compatibility

See [NVIDIA RTX compatibility matrix](NVIDIA_RTX_COMPATIBILITY.md) for generation, compute-capability, PyTorch-wheel, VRAM-tier and multi-GPU behavior. The profiler inventories each card individually, checks the active PyTorch architecture list, selects a single primary card using actual free/total VRAM, and never claims separate VRAM pools automatically.

## Hardware and memory strategy

### Hardware discovery

Run:

```bash
python scripts/flash_hardware.py --profile wan-ti2v-5b --comfyui /path/to/ComfyUI
python scripts/flash_hardware.py --profile h3-singularity-v2 --json
```

The probe is read-only. It checks CPU identity/thread count, system RAM and available RAM, every PyTorch-visible NVIDIA GPU's RTX generation, compute capability, total/free VRAM and compiled CUDA architecture compatibility, plus PyTorch-visible ROCm, Intel XPU or Apple Metal devices. NVIDIA nvidia-smi is used as a fallback when PyTorch cannot enumerate CUDA; that path inventories hardware but cannot verify the active PyTorch wheel's compatibility. It also checks free disk space for an optional model-store path.

### Practical profiles

| GPU VRAM | First recommendation | Notes |
|---:|---|---|
| Below 8 GB | Small image workflows or CPU-assisted experiments | Below the documented lower-bound for the Wan TI2V-5B offload route |
| 8–12 GB | Wan 2.2 TI2V-5B | Native ComfyUI offloading, batch 1, conservative resolution/frame count |
| 12–20 GB | Wan TI2V-5B; selectively test larger branches | Monitor system RAM and peak VRAM; use CPU VAE when required |
| 20–24 GB | Larger graphs become more practical | A large checkpoint still may not fit wholly on GPU |
| 24 GB+ | Test H3 and Wan 14B with measured offload | Leave headroom for activations, VAE decode, display and other processes |

These are operational starting points, not minimum requirements or fit guarantees. ComfyUI documents Wan 2.2 TI2V-5B native offloading down to 8 GB VRAM. The H3 Singularity pruned INT8 diffusion checkpoint is approximately 21 GB **on disk**; that size does not state its runtime VRAM requirement. The H3 route also needs a text encoder and two VAEs. Do not derive VRAM needs from checkpoint file size alone.

System RAM matters whenever ComfyUI offloads weights or stages text encoders/VAEs. On systems with less than 24 GiB RAM, keep one model route active, close browsers and other GPU/CPU-heavy applications, and watch available RAM. A 32–64 GiB class system offers more flexibility for large offloaded workflows, but does not guarantee a particular graph will run. Swap can prevent abrupt out-of-memory termination; it cannot substitute for RAM bandwidth or GPU compute.

### ComfyUI launch guidance

On multi-GPU systems, the profiler uses ComfyUI's --cuda-device and --default-device flags to retain visibility of supported cards and choose a primary device. Secondary cards do not automatically add VRAM to the primary card; a compatible workflow or custom node must explicitly place operations on them. See the [official ComfyUI startup-flags reference](https://docs.comfy.org/development/comfyui-server/startup-flags).


The hardware probe suggests rather than applies flags:

- Under 12 GiB VRAM: `--lowvram --cpu-vae --cache-none --preview-method none` is a conservative starting point.
- 12–20 GiB VRAM: consider `--cpu-vae --cache-none` when VAE decoding or node caching causes pressure.
- Higher VRAM: retain ComfyUI defaults unless a measured bottleneck justifies a change.
- No accelerator: `--cpu` is an explicit fallback and will be slow.

Current ComfyUI command-line semantics evolve. In current builds, dynamic VRAM can change the effect of legacy `--lowvram`; check your installed `python main.py --help` and official startup documentation before changing launch settings. Avoid `--highvram` or GPU-only modes on constrained GPUs. Do not force FP8/BF16 settings unless the device and installed PyTorch runtime support them.

### Universal memory practices

1. Install only the model route that is needed; do not install/load all variants by default.
2. Keep H3, Wan 14B and SDXL in separate workflows and unload models between routes.
3. Start with batch size 1, lower resolution and fewer frames; increase one dimension at a time.
4. Use CPU VAE decode only when VRAM pressure justifies the extra RAM and transfer time.
5. For training, use gradient checkpointing, SDPA, cached latents/encoder outputs and a conservative LoRA rank.
6. Monitor GPU VRAM **and** system RAM during text encoding, sampling and VAE decode.
7. Do not install random CUDA, ROCm, XPU or xFormers wheels just to chase speed. Match PyTorch, driver/runtime and ComfyUI builds for the detected accelerator.

## Model routing

1. **Creative brief:** subject, identity/reference, scene, action, aspect ratio, duration, mood and target engine.
2. **Flash Cinema Prompt Compiler:** normalize camera, lens, lighting, composition, color, motion and negative constraints.
3. **Engine selection:** H3 Singularity for reference/multimodal scenes; Wan TI2V-5B for lighter video; Wan 14B for specialist runs; SDXL plus Flash LoRA for stills and keyframes.
4. **Native generation:** load the official engine-specific ComfyUI template. Do not feed one engine's latent tensors directly into another.
5. **Media hand-off:** pass decoded images, references, audio/video files and shot metadata between branches.
6. **Finishing:** assemble shots, synchronize/replace audio as required, upscale/interpolate selectively and export.
7. **Evaluation:** store model revision, seed, prompt, sampler, steps, precision, resolution, duration, hardware and output hashes.

## Training strategy

The existing Colab training notebook and shell script train the SDXL still-image LoRA only. They do not train H3 or Wan adapters. Training a Flash identity adapter for H3 or Wan requires architecture-specific compatible training recipes and separate evaluation. Do not claim cross-architecture adapter compatibility until a target loader and controlled tests prove it.

The training starter configuration prioritizes batch size 1, mixed precision, cached latents/text encoder outputs, gradient checkpointing and SDPA. Reduce dataset resolution to 768 or 512 for constrained GPUs before reducing image quality through arbitrary quantization. Choose BF16 only when supported by the actual accelerator and PyTorch build.

## Evaluation matrix

Test portrait close-ups, full-body subjects and wide environments; daylight, tungsten interiors, mixed neon, blue hour and night; slow dolly, handheld tracking, orbit and fast action; static and moving camera; subject/wardrobe/prop continuity; skin and materials without waxiness; H3 audio/video timing; and Wan temporal stability. Compare fixed prompts and reference assets, not unrelated one-off generations.

Record model revisions, prompts, seeds, adapter weights, sampler settings, precision, output resolution/frame count/duration, measured peak VRAM, peak system RAM and output hashes. Report failure cases alongside successful samples.

## Upstream references

- [MiniMax H3 official repository](https://github.com/MiniMax-AI/MiniMax-H3)
- [Singularity V2 model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity)
- [Comfy-Org MiniMax H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3)
- [ComfyUI Wan 2.2 guide](https://docs.comfy.org/tutorials/video/wan/wan2_2)
- [ComfyUI startup flags](https://docs.comfy.org/development/core-concepts/command-line-arguments)
- [Wan 2.2 TI2V-5B](https://huggingface.co/Comfy-Org/Wan_2.2)


## Adaptive runtime and benchmark tools

The project ships an opt-in runtime layer described in [FLASH_RUNTIME.md](FLASH_RUNTIME.md). FlashPyTorch measures attention backends per shape and applies only scoped TF32 defaults; FlashCUDA builds an optional, numerically tested fused activation primitive; Flash benchmark runs real ComfyUI API workflows with VRAM/RAM sampling and safe OOM retries; and Flash dispatcher routes whole jobs across GPU-pinned ComfyUI workers.

The runtime recognizes native ComfyUI AIMDO and leaves allocator lifecycle to ComfyUI. It never inserts a second allocator. Mixed-generation multi-GPU placement is achieved through independent workers and workflow dispatch; ordinary ComfyUI model execution must not assume VRAM from separate cards is pooled.
