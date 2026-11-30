# COMFY-FLASH OMNI

**Photorealistic • Cinematic • Image • Video • Native Audio • ComfyUI**

Flash Omni is an architecture-aware generation stack for ComfyUI. It coordinates MiniMax H3 Singularity, Wan 2.2 and a separate Flash Cinematic SDXL LoRA track through compatible native workflows, shared creative direction and model-routing guidance.

> **This is a routed multi-engine system, not a merged checkpoint.** H3, Wan and SDXL have different architectures. Their weights and adapters remain separate. Flash unifies them through workflows, prompt/shot planning, media hand-offs and post-processing.

## Model stack

| Branch | Purpose | Resource posture |
|---|---|---|
| MiniMax H3 Singularity Ref2VA V2 | Reference-driven multimodal video | Large model stack; use H3-native offloading |
| MiniMax H3 components | Qwen3-VL text encoder and H3 audio/video VAEs | Loaded by H3 graph, not by Wan/SDXL |
| Wan 2.2 TI2V-5B | Lighter text/image-to-video | Best starting video route for constrained GPUs |
| Wan 2.2 14B T2V/I2V | Higher-capacity specialist routes | Paired high/low-noise experts; substantial memory |
| Flash Cinematic SDXL LoRA | Still images, posters, keyframes | Independent SDXL image branch |
| Flash Cinema Prompt Compiler | Shared cinematography language | CPU-only lightweight utility |

Singularity is already a community fine-tune of MiniMax H3 Ref2VA. It is not a separate architecture to merge into H3 again. V2 pruned INT8 is the preferred H3 profile; V1.3 pruned INT8 remains available as a fallback.

See [docs/FLASH_OMNI_ARCHITECTURE.md](docs/FLASH_OMNI_ARCHITECTURE.md) for model boundaries, hardware guidance and workflow design.

## Hardware-aware setup

Inspect the actual machine before downloading models or launching ComfyUI:

```bash
python scripts/flash_hardware.py --profile wan-ti2v-5b --comfyui /path/to/ComfyUI
python scripts/flash_hardware.py --profile h3-singularity-v2 --json
python scripts/flash_hardware.py --profile wan-ti2v-5b --primary-device 1
```

The probe reports CPU threads, system RAM, available RAM, each NVIDIA GPU's actual RTX generation/compute capability/total and free VRAM, the PyTorch CUDA architecture list, and optional model-store disk space. It handles RTX 20xx/Turing, 30xx/Ampere, 40xx/Ada and 50xx/Blackwell, including mixed-generation and different-VRAM combinations. It works without PyTorch by using nvidia-smi, but PyTorch compatibility then remains unverified. It also detects AMD/ROCm, Intel XPU and Apple Metal when exposed by PyTorch.

### Practical starting profiles

| Hardware | Recommended starting point |
|---|---|
| 8–12 GB VRAM | Wan 2.2 TI2V-5B, native offloading, batch 1, moderate resolution and short clips |
| 12–20 GB VRAM | Wan TI2V-5B first; test H3/14B only with measured offloading and sufficient system RAM |
| 20–24 GB VRAM | More room for larger graphs, but do not assume H3 or 14B experts fit fully on GPU |
| 24 GB+ VRAM | Higher-capacity routes become more practical; measure actual peak use and leave headroom |
| No supported GPU | CPU fallback is available for some graphs but is slow and RAM-intensive |

The 8 GB figure is the published lower-bound for the ComfyUI Wan 2.2 TI2V-5B native-offload route, not a guarantee for every resolution or graph. The H3 Singularity pruned INT8 diffusion file is approximately 21 GB **on disk**; its total stack is larger, and checkpoint size must not be confused with runtime VRAM. More RAM can enable CPU offloading but cannot replace GPU compute bandwidth.

The hardware probe selects a primary GPU from actual free/total VRAM, lets you override it with `--primary-device N`, and exposes compatible devices using ComfyUI's `--cuda-device` and `--default-device` options. It reports aggregate VRAM only as information: physical VRAM on separate cards is not pooled for ordinary model-fit calculations. Current ComfyUI enables dynamic VRAM automatically on supported NVIDIA systems, so the profiler does not force legacy `--lowvram`; low-memory cases may instead suggest `--cpu-vae --cache-none`. These are suggestions, not permanent system changes. Inspect the flags supported by your installed ComfyUI before changing an existing launch script.

**Memory principles:** load one engine route at a time; do not keep H3, Wan 14B and SDXL resident together; use batch size 1; reduce frame count/resolution before changing drivers; move VAE decode to CPU only when VRAM pressure requires it; use gradient checkpointing for training; avoid `--highvram`/GPU-only modes on constrained cards; and monitor both system RAM and VRAM. Swap can prevent abrupt process termination but is not a performance upgrade.

## Install selected model assets

Local ComfyUI:

```bash
python -m pip install -r requirements.txt
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-ti2v-5b --dry-run
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-ti2v-5b
```

Flagship H3 route:

```bash
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile h3-singularity-v2 --dry-run
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile h3-singularity-v2
```

Other profiles: `h3-singularity-v1.3`, `wan-t2v-14b`, `wan-i2v-14b`. Only the selected profile is installed. The `all` profile is intentionally guarded because it downloads every model variant; it requires an explicit `--yes`.

Set `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` in the environment when access requires authentication. Avoid putting tokens directly in shell history or command-line arguments. Review upstream model cards and accept applicable terms before downloading. The installer validates paths, previews without creating directories in dry-run mode, writes each completed download atomically, calculates SHA-256 hashes, and records an installation manifest.

The installer places files in `models/diffusion_models`, `models/text_encoders` and `models/vae`. For a persistent shared model store, pass that store as `--comfyui` and configure ComfyUI's `extra_model_paths.yaml` accordingly.

## Native ComfyUI workflows

Use **Workflow → Browse Templates → Video** in a recent ComfyUI version:

- [MiniMax H3 Ref2VA](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json)
- [MiniMax H3 I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_i2v.json)
- [Wan 2.2 TI2V-5B](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json)
- [Wan 2.2 14B T2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_t2v.json)
- [Wan 2.2 14B I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_i2v.json)

Singularity Ref2VA is not an FL2VA checkpoint. Load it in the matching Ref2VA graph. Wan 14B workflows require their matched high-noise and low-noise experts. SDXL LoRA weights are not portable to H3 or Wan.

See [workflows/README.md](workflows/README.md) for the routes and caveats.

## Flash Cinema Prompt Compiler

```bash
python scripts/flash_cinema_prompt.py --engine h3 \
  --scene "a lone traveler crossing a rain-soaked Tokyo street at night" \
  --camera "low tracking shot, 35mm anamorphic lens, slow dolly forward" \
  --lighting "cyan shop spill, warm practical signs, wet pavement reflections" \
  --motion "measured walking pace, rain moving through foreground"
```

Targets: `h3`, `wan`, `sdxl`. It compiles an authored creative brief; it does not load model tensors or claim to reproduce private upstream prompt systems.

## Flash Cinematic SDXL training

The separate [train_colab.ipynb](train_colab.ipynb) and `scripts/train_sdxl_lora.sh` train an SDXL still-image LoRA. Training defaults now favor a smaller rank, mixed precision, latent/text-encoder caching, gradient checkpointing, SDPA and batch size 1. Adjust resolution in the dataset TOML for the available GPU; use BF16 only when the installed GPU/PyTorch stack supports it. The shell trainer exposes optimizer, precision, worker and accumulation settings through environment variables.

Validate data before training:

```bash
python -m pip install Pillow
python scripts/check_dataset.py /path/to/dataset --min-side 512
python -m unittest discover -s tests -v
```

Use a rights-cleared image/caption dataset. The trigger token `flashcinematic` is added by the dataset config and should not be repeated in every sidecar caption.

## Validation

```bash
python -m py_compile scripts/*.py
python -m unittest discover -s tests -v
python scripts/flash_hardware.py --profile wan-ti2v-5b --json
```

Automated CI checks Python syntax, unit tests, JSON and notebook structure. Real model execution still requires the selected upstream assets, a compatible ComfyUI/PyTorch runtime and sufficient local hardware.

## Model and dataset licensing

This repository's code license does not override upstream terms. Review the exact terms for MiniMax H3, the Singularity release, Wan 2.2, SDXL and every training image before commercial use or redistribution. Preserve upstream attribution and license notices when required.

## Repository map

- `docs/FLASH_OMNI_ARCHITECTURE.md` — architecture, memory and evaluation strategy
- `docs/NVIDIA_RTX_COMPATIBILITY.md` — RTX 20/30/40/50, mixed-GPU, PyTorch/CUDA and VRAM compatibility
- `configs/flash_omni_models.json` — upstream model assets and install profiles
- `scripts/install_flash_omni_models.py` — safe selective model installer
- `scripts/flash_hardware.py` — CPU/RAM/GPU/VRAM and launch planning probe
- `scripts/flashpytorch.py` — PyTorch, AIMDO and per-shape attention benchmarks
- `scripts/flashcuda.py` + `kernels/flashcuda/` — opt-in compiled CUDA fused activation kernel
- `scripts/flash_benchmark.py` — real ComfyUI workflow VRAM/RAM benchmark and OOM retries
- `scripts/flash_dispatcher.py` — multi-GPU ComfyUI worker-pool scheduler
- `docs/FLASH_RUNTIME.md` — runtime, AIMDO, benchmarking and Safetensors details
- `scripts/flash_cinema_prompt.py` — shared cinematic prompt compiler
- `scripts/check_dataset.py` — image/caption validation
- `scripts/train_sdxl_lora.sh` — configurable memory-conscious SDXL LoRA trainer
- `install_flash_omni_colab.ipynb` — persistent Google Drive model installer
- `train_colab.ipynb` — separate SDXL still-image LoRA trainer
- `workflows/README.md` — official ComfyUI workflow routes
- `MODEL_CARD.md` — intended use, limitations and release checklist

## Upstream references

- [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)
- [Singularity model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity)
- [Comfy-Org MiniMax H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3)
- [ComfyUI Wan 2.2 guide](https://docs.comfy.org/tutorials/video/wan/wan2_2)
- [Wan 2.2 TI2V-5B](https://huggingface.co/Comfy-Org/Wan_2.2)
- [ComfyUI startup flags](https://docs.comfy.org/development/core-concepts/command-line-arguments)
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
