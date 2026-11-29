# Comfy-Flash-Model → COMFY-FLASH OMNI

**Photorealistic • Cinematic • Image • Video • Native Audio • ComfyUI**

Flash is evolving from an SDXL style-LoRA project into a unified ComfyUI generation stack routing across MiniMax H3 Singularity, Wan 2.2, and the original Flash Cinematic still-image branch.

> **This is a multi-engine system, not a merged checkpoint.** H3/Singularity, Wan and SDXL have different architectures. Their weights stay separate; Flash unifies them through compatible ComfyUI workflows, prompt/shot planning, model routing and post-processing.

## Flash Omni model stack

| Engine | Role |
|---|---|
| MiniMax H3 Singularity Ref2VA V2 | Flagship reference-driven multimodal video branch |
| MiniMax H3 components | Qwen3-VL text encoder and H3 audio/video VAEs |
| Wan 2.2 TI2V-5B | Lighter single-model text/image-to-video branch |
| Wan 2.2 14B | Optional paired high-noise/low-noise T2V or I2V experts |
| Flash Cinematic SDXL LoRA | Still images, keyframes, posters and concept frames |
| Flash Cinema Prompt Compiler | Shared camera, lighting, composition, motion and negative constraints |

Singularity is already a community fine-tune of **MiniMax H3 Ref2VA**, not an independent architecture to merge into H3 again. V2 pruned INT8 is preferred; V1.3 pruned INT8 remains available as a fallback.

See [docs/FLASH_OMNI_ARCHITECTURE.md](docs/FLASH_OMNI_ARCHITECTURE.md) for the architecture and model boundaries.

## Install upstream model assets

Google Colab: open [install_flash_omni_colab.ipynb](install_flash_omni_colab.ipynb). It mounts Drive, previews a selected install profile and saves model files in a persistent model store.

Local ComfyUI:

```bash
python -m pip install --upgrade huggingface_hub

# Flagship MiniMax H3 Singularity V2 Ref2VA branch
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile h3-singularity-v2

# V1.3 fallback
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile h3-singularity-v1.3

# Lighter Wan 2.2 hybrid route
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-ti2v-5b

# Optional specialist routes
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-t2v-14b
python scripts/install_flash_omni_models.py --comfyui /path/to/ComfyUI --profile wan-i2v-14b
```

Add `--dry-run` to preview a profile without downloading weights. Set `HF_TOKEN` in the environment when authentication is required. Review each upstream model card and accept applicable terms before downloading. H3 Singularity plus its text encoder and two VAEs requires substantial disk space; check free space first.

The installer writes model files into `models/diffusion_models`, `models/text_encoders` and `models/vae`, then records installed paths and SHA-256 values in `models/.comfy-flash-omni-manifest.json`.

## Native ComfyUI workflows

Use **Workflow → Browse Templates → Video** in a recent ComfyUI version:

- [MiniMax H3 Ref2VA](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json)
- [MiniMax H3 I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_i2v.json)
- [Wan 2.2 TI2V-5B](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json)
- [Wan 2.2 14B T2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_t2v.json)
- [Wan 2.2 14B I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_i2v.json)

Workflow compatibility notes are in [workflows/README.md](workflows/README.md). Singularity Ref2VA is not an FL2VA checkpoint; use the matching Ref2VA graph.

## Flash Cinema Prompt Compiler

```bash
python scripts/flash_cinema_prompt.py --engine h3 \
  --scene "a lone traveler crossing a rain-soaked Tokyo street at night" \
  --camera "low tracking shot, 35mm anamorphic lens, slow dolly forward" \
  --lighting "cyan shop spill, warm practical signs, wet pavement reflections" \
  --motion "measured walking pace, rain moving through foreground"
```

Targets: `h3`, `wan`, `sdxl`. It builds a consistent prompt brief; it does not merge or load model tensors.

## Flash Cinematic still-image training

The original [train_colab.ipynb](train_colab.ipynb) remains the separate SDXL still-image LoRA training track. It trains the `flashcinematic` trigger style on a rights-cleared 30–100 image/caption dataset. The resulting SDXL LoRA is **not** automatically compatible with H3 or Wan. To transfer the Flash identity to either video architecture, train and validate an architecture-specific adapter.

## Validation

```bash
python -m pip install Pillow huggingface_hub
python -m unittest discover -s tests -v
python scripts/check_dataset.py /path/to/dataset --min-side 512
```

## Model and dataset licensing

Check the exact upstream terms for MiniMax H3, the Singularity fine-tune, Wan 2.2, and SDXL before commercial use or redistribution. This repository's code license does not override upstream model licenses or grant rights to any training images.

## Repository map

- `docs/FLASH_OMNI_ARCHITECTURE.md` — architecture and training strategy
- `configs/flash_omni_models.json` — model assets and install profiles
- `scripts/install_flash_omni_models.py` — H3/Wan asset installer
- `scripts/flash_cinema_prompt.py` — shared cinematic prompt builder
- `install_flash_omni_colab.ipynb` — persistent Google Drive installer
- `workflows/README.md` — official ComfyUI workflow routes
- `train_colab.ipynb` — separate SDXL image LoRA trainer
- `MODEL_CARD.md` — project status and release checklist

## Upstream references

- [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)
- [Singularity model card](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity)
- [Comfy-Org MiniMax H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3)
- [ComfyUI Wan 2.2 guide](https://docs.comfy.org/tutorials/video/wan/wan2_2)
- [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
