# Comfy-Flash-Model

**Photorealistic • Cinematic • ComfyUI**

A reproducible SDXL LoRA training project for building a cinematic photorealism style adapter in `.safetensors` format and using it in ComfyUI.

> **Model status:** this repository contains the training pipeline, not trained model weights. A real `comfy-flash-cinematic-v1.safetensors` file is produced only after training on a rights-cleared image dataset. No random or mislabeled file is presented as a trained model.

## First release target

| Property | Target |
|---|---|
| Model | Comfy-Flash-Cinematic |
| Artifact | LoRA (`.safetensors`) |
| Base family | SDXL 1.0 |
| Visual direction | Photorealistic cinematic stills, natural material/skin detail, atmospheric lighting, controlled contrast, filmic color |
| Resolution | SDXL 1024px aspect-ratio buckets |
| Trigger | `flashcinematic` |
| Trainer | [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) |
| Runtime | Google Colab GPU or compatible local CUDA |

## What you need

1. A GPU runtime. VRAM and speed depend on the assigned GPU.
2. Hugging Face access to [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). Review and accept its terms, then use a read token if prompted.
3. **30–100 varied images** that you own or are licensed/authorized to use for training and distribution.
4. A matching `.txt` caption for each image. Describe the variable scene content (subject, activity, setting, composition, clothing, objects); do not repeatedly caption the cinematic look that the LoRA should learn.

### Google Drive dataset layout

```text
MyDrive/Comfy-Flash-Model/dataset/
  scene_0001.jpg
  scene_0001.txt
  scene_0002.png
  scene_0002.txt
  ...
```

Example caption (do not include the trigger token; the trainer prepends it):

```text
an older red sports car driving through a rain-soaked Tokyo street at night, low camera angle, reflections on the road
```

## Train in Google Colab

1. Open [train_colab.ipynb](./train_colab.ipynb) in Google Colab.
2. Choose **Runtime → Change runtime type → GPU**.
3. Put your image/caption pairs in `MyDrive/Comfy-Flash-Model/dataset/`.
4. Run all cells. The notebook mounts Drive, validates files, installs `sd-scripts`, checks SDXL base-model access, trains the LoRA, and saves the result under `MyDrive/Comfy-Flash-Model/output/`.
5. If `/content/ComfyUI/models/loras` exists in the runtime, the notebook also copies the result there.

Google controls Colab GPU assignment and session duration; uninterrupted training is not guaranteed.

## Install in ComfyUI

Copy `comfy-flash-cinematic-v1.safetensors` into `ComfyUI/models/loras/`. Refresh the LoRA list or restart ComfyUI, then connect the built-in **Load LoRA** node after the SDXL checkpoint loader.

Suggested starting values:
- Model strength: **0.65**
- CLIP strength: **0.0–0.5**. This recipe trains the UNet only, so CLIP strength generally has no learned CLIP weights to apply.

Example prompt:

```text
flashcinematic, photorealistic cinematic still, a lone traveler standing on a windswept coastal cliff at blue hour, wide anamorphic composition, distant storm front, subtle atmospheric haze, natural textures, realistic exposure
```

## Training baseline

- SDXL 1.0, 1024px buckets
- UNet-only LoRA, rank 32 / alpha 16
- Batch size 1, gradient checkpointing, latent and text-output caching
- AdamW8bit, SDPA attention, FP16 mixed precision
- 8 epochs, checkpoint every 2 epochs

These are starting settings, not a guarantee of best quality for every dataset/GPU. Compare checkpoints and inspect for overfitting before releasing weights.

## Local utilities

Validate images/captions: `python -m pip install Pillow`, then `python scripts/check_dataset.py /path/to/dataset --min-side 512`.

Install an existing trained file: `python scripts/install_to_comfyui.py /path/to/comfy-flash-cinematic-v1.safetensors --comfyui /path/to/ComfyUI`.

## Licensing and provenance

The base model has its own license and access terms; read the official model page. The code license does not override the base-model license or grant rights to any training images. Use only material you own, have permission to use, or that is appropriately licensed. A license for the final LoRA will be added only after dataset provenance and distribution rights are reviewed.

## References

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- [SDXL training documentation](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_SDXL-en.md)
- [Dataset configuration](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md)
- [ComfyUI Load LoRA](https://comfyui.dev/docs/guides/nodes/load-lora/)
