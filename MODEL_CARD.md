# Comfy-Flash-Cinematic — Model Card

## Status
**Pre-training / recipe release.** There is no trained weight file in this repository yet.

## Intended use
A general-purpose cinematic-photorealism style LoRA for SDXL-based image generation in ComfyUI. The target style is naturalistic photographic rendering with cinematic lighting, atmospheric depth, controlled contrast, realistic material response, and film-inspired color grading.

## Base model
`stabilityai/stable-diffusion-xl-base-1.0`, subject to its model card, license, and access terms.

## Trigger
`flashcinematic`

## Training data
Not yet supplied or trained. The training operator must use a rights-cleared, diverse dataset and keep a provenance record. Recommended initial size: 30–100 carefully curated image/caption pairs. Do not release weights until dataset permissions and provenance have been reviewed.

## Training method
SDXL UNet-only LoRA using `kohya-ss/sd-scripts`. See `train_colab.ipynb` for the training configuration and generated manifest.

## Evaluation plan
Before release, generate a fixed prompt suite with and without the LoRA and compare:
- skin and face texture without excessive sharpening or waxiness;
- hands, eyes, hair, and fine structures;
- highlights, shadow detail, and mixed-light scenes;
- day/night, interior/exterior, portrait/wide shots;
- subject and composition controllability;
- style leakage when the trigger token is absent;
- overfitting, repetitive compositions, and artifacts.

Publish sample images, exact prompts/settings, base checkpoint, training commit, dataset summary, and SHA-256 with the release.

## Limitations
The LoRA is not a standalone checkpoint. It must be loaded with a compatible SDXL base checkpoint. Results vary with base checkpoint, sampler, steps, CFG, prompt, and LoRA strength. Training quality cannot be assessed until a real dataset has been trained and evaluated.

## Release checklist
- [ ] Training dataset provenance and permissions documented
- [ ] Training completed without errors
- [ ] Several epoch checkpoints compared
- [ ] Fixed prompt suite evaluated with/without LoRA
- [ ] No major overfitting or destructive artifacts
- [ ] Weight metadata and SHA-256 recorded
- [ ] Model license/distribution rights reviewed
- [ ] `.safetensors` attached to a versioned GitHub Release
