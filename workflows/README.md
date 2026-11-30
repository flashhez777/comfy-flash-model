# Flash Omni ComfyUI workflow routes

Use **Workflow → Browse Templates → Video** in a current ComfyUI build. This repository links to upstream native templates rather than vendoring node graphs that can become stale.

| Route | Native template | Install profile |
|---|---|---|
| MiniMax H3 Singularity reference-to-video | [H3 R2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json) | `h3-singularity-v2` |
| MiniMax H3 image-to-video | [H3 I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_i2v.json) | `h3-singularity-v2` |
| Wan 2.2 5B text/image-to-video | [Wan TI2V-5B](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_5B_ti2v.json) | `wan-ti2v-5b` |
| Wan 2.2 14B text-to-video | [Wan 14B T2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_t2v.json) | `wan-t2v-14b` |
| Wan 2.2 14B image-to-video | [Wan 14B I2V](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan2_2_14B_i2v.json) | `wan-i2v-14b` |

## NVIDIA compatibility and hardware selection

The hardware profiler supports GeForce RTX 20xx/Turing (CC 7.5), 30xx/Ampere (CC 8.6), 40xx/Ada (CC 8.9) and 50xx/Blackwell (CC 12.0), plus mixed cards with different VRAM sizes. It inspects PyTorch's compiled architecture list and excludes devices for which no native SASS or compatible PTX target is reported. See [the full NVIDIA RTX compatibility matrix](../docs/NVIDIA_RTX_COMPATIBILITY.md).


Run `python scripts/flash_hardware.py --profile <profile>` before choosing a route. The probe inspects CPU/RAM and supported GPU backends, estimates launch flags and warns about known large-model boundaries. It does not claim that a route will fit based on the checkpoint's disk size.

Wan 2.2 TI2V-5B is the first route to test on an 8–12 GB GPU. Use native offloading, batch 1, moderate resolution and conservative frame counts. H3 and Wan 14B should be treated as large-model routes; system RAM matters when weights are offloaded. Avoid keeping multiple engines resident at once.

## H3 note

Singularity is an H3 Ref2VA fine-tune. Select it in the H3 Ref2VA workflow. The H3 FL2VA workflow requires a corresponding FL2VA checkpoint; Ref2VA cannot be used as if it were FL2VA.

## Wan note

Wan 2.2 TI2V-5B is the lighter single-model route. The 14B T2V and I2V workflows use their own matched high-noise/low-noise expert pair and the corresponding VAE/text-encoder assets.

## Model boundary

Do not connect H3 latents directly to Wan samplers or apply an SDXL LoRA to either video engine. Route between engines through decoded frames, images, references, prompt/shot metadata and ordinary media outputs.


For measured runtime, OOM recovery and heterogeneous GPU worker placement, see [Flash Runtime](../docs/FLASH_RUNTIME.md).
