# Flash Runtime: measured execution, AIMDO, CUDA kernels and GPU worker pool

## Components

| Tool | Responsibility |
|---|---|
| scripts/flashpytorch.py | PyTorch/CUDA/AIMDO inspection, safe TF32 defaults, per-shape SDPA and optional FlashAttention benchmarks, optional torch.compile measurements |
| scripts/flashcuda.py | Compiles and tests the FlashCUDA fused SiLU-gate operation for detected NVIDIA compute capabilities |
| scripts/flash_benchmark.py | Runs a real ComfyUI API workflow, samples device VRAM and host RAM, records model filenames, retries safe OOM reductions |
| scripts/flash_dispatcher.py | Routes whole workflows across independent ComfyUI processes pinned to different GPUs |
| kernels/flashcuda/ | C++/CUDA kernel source; compiled extension outputs stay in the local PyTorch extension cache |

## AIMDO integration

The intended allocator is ComfyUI's native comfy-aimdo integration (AI Model Dynamic Offloader). FlashPyTorch reports package and runtime compatibility but does not install a second allocator, replace PyTorch's caching allocator, or call the experimental AIMDO allocator-plugin API. ComfyUI owns allocator initialization, VBAR lifecycle, model patching and offload scheduling.

The upstream AIMDO project currently documents PyTorch 2.8+, CUDA 12.8+ or ROCm 7+, and supported Windows/Linux configurations. Treat the runtime check as advisory; the installed ComfyUI version controls whether AIMDO is enabled for its platform and backend. Keep ComfyUI current and inspect its own startup log. Do not copy AIMDO's internal allocator hooks into Flash code.

## FlashPyTorch

Inspect:

~~~bash
python scripts/flashpytorch.py info
python scripts/flashpytorch.py info --json
~~~

Benchmark attention kernels on a real CUDA GPU:

~~~bash
python scripts/flashpytorch.py benchmark-attention \
  --device-index 0 \
  --sequence-lengths 256 512 1024 2048 \
  --warmup 3 --iterations 10 \
  --output reports/rtx-attention.json \
  --export-safetensors reports/rtx-attention.profile.safetensors
~~~

The benchmark tests PyTorch SDPA automatic dispatch and eligible forced backends, then tests optional FlashAttention implementations only when their packages import and the architecture is in the documented support family. On Blackwell it can test FlashAttention-4/CuTe if installed. FlashAttention-3 is Hopper-focused; it is not the Blackwell route. A backend is recommended per measured shape only if it runs and matches the automatic reference numerically.

The compile-mode option is opt-in. It measures the compile and warm path for the synthetic SDPA function. It does not compile an entire H3/Wan transformer automatically. The safe-defaults option only enables TF32 on Ampere/Ada/Blackwell-class CUDA devices and leaves SDPA automatic. cuDNN benchmark is opt-in for stable repeated shapes.

References:
- [PyTorch SDPA and backend selection](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- [PyTorch compile profiling](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html)
- [FlashAttention project and architecture-specific implementations](https://github.com/Dao-AILab/flash-attention)

## FlashCUDA custom operation

The first custom kernel is a fused SiLU(input) * gate primitive, a common gated-MLP building block. It is built against the active PyTorch C++ ABI and local CUDA Toolkit and validated against PyTorch's eager result.

Build and benchmark for the active card:

~~~bash
python scripts/flashcuda.py --device-index 0 --dtype fp16
~~~

Build one extension containing all detected compatible NVIDIA architectures:

~~~bash
python scripts/flashcuda.py --device-index 0 --all-detected-architectures --dtype bf16
~~~

Build output lives in the local PyTorch extension cache. It is not committed to Git. Blackwell (SM 12.0) requires a PyTorch CUDA runtime and nvcc based on CUDA 12.8 or newer. An all-generation binary may fail if the installed toolkit has dropped or does not recognize one of the selected targets; in that case build separate architecture-specific extensions with a matching toolchain.

This custom kernel is a tested building block, not a blanket replacement for ComfyUI's transformer MLP, convolution, attention, quantization or VAE operators. An operator must explicitly call it before a model can benefit. The benchmark reports the primitive's speedup and numerical error; it makes no full-model speedup claim.

## Actual ComfyUI model/workflow VRAM benchmark

Export a workflow as an API prompt JSON (not the UI workflow JSON), then run one route at a time:

~~~bash
python scripts/flash_benchmark.py \
  --server http://127.0.0.1:8188 \
  --workflow workflows/api/wan-ti2v-5b.json \
  --model-label "Wan 2.2 TI2V-5B" \
  --runs 3 \
  --output reports/wan-ti2v-5b.json
~~~

The runner submits the real workflow, polls ComfyUI history, samples nvidia-smi VRAM/utilization/temperature and system RAM, and records the model filenames found in the graph. Use a single-model graph to isolate one model's workflow peak. nvidia-smi data is device-wide and includes other processes; it is not a tensor-level allocation attribution or a model-only measurement. ComfyUI's own /system_stats before and after the run is also preserved.

### OOM recovery sequence

Only after a failed ComfyUI prompt contains a recognized OOM error, the runner retries using existing graph inputs in this order:

1. Set an existing batch_size greater than 1 to 1.
2. Scale paired width/height inputs to 75%, rounded down to multiples of 64.
3. Reduce existing num_frames, frame_count or video_frames inputs. For num_frames values in Wan's 4n+1 format, keep that format.
4. Reduce existing tile_size or vae_tile_size.

Each change is reported in the JSON record. It does not change model weights, precision, seeds, sampler steps or arbitrary custom-node fields. If the workflow lacks a recognized safe field, recovery stops rather than guessing. Successful retries do not prove that the original settings fit.

PyTorch memory snapshots can be useful for deeper analysis, but snapshots only see allocations tracked by PyTorch's allocator; CUDA allocations from third-party libraries may be invisible. See [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html).

## Mixed-GPU workload placement

ComfyUI MultiGPU CFG Split currently documents homogeneous Ampere-or-newer GPU setups. It is not a universal heterogeneous 20/30/40/50 model-sharding layer. For mixed GPUs or different VRAM sizes, use one ComfyUI process per physical card and route whole jobs to the process with enough free memory.

1. Generate launch commands:

   ~~~bash
   python scripts/flash_dispatcher.py plan-launch --comfyui /path/to/ComfyUI
   ~~~

2. Start each printed command in a separate terminal/process. The commands pin each process to one cuda-device and use separate ports.
3. Copy configs/flash_gpu_pool.example.json to configs/flash_gpu_pool.json and edit the URLs/device indices for the actual servers.
4. Check live capacity:

   ~~~bash
   python scripts/flash_dispatcher.py status --pool configs/flash_gpu_pool.json
   ~~~

5. Dispatch a workflow:

   ~~~bash
   python scripts/flash_dispatcher.py dispatch \
     --pool configs/flash_gpu_pool.json \
     --workflow workflows/api/wan-ti2v-5b.json \
     --min-free-vram-gib 8 \
     --wait
   ~~~

This schedules separate workflow jobs on different physical GPUs. It does not split a single model's weights between unlike GPUs. ComfyUI's Select Model Device node can place an individual diffusion model on a chosen device when the workflow and installed ComfyUI version support it; use that for deliberate same-process stage placement. Benchmark the full graph after changing placements.

References:
- [ComfyUI MultiGPU CFG Split](https://github.com/Comfy-Org/docs/blob/main/built-in-nodes/MultiGPU_WorkUnits.mdx)
- [ComfyUI Select Model Device](https://github.com/Comfy-Org/docs/blob/main/built-in-nodes/SelectModelDevice.mdx)

## Safetensors and trained weights

Safetensors stores tensor data and metadata. It does not store executable Python functions, CUDA kernels, compiled C++ extensions or PyTorch Inductor code. The optional profile.safetensors files created by FlashPyTorch/FlashCUDA contain measured numeric tuning data and are explicitly marked not_model_weights=true.

Actual trained model weights remain separate Safetensors artifacts. The repository's SDXL LoRA training notebook already produces comfy-flash-cinematic-v1.safetensors after a real training run on an authorized dataset. FlashCUDA's compiled extension is a local shared library produced by PyTorch's C++ extension build system; its source remains in kernels/flashcuda/. No fake or randomly initialized model checkpoint is generated by the profiling tools.

References:
- [Safetensors format and API](https://huggingface.co/docs/safetensors/index)
- [PyTorch C++ extension documentation](https://docs.pytorch.org/docs/stable/cpp_extension.html)

## What is and is not automatic

Automatic: device selection for a dispatcher job, per-workflow memory sampling, OOM classification, safe retries for recognized node inputs, and precision/kernel recommendations based on hardware and successful measurements.

Explicit/opt-in: compiling a custom CUDA extension, benchmarking attention, running torch.compile, applying TF32 settings, exporting Safetensors benchmark profiles, and launching multiple ComfyUI worker processes.

Not claimed: universal kernel speedups, automatic model tensor sharding across heterogeneous cards, automatic conversion to FP8/NVFP4, automatic training of H3/Wan weights, or executable CUDA code embedded in a Safetensors file.
