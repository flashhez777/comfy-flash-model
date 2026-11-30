# NVIDIA GeForce RTX 20 / 30 / 40 / 50 Compatibility

## Scope

Flash Omni's hardware planner supports mixed RTX generations and different VRAM capacities by inspecting each device at runtime. It does not rely on product names alone, assume identical GPUs, or combine physical VRAM sizes to predict whether one model fits.

## Generation mapping

| GeForce family | NVIDIA architecture | Compute capability | Flash planner precision guidance |
|---|---|---:|---|
| RTX 20xx | Turing | 7.5 | FP16 baseline; do not assume native BF16 or FP8 tensor-core paths |
| RTX 30xx | Ampere | 8.6 | FP16 and native BF16-class paths; FP8 is not enabled by this profile |
| RTX 40xx | Ada Lovelace | 8.9 | FP16/BF16; FP8 weight formats may be available |
| RTX 50xx | Blackwell | 12.0 | FP16/BF16; FP8 weight formats may be available; requires a Blackwell-capable PyTorch/CUDA build |

The NVIDIA CUDA GPU table lists compute capability for GeForce RTX 2060–2080 Ti as 7.5, RTX 3050–3090 as 8.6, RTX 4050–4090 as 8.9, and RTX 5050–5090 as 12.0. Detection is based on actual device compute capability first. Model-name parsing is a fallback and does not misclassify workstation products such as RTX 5000 Ada as GeForce 50-series.

Sources:
- [NVIDIA CUDA GPU compute capability](https://developer.nvidia.com/cuda/gpus)
- [NVIDIA GeForce generation comparison](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/)

## PyTorch and CUDA compatibility

A GPU's presence in nvidia-smi does not prove that the installed PyTorch wheel contains compatible kernels. The profiler records the PyTorch version, CUDA runtime version and torch.cuda.get_arch_list() output, then classifies each visible CUDA card as:

- **native-sass:** the build reports an exact sm_XX target for that GPU.
- **binary-compatible-sass:** the build reports an sm_XX cubin from the same compute-capability major version with an equal or lower minor version, which NVIDIA documents as binary-compatible for desktop GPUs.
- **ptx-jit:** the build reports a compatible compute_XX PTX target that can be JIT-compiled for that GPU.
- **not-listed:** no exact SASS or compatible PTX target is reported; the planner excludes that device from generated ComfyUI CUDA visibility flags.
- **unknown:** PyTorch is unavailable or the build does not report an architecture list. Do not treat unknown as verified compatibility.

Blackwell support first appeared in PyTorch 2.7 with CUDA 12.8. Current PyTorch release wheels evolve; use the supported wheel matrix for the installed PyTorch release and verify the actual architecture list instead of pinning every system to one CUDA version. Older 20-series devices can require a different CUDA wheel matrix from Blackwell systems, so mixed 20/50 machines should be checked against every detected architecture before launch.

References:
- [PyTorch 2.7: initial Blackwell and CUDA 12.8 support](https://pytorch.org/blog/pytorch-2-7/)
- [PyTorch release and CUDA architecture matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
- [PyTorch previous-version installation matrix](https://pytorch.org/get-started/previous-versions/)

Do not blindly install a CUDA wheel, xFormers, Triton or attention extension based only on the RTX series label. Match the PyTorch build, CUDA runtime, NVIDIA driver, Python version, ComfyUI version and every compiled custom extension.

## VRAM combinations and multi-GPU behavior

The planner handles different capacities independently: 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48 GiB and other capacities are mapped into runtime tiers. It reads actual reported capacity and current free VRAM; it does not hardcode a model list per RTX SKU.

For a machine with multiple cards:
1. Each GPU is inventoried separately, including generation, compute capability, total VRAM, currently free VRAM and PyTorch architecture compatibility.
2. The default primary card is selected using current free VRAM, total VRAM and compute capability. The user can override it with --primary-device N.
3. The planner reports aggregate physical VRAM as **information only**. It is never added to primary capacity or used to claim that a single model fits.
4. ComfyUI is launched with compatible CUDA devices visible. The chosen default device is explicitly selected for multi-GPU or mixed-device systems.
5. Secondary GPUs can be used by workflows or custom nodes that explicitly place work on them. Making devices visible does not automatically shard one model or pool VRAM.

This logic supports combinations such as 1×RTX 2060 + 1×RTX 5090, 2×RTX 3060 with different memory sizes, 3090 + 4090, or any four-generation mixture—provided the installed PyTorch build supports each device and the selected workflow supports its placement strategy.

## ComfyUI memory behavior

Current ComfyUI enables dynamic VRAM on supported NVIDIA systems and async weight offloading by default. --lowvram has no effect when dynamic VRAM is enabled. Flash therefore does not force the legacy --lowvram flag. For a low-capacity or currently pressured primary GPU it suggests --cpu-vae --cache-none; otherwise it preserves current ComfyUI defaults.

ComfyUI documents:
- --cuda-device with comma-separated IDs or all
- --default-device to choose the default device while keeping others visible
- --cpu-vae to move VAE execution to CPU
- --cache-none to reduce RAM/VRAM use at the expense of recomputation
- --reserve-vram and --vram-headroom for explicit memory headroom

References:
- [ComfyUI startup flags](https://docs.comfy.org/development/comfyui-server/startup-flags)
- [ComfyUI CLI implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/cli_args.py)

The profiler intentionally does not force --highvram, --gpu-only, FP8, BF16, --disable-dynamic-vram or a custom attention backend. Those choices can change model compatibility, numerical behavior or peak memory and should be made from measured results for a particular workflow.

## Model-route guidance

| Profile | General suitability |
|---|---|
| Wan 2.2 TI2V-5B | First route to test on lower-VRAM cards; ComfyUI documents native offloading down to 8 GiB VRAM. |
| Wan 2.2 14B T2V/I2V | High-memory route with matched high/low-noise experts; no fixed VRAM promise is made. |
| H3 Singularity Ref2VA | Large route; the diffusion checkpoint's on-disk size is not its peak VRAM requirement. Use native H3 offloading and measure RAM/VRAM. |
| Flash Cinematic SDXL LoRA | Separate training path with hardware-sensitive resolution, rank and precision settings. |

Every GPU generation has multiple SKUs and VRAM capacities. The profiler reports a measured device profile, not a marketing-series guarantee. Actual fit and speed depend on resolution, frame count, batch size, precision, model revision, ComfyUI runtime, other GPU consumers, host RAM bandwidth and storage.


## Flash runtime backend testing

The runtime tools benchmark PyTorch SDPA automatic dispatch and eligible attention backends for each tested sequence length. Optional package paths are feature-detected and tested, not forced globally.

- RTX 20/Turing: conservative FP16; use measured PyTorch SDPA options. Do not assume mainstream FlashAttention-2 support on this generation.
- RTX 30/Ampere and RTX 40/Ada: test PyTorch SDPA and installed FlashAttention-2 where eligible; BF16 is available when supported by the runtime.
- RTX 50/Blackwell: use a PyTorch wheel and CUDA runtime that recognize SM 12.0; test PyTorch SDPA and installed FlashAttention-4/CuTe. FlashAttention-3 is a Hopper path, not a generic Blackwell implementation.
- Optional FP8 model weights are selected by model loader and quantization format, not by merely detecting Blackwell. The runtime never converts model weights to FP8 automatically.

FlashCUDA compiles the project's optional fused SiLU-gate source against the local PyTorch/CUDA toolchain. It validates one primitive and can compile a multi-architecture binary when the installed CUDA Toolkit supports every requested target. A mixed old/new GPU host may need separate extension builds if the installed toolkit cannot emit all architecture targets.
