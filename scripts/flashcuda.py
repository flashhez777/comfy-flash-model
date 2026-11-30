#!/usr/bin/env python3
"""FlashCUDA: build and benchmark an optional fused CUDA SiLU-gate operation.

This kernel laboratory is opt-in. It never patches ComfyUI or silently replaces
model operations; a model/node must explicitly integrate the extension.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    from scripts.flash_hardware import detect_hardware
except ImportError:
    from flash_hardware import detect_hardware

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kernels" / "flashcuda"
SOURCE_FILES = [KERNEL_DIR / "silu_mul.cpp", KERNEL_DIR / "silu_mul.cu"]


def version_tuple(text: str | None) -> tuple[int, ...] | None:
    matches = re.findall(r"(?<![A-Za-z])v?(\d+(?:\.\d+)+)", str(text or ""), flags=re.IGNORECASE)
    if not matches:
        return None
    # nvcc prints both "release 12.8" and "V12.8.93"; retain the most
    # detailed token so the full compiler build version is available.
    selected = max(matches, key=lambda value: (len(value.split(".")), len(value)))
    return tuple(int(part) for part in selected.split("."))


def nvcc_version(nvcc_path: str | None = None) -> tuple[tuple[int, ...] | None, str | None]:
    executable = nvcc_path or shutil.which("nvcc")
    if not executable:
        return None, None
    try:
        result = subprocess.run(
            [executable, "--version"], check=False, capture_output=True, text=True, timeout=8
        )
        match = re.search(r"release\s+(\d+(?:\.\d+)+)", result.stdout + result.stderr)
        return (version_tuple(match.group(1)) if match else None), executable
    except (OSError, subprocess.SubprocessError):
        return None, executable


def architecture_string(
    devices: list[dict[str, Any]],
    selected_index: int,
    all_detected: bool,
) -> str:
    selected = devices if all_detected else [
        device for device in devices if int(device.get("index", -1)) == selected_index
    ]
    values = {
        str(device.get("compute_capability"))
        for device in selected
        if device.get("compute_capability")
    }
    if not values:
        raise RuntimeError("No CUDA compute capability was detected for the selected GPU(s).")
    return ";".join(sorted(values, key=lambda value: tuple(int(x) for x in value.split("."))))


def validate_toolchain(
    capability: str,
    torch_cuda: str | None,
    nvcc: tuple[int, ...] | None,
) -> list[str]:
    warnings: list[str] = []
    try:
        target = tuple(int(part) for part in capability.split(".", 1))
    except (ValueError, TypeError):
        return ["Unknown compute capability; compile support cannot be pre-validated."]
    runtime = version_tuple(torch_cuda)

    if target >= (12, 0):
        if runtime is None or runtime < (12, 8):
            raise RuntimeError("Blackwell compilation requires a PyTorch CUDA runtime based on CUDA 12.8 or newer.")
        if nvcc is None or nvcc < (12, 8):
            raise RuntimeError(
                "Blackwell compilation requires CUDA Toolkit/nvcc 12.8 or newer. "
                "A PyTorch CUDA runtime is not itself a CUDA compiler."
            )
    elif target == (8, 9) and nvcc is not None and nvcc < (11, 8):
        raise RuntimeError("Ada SM 8.9 requires CUDA Toolkit 11.8 or newer.")
    elif target in {(8, 0), (8, 6)} and nvcc is not None and nvcc < (11, 1):
        raise RuntimeError("Ampere compilation requires a CUDA Toolkit that supports the target SM.")
    elif target == (7, 5) and nvcc is not None and nvcc < (10, 0):
        raise RuntimeError("Turing SM 7.5 compilation requires CUDA Toolkit 10.0 or newer.")

    if nvcc is None:
        warnings.append("nvcc was not found. Install the matching CUDA Toolkit to compile custom kernels.")
    if runtime and nvcc and runtime[0] != nvcc[0]:
        warnings.append(
            f"PyTorch CUDA runtime ({torch_cuda}) and nvcc ({'.'.join(map(str, nvcc))}) have different major versions."
        )
    return warnings


def load_extension(
    device_index: int = 0,
    all_detected_architectures: bool = False,
    verbose: bool = False,
):
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, load
    except Exception as exc:
        raise RuntimeError("A CUDA-enabled PyTorch build and C++ extension tools are required.") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false.")
    if not 0 <= device_index < torch.cuda.device_count():
        raise ValueError(f"GPU index {device_index} is unavailable.")
    snapshot = detect_hardware()
    cuda_devices = [
        device for device in snapshot.get("gpus", [])
        if device.get("backend") == "cuda"
        and device.get("pytorch_arch_support") != "not-listed"
    ]
    if not cuda_devices:
        raise RuntimeError("No compatible NVIDIA CUDA device was detected.")

    nvcc, nvcc_path = nvcc_version()
    if not nvcc_path and CUDA_HOME:
        candidate = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        if candidate.is_file():
            nvcc, nvcc_path = nvcc_version(str(candidate))

    selected = next(
        (device for device in cuda_devices if int(device.get("index", -1)) == device_index),
        None,
    )
    if selected is None:
        raise RuntimeError(f"GPU {device_index} is not present in the compatible CUDA inventory.")

    targets = cuda_devices if all_detected_architectures else [selected]
    warnings: list[str] = []
    for device in targets:
        warnings.extend(validate_toolchain(
            str(device.get("compute_capability") or ""),
            str(torch.version.cuda) if torch.version.cuda else None,
            nvcc,
        ))

    arch_list = architecture_string(cuda_devices, device_index, all_detected_architectures)
    build_hash = hashlib.sha256(arch_list.encode("ascii")).hexdigest()[:10]
    module_name = f"flashcuda_silu_mul_{build_hash}"
    build_dir = Path(os.environ.get(
        "FLASHCUDA_BUILD_DIR",
        str(Path.home() / ".cache" / "flashcuda" / module_name),
    )).expanduser()
    build_dir.mkdir(parents=True, exist_ok=True)

    old_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
    try:
        module = load(
            name=module_name,
            sources=[str(path) for path in SOURCE_FILES],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            with_cuda=True,
            verbose=verbose,
        )
    finally:
        if old_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old_arch_list

    return module, {
        "module_name": module_name,
        "build_directory": str(build_dir),
        "architecture_list": arch_list,
        "selected_gpu": selected,
        "nvcc_path": nvcc_path,
        "nvcc_version": ".".join(map(str, nvcc)) if nvcc else None,
        "pytorch_cuda_runtime": str(torch.version.cuda),
        "warnings": warnings,
    }


def benchmark_silu_mul(
    module: Any,
    device_index: int,
    elements: int,
    dtype_name: str,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if elements < 1 or warmup < 0 or iterations < 1:
        raise ValueError("elements/iterations must be positive and warmup cannot be negative.")
    torch.cuda.set_device(device_index)
    dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[dtype_name]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported by the active CUDA device/runtime.")

    x = torch.randn((elements,), device=f"cuda:{device_index}", dtype=dtype)
    gate = torch.randn_like(x)
    reference = F.silu(x) * gate
    result = module.silu_mul(x, gate)
    torch.cuda.synchronize(device_index)
    close = bool(torch.allclose(result, reference, rtol=2e-2, atol=2e-2))
    max_error = float((result.float() - reference.float()).abs().max().item())
    if not close:
        raise RuntimeError(f"Numerical validation failed; max absolute error {max_error}.")

    def measure(function):
        for _ in range(warmup):
            output = function()
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        started = time.perf_counter()
        for _ in range(iterations):
            output = function()
        torch.cuda.synchronize(device_index)
        elapsed = (time.perf_counter() - started) * 1000.0 / iterations
        peak = int(torch.cuda.max_memory_allocated(device_index))
        return round(elapsed, 4), peak

    baseline_latency, baseline_peak = measure(lambda: F.silu(x) * gate)
    flash_latency, flash_peak = measure(lambda: module.silu_mul(x, gate))
    del reference, result
    torch.cuda.empty_cache()
    return {
        "kind": "flashcuda-silu-mul-kernel-benchmark",
        "device_index": device_index,
        "dtype": dtype_name,
        "elements": elements,
        "warmup": warmup,
        "iterations": iterations,
        "numerically_close": close,
        "max_abs_error": max_error,
        "torch_silu_mul_latency_ms": baseline_latency,
        "flashcuda_latency_ms": flash_latency,
        "speedup_vs_torch": round(baseline_latency / flash_latency, 4) if flash_latency > 0 else None,
        "torch_peak_allocated_bytes": baseline_peak,
        "flashcuda_peak_allocated_bytes": flash_peak,
        "note": "One fused activation primitive; this is not a full diffusion model speedup measurement.",
    }


def export_kernel_profile(report: dict[str, Any], destination: Path) -> Path:
    try:
        import torch
        from safetensors.torch import save_file
    except Exception as exc:
        raise RuntimeError("Safetensors export requires torch and safetensors.") from exc
    tensors = {
        "benchmark/" + key: torch.tensor([float(value)], dtype=torch.float64)
        for key, value in report.items()
        if isinstance(value, (int, float)) and value is not None
    }
    metadata = {
        "artifact_kind": "flashcuda-kernel-benchmark-profile",
        "not_model_weights": "true",
        "description": "Measured CUDA kernel metrics; contains no executable kernel or trained model weights.",
        "device_index": str(report.get("device_index", "unknown")),
        "dtype": str(report.get("dtype", "unknown")),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(destination), metadata=metadata)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--all-detected-architectures", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--elements", type=int, default=1_048_576)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("flashcuda-kernel-benchmark.json"))
    parser.add_argument("--export-safetensors", type=Path, default=None)
    args = parser.parse_args()
    try:
        module, build_report = load_extension(
            args.device_index,
            all_detected_architectures=args.all_detected_architectures,
            verbose=args.verbose,
        )
        report: dict[str, Any] = {"build": build_report, "kernel": "silu_mul"}
        print("FlashCUDA extension compiled.")
        print("Target architectures: " + build_report["architecture_list"])
        for warning in build_report["warnings"]:
            print("WARNING: " + warning)
        if not args.no_benchmark:
            metrics = benchmark_silu_mul(
                module, args.device_index, args.elements, args.dtype, args.warmup, args.iterations
            )
            report["benchmark"] = metrics
            print(json.dumps(metrics, indent=2))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Build/benchmark report: {args.output}")
        if args.export_safetensors:
            if "benchmark" not in report:
                raise RuntimeError("Safetensors profile export requires a completed kernel benchmark.")
            print("Safetensors benchmark profile: " + str(export_kernel_profile(report["benchmark"], args.export_safetensors)))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
