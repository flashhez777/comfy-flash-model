#!/usr/bin/env python3
"""FlashPyTorch: conservative accelerator tuning and per-shape attention benchmarks."""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from scripts.flash_hardware import detect_hardware
except ImportError:
    from flash_hardware import detect_hardware


def version_tuple(value: str | None) -> tuple[int, ...] | None:
    match = re.match(r"\s*(\d+(?:\.\d+)*)", str(value or ""))
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def inspect_aimdo(torch_info: dict[str, Any], backend: str) -> dict[str, Any]:
    """Inspect ComfyUI AIMDO support. Never replaces the host allocator."""
    try:
        version = importlib.metadata.version("comfy-aimdo")
        installed = True
        lookup_error = None
    except importlib.metadata.PackageNotFoundError:
        version, installed, lookup_error = None, False, None
    except Exception as exc:
        version, installed, lookup_error = None, False, type(exc).__name__

    torch_version = version_tuple(torch_info.get("pytorch_version"))
    cuda_version = version_tuple(torch_info.get("cuda_runtime_version"))
    rocm_version = version_tuple(torch_info.get("rocm_runtime_version"))
    torch_ok = torch_version is not None and torch_version >= (2, 8)
    if backend == "cuda":
        runtime_ok = cuda_version is not None and cuda_version >= (12, 8)
        runtime_requirement = "CUDA 12.8+"
    elif backend == "rocm":
        runtime_ok = rocm_version is not None and rocm_version >= (7, 0)
        runtime_requirement = "ROCm 7+"
    else:
        runtime_ok = False
        runtime_requirement = "supported NVIDIA CUDA or AMD ROCm"
    return {
        "package": "comfy-aimdo",
        "installed": installed,
        "version": version,
        "torch_version_ok": torch_ok,
        "runtime_ok": runtime_ok,
        "runtime_requirement": runtime_requirement,
        "compatible_runtime_detected": bool(installed and torch_ok and runtime_ok),
        "lookup_error": lookup_error,
        "integration": (
            "Use the allocator initialized by ComfyUI. Flash does not install a second allocator, "
            "replace PyTorch's allocator, or call AIMDO's experimental allocator-plugin API."
        ),
    }


def precision_recommendation(device: dict[str, Any]) -> dict[str, Any]:
    architecture = str(device.get("nvidia_architecture") or "")
    capability = str(device.get("compute_capability") or "")
    if architecture == "Turing" or capability.startswith("7."):
        return {
            "preferred_inference_dtype": "float16",
            "fallback_dtype": "float32",
            "bf16": False,
            "fp8": False,
            "reason": "Turing is the conservative FP16 baseline.",
        }
    if architecture in {"Ampere", "Ada Lovelace", "Blackwell", "Blackwell-family", "Hopper"}:
        return {
            "preferred_inference_dtype": "bfloat16",
            "fallback_dtype": "float16",
            "bf16": True,
            "fp8": architecture in {"Ada Lovelace", "Blackwell", "Blackwell-family", "Hopper"},
            "reason": "Modern tensor-core paths are available; confirm runtime/operator support for each model.",
        }
    return {
        "preferred_inference_dtype": "float16",
        "fallback_dtype": "float32",
        "bf16": False,
        "fp8": False,
        "reason": "Unknown architecture; keep precision conservative.",
    }


def safe_optimization_plan(device: dict[str, Any], torch_info: dict[str, Any]) -> dict[str, Any]:
    capability = str(device.get("compute_capability") or "0.0")
    match = re.match(r"(\d+)\.", capability)
    major = int(match.group(1)) if match else 0
    return {
        "device": device.get("name", "unknown"),
        "compute_capability": device.get("compute_capability"),
        "precision": precision_recommendation(device),
        "tf32_for_float32_matmul": major >= 8,
        "float32_matmul_precision": "high" if major >= 8 else "highest",
        "attention": "PyTorch SDPA automatic dispatch; benchmark per shape before overriding",
        "torch_compile": "opt-in after warm benchmarking; Inductor cache is separate from Safetensors",
        "cudnn_benchmark": "opt-in only for stable repeated shapes",
        "pytorch_version": torch_info.get("pytorch_version"),
        "cuda_runtime": torch_info.get("cuda_runtime_version"),
    }


def apply_safe_optimizations(torch: Any, device_index: int, cudnn_benchmark: bool = False) -> dict[str, Any]:
    """Apply process-local TF32 settings only; leave attention dispatch automatic."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the active PyTorch runtime.")
    torch.cuda.set_device(device_index)
    props = torch.cuda.get_device_properties(device_index)
    major = int(getattr(props, "major", 0))
    enabled = major >= 8
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    return {
        "device_index": device_index,
        "device_name": str(props.name),
        "tf32_enabled": enabled,
        "cudnn_benchmark": bool(cudnn_benchmark),
        "attention_dispatch": "automatic",
    }


def _sdpa_context(torch: Any, backend_name: str):
    if backend_name == "auto":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        enum_name = {
            "flash": "FLASH_ATTENTION",
            "efficient": "EFFICIENT_ATTENTION",
            "math": "MATH",
            "cudnn": "CUDNN_ATTENTION",
        }[backend_name]
        return sdpa_kernel(getattr(SDPBackend, enum_name))
    except (ImportError, AttributeError, KeyError) as exc:
        raise RuntimeError(f"PyTorch does not expose the {backend_name} SDPA backend.") from exc


def _sdpa(torch: Any, functional: Any, backend: str, q: Any, k: Any, v: Any):
    with _sdpa_context(torch, backend):
        return functional.scaled_dot_product_attention(q, k, v)


def _timed(torch: Any, fn, q, k, v, warmup: int, iterations: int, device: int):
    for _ in range(warmup):
        output = fn(q, k, v)
    torch.cuda.synchronize(device)
    baseline_allocated = int(torch.cuda.memory_allocated(device))
    baseline_reserved = int(torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(iterations):
        output = fn(q, k, v)
    torch.cuda.synchronize(device)
    latency = (time.perf_counter() - started) * 1000 / iterations
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_res = int(torch.cuda.max_memory_reserved(device))
    return output, {
        "latency_ms": round(latency, 4),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "incremental_peak_allocated_bytes": max(0, peak_alloc - baseline_allocated),
        "incremental_peak_reserved_bytes": max(0, peak_res - baseline_reserved),
    }


def benchmark_attention(
    device_index: int = 0,
    sequence_lengths: tuple[int, ...] = (256, 512, 1024),
    batch_size: int = 1,
    heads: int = 8,
    head_dim: int = 64,
    warmup: int = 2,
    iterations: int = 5,
    include_optional: bool = True,
    compile_mode: str | None = None,
) -> dict[str, Any]:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:
        raise RuntimeError("Install a compatible PyTorch build before running FlashPyTorch.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available to this PyTorch build.")
    if min(batch_size, heads, head_dim, warmup, iterations) < 1:
        raise ValueError("Batch, heads, head dimension, warmup and iterations must be positive.")
    if not sequence_lengths or any(length < 16 for length in sequence_lengths):
        raise ValueError("Sequence lengths must be at least 16.")

    torch.cuda.set_device(device_index)
    props = torch.cuda.get_device_properties(device_index)
    capability = torch.cuda.get_device_capability(device_index)
    bf16 = capability[0] >= 8 and bool(torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16 else torch.float16
    dtype_name = "bfloat16" if bf16 else "float16"

    sdpa_candidates = ["auto", "flash", "efficient", "math"]
    try:
        from torch.nn.attention import SDPBackend
        if hasattr(SDPBackend, "CUDNN_ATTENTION"):
            sdpa_candidates.append("cudnn")
    except ImportError:
        pass

    optional: dict[str, Any] = {}
    optional_notes: list[str] = []
    if include_optional and capability in {(8, 0), (8, 6), (8, 9), (9, 0)}:
        try:
            from flash_attn import flash_attn_func
            optional["flash-attn-2"] = lambda q, k, v: flash_attn_func(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            ).transpose(1, 2)
        except Exception as exc:
            optional_notes.append(f"FlashAttention-2 unavailable: {type(exc).__name__}")
    elif include_optional and capability == (7, 5):
        optional_notes.append("Mainstream FlashAttention-2 is not assumed on Turing; use tested SDPA or a separately validated Turing kernel.")
    if include_optional and (capability[0] >= 10 or capability == (9, 0)):
        try:
            from flash_attn.cute import flash_attn_func
            optional["flash-attn-4"] = lambda q, k, v: flash_attn_func(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            ).transpose(1, 2)
        except Exception as exc:
            optional_notes.append(f"FlashAttention-4 unavailable: {type(exc).__name__}")
        if capability[0] >= 10:
            optional_notes.append("Blackwell tests FlashAttention-4/CuTe when installed; FlashAttention-3 is Hopper-specific.")

    results: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for length in sequence_lengths:
        q = torch.randn((batch_size, heads, length, head_dim), device=f"cuda:{device_index}", dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        reference = None
        shape_results = []
        candidates = [
            (name, lambda q, k, v, backend=name: _sdpa(torch, F, backend, q, k, v))
            for name in sdpa_candidates
        ] + list(optional.items())

        for name, function in candidates:
            try:
                output, metrics = _timed(torch, function, q, k, v, warmup, iterations, device_index)
                if reference is None:
                    reference = output.detach()
                error = float((output.float() - reference.float()).abs().max().item())
                close = bool(torch.allclose(output, reference, rtol=2e-2, atol=2e-2))
                metrics.update({
                    "backend": name,
                    "sequence_length": length,
                    "dtype": dtype_name,
                    "max_abs_error_vs_auto": error,
                    "numerically_close": close,
                    "status": "ok" if close else "numerical-mismatch",
                })
                shape_results.append(metrics)
                del output
            except Exception as exc:
                message = str(exc)
                oom = "out of memory" in message.casefold()
                shape_results.append({
                    "backend": name,
                    "sequence_length": length,
                    "dtype": dtype_name,
                    "status": "oom" if oom else "unsupported-or-error",
                    "error": message[-1200:],
                })
                if oom:
                    torch.cuda.empty_cache()

        if compile_mode:
            try:
                compiled = torch.compile(
                    lambda a, b, c: F.scaled_dot_product_attention(a, b, c),
                    mode=compile_mode,
                )
                compile_started = time.perf_counter()
                compiled_output = compiled(q, k, v)
                torch.cuda.synchronize(device_index)
                compile_seconds = time.perf_counter() - compile_started
                output, metrics = _timed(torch, compiled, q, k, v, warmup, iterations, device_index)
                compare = reference if reference is not None else output
                error = float((output.float() - compare.float()).abs().max().item())
                close = bool(torch.allclose(output, compare, rtol=2e-2, atol=2e-2))
                metrics.update({
                    "backend": f"torch.compile:{compile_mode}",
                    "sequence_length": length,
                    "dtype": dtype_name,
                    "compile_seconds": round(compile_seconds, 4),
                    "max_abs_error_vs_auto": error,
                    "numerically_close": close,
                    "status": "ok" if close else "numerical-mismatch",
                })
                shape_results.append(metrics)
                del compiled_output, output
            except Exception as exc:
                shape_results.append({
                    "backend": f"torch.compile:{compile_mode}",
                    "sequence_length": length,
                    "dtype": dtype_name,
                    "status": "unsupported-or-error",
                    "error": str(exc)[-1200:],
                })

        valid = [item for item in shape_results if item.get("status") == "ok"]
        best = min(valid, key=lambda item: item["latency_ms"]) if valid else None
        results.extend(shape_results)
        selected.append({
            "sequence_length": length,
            "best_measured_backend": best.get("backend") if best else None,
            "best_latency_ms": best.get("latency_ms") if best else None,
        })
        del q, k, v, reference
        torch.cuda.empty_cache()

    architecture = (
        "Turing" if capability == (7, 5)
        else "Ampere" if capability in {(8, 0), (8, 6)}
        else "Ada Lovelace" if capability == (8, 9)
        else "Blackwell" if capability[0] >= 10
        else "Hopper" if capability == (9, 0)
        else "unknown"
    )
    return {
        "kind": "flashpytorch-attention-benchmark",
        "device": {
            "index": device_index,
            "name": str(props.name),
            "compute_capability": f"{capability[0]}.{capability[1]}",
            "architecture": architecture,
            "total_vram_bytes": int(props.total_memory),
            "dtype": dtype_name,
        },
        "runtime": {
            "pytorch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "torch_cuda_arch_list": list(torch.cuda.get_arch_list()),
        },
        "benchmark": {
            "batch_size": batch_size,
            "heads": heads,
            "head_dim": head_dim,
            "warmup": warmup,
            "iterations": iterations,
            "sequence_lengths": list(sequence_lengths),
            "compile_mode": compile_mode,
        },
        "selected_by_shape": selected,
        "results": results,
        "notes": optional_notes + [
            "The best backend is measured for this shape/device/runtime only.",
            "The auto result uses PyTorch SDPA's built-in eligibility and backend dispatch.",
            "This is a synthetic attention benchmark. Use flash_benchmark.py for full ComfyUI workflow peaks.",
        ],
    }


def export_profile_safetensors(report: dict[str, Any], destination: Path) -> Path:
    try:
        import torch
        from safetensors.torch import save_file
    except Exception as exc:
        raise RuntimeError("Safetensors export requires torch and safetensors in the active environment.") from exc

    results = report.get("results", [])
    sequences = sorted({int(item["sequence_length"]) for item in results if "sequence_length" in item})
    backends = sorted({str(item["backend"]) for item in results if item.get("status") == "ok"})
    tensors: dict[str, Any] = {
        "benchmark/sequence_lengths": torch.tensor(sequences, dtype=torch.int32),
    }
    for backend in backends:
        by_length = {
            int(item["sequence_length"]): item
            for item in results
            if item.get("backend") == backend and item.get("status") == "ok"
        }
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", backend)
        tensors[f"attention/{safe_name}/latency_ms"] = torch.tensor(
            [float(by_length[length]["latency_ms"]) if length in by_length else 0.0 for length in sequences],
            dtype=torch.float32,
        )
        tensors[f"attention/{safe_name}/incremental_peak_allocated_bytes"] = torch.tensor(
            [int(by_length[length].get("incremental_peak_allocated_bytes", 0)) if length in by_length else 0 for length in sequences],
            dtype=torch.int64,
        )
        tensors[f"attention/{safe_name}/incremental_peak_reserved_bytes"] = torch.tensor(
            [int(by_length[length].get("incremental_peak_reserved_bytes", 0)) if length in by_length else 0 for length in sequences],
            dtype=torch.int64,
        )

    device = report.get("device") or {}
    runtime = report.get("runtime") or {}
    metadata = {
        "artifact_kind": "flashpytorch-benchmark-profile",
        "not_model_weights": "true",
        "device_name": str(device.get("name", "unknown")),
        "compute_capability": str(device.get("compute_capability", "unknown")),
        "pytorch_version": str(runtime.get("pytorch", "unknown")),
        "cuda_version": str(runtime.get("cuda", "unknown")),
        "dtype": str(device.get("dtype", "unknown")),
        "description": "Measured attention timings and memory data; contains no executable code or trained model weights.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(destination), metadata=metadata)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="Report PyTorch, CUDA, AIMDO and safe tuning recommendations")
    info.add_argument("--json", action="store_true")

    bench = sub.add_parser("benchmark-attention", help="Measure real attention kernels on a CUDA device")
    bench.add_argument("--device-index", type=int, default=0)
    bench.add_argument("--sequence-lengths", type=int, nargs="+", default=[256, 512, 1024])
    bench.add_argument("--batch-size", type=int, default=1)
    bench.add_argument("--heads", type=int, default=8)
    bench.add_argument("--head-dim", type=int, default=64)
    bench.add_argument("--warmup", type=int, default=2)
    bench.add_argument("--iterations", type=int, default=5)
    bench.add_argument("--compile-mode", choices=["default", "reduce-overhead", "max-autotune"], default=None)
    bench.add_argument("--no-optional-attention", action="store_true")
    bench.add_argument("--output", type=Path, default=Path("flashpytorch-attention-benchmark.json"))
    bench.add_argument("--export-safetensors", type=Path, default=None)
    bench.add_argument("--apply-safe-defaults", action="store_true")
    bench.add_argument("--cudnn-benchmark", action="store_true")
    args = parser.parse_args()

    if args.command == "info":
        snapshot = detect_hardware()
        report = {
            "hardware": snapshot,
            "aimdo": inspect_aimdo(snapshot.get("pytorch") or {}, snapshot.get("accelerator_backend", "unknown")),
            "optimization_plans": [
                safe_optimization_plan(device, snapshot.get("pytorch") or {})
                for device in snapshot.get("gpus", [])
                if device.get("backend") == "cuda"
            ],
        }
        print(json.dumps(report, indent=2))
        return 0

    try:
        report = benchmark_attention(
            device_index=args.device_index,
            sequence_lengths=tuple(args.sequence_lengths),
            batch_size=args.batch_size,
            heads=args.heads,
            head_dim=args.head_dim,
            warmup=args.warmup,
            iterations=args.iterations,
            include_optional=not args.no_optional_attention,
            compile_mode=args.compile_mode,
        )
        if args.apply_safe_defaults:
            import torch
            report["applied_safe_optimizations"] = apply_safe_optimizations(
                torch, args.device_index, args.cudnn_benchmark
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for item in report["selected_by_shape"]:
            print(
                f"seq={item['sequence_length']}: {item['best_measured_backend']} "
                f"({item['best_latency_ms']} ms)"
            )
        print(f"JSON report: {args.output}")
        if args.export_safetensors:
            print("Safetensors benchmark profile: " + str(export_profile_safetensors(report, args.export_safetensors)))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
