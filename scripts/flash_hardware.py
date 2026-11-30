#!/usr/bin/env python3
"""Inspect NVIDIA RTX generations, mixed-GPU systems, VRAM and ComfyUI options.

The planner is read-only. It never assumes VRAM is pooled between GPUs and
never changes drivers, CUDA runtimes, environment variables or system settings.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROFILES = (
    "h3-singularity-v2",
    "h3-singularity-v1.3",
    "wan-ti2v-5b",
    "wan-t2v-14b",
    "wan-i2v-14b",
)
GIB = 1024 ** 3
VRAM_TIERS = (
    (4, "under-4-GiB"),
    (6, "4-to-6-GiB"),
    (8, "6-to-8-GiB"),
    (12, "8-to-12-GiB"),
    (16, "12-to-16-GiB"),
    (24, "16-to-24-GiB"),
    (32, "24-to-32-GiB"),
    (48, "32-to-48-GiB"),
    (float("inf"), "48-GiB-or-more"),
)


def _memory_from_proc() -> tuple[int | None, int | None]:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None, None
    values: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="ascii").splitlines():
            key, _, remainder = line.partition(":")
            fields = remainder.split()
            if fields and fields[0].isdigit():
                values[key] = int(fields[0]) * 1024
    except (OSError, UnicodeError):
        return None, None
    return values.get("MemTotal"), values.get("MemAvailable", values.get("MemFree"))


def _memory_from_windows() -> tuple[int | None, int | None]:
    if os.name != "nt":
        return None, None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except (AttributeError, OSError, TypeError):
        pass
    return None, None


def _memory_from_psutil() -> tuple[int | None, int | None]:
    try:
        import psutil
        memory = psutil.virtual_memory()
        return int(memory.total), int(memory.available)
    except (ImportError, OSError, AttributeError):
        return None, None


def detect_memory() -> dict[str, int | None]:
    total, available = _memory_from_psutil()
    if total is None:
        total, available = _memory_from_proc()
    if total is None:
        total, available = _memory_from_windows()
    return {"total_bytes": total, "available_bytes": available}


def _gib(value: int | float | None) -> float | None:
    return round(float(value) / GIB, 2) if value is not None else None


def memory_tier(total_bytes: int | float | None) -> str:
    if total_bytes is None or total_bytes <= 0:
        return "unknown"
    amount = float(total_bytes) / GIB
    for upper, label in VRAM_TIERS:
        if amount < upper:
            return label
    return "unknown"


def classify_nvidia_gpu(name: str, capability: str | None) -> dict[str, Any]:
    """Classify by compute capability first; use GeForce SKU as a fallback."""
    match = re.search(r"\bGeForce\s+RTX\s+(20|30|40|50)\d{2}\b", name, re.IGNORECASE)
    series = int(match.group(1)) if match else None

    cc: tuple[int, int] | None = None
    if capability:
        parsed = re.match(r"\s*(\d+)\.(\d+)", str(capability))
        if parsed:
            cc = (int(parsed.group(1)), int(parsed.group(2)))

    architecture = "unknown"
    tensor_core_generation: int | None = None
    if cc == (7, 5):
        architecture, tensor_core_generation = "Turing", 2
    elif cc in {(8, 0), (8, 6)}:
        architecture, tensor_core_generation = "Ampere", 3
    elif cc == (8, 9):
        architecture, tensor_core_generation = "Ada Lovelace", 4
    elif cc in {(10, 0), (12, 0)}:
        architecture, tensor_core_generation = "Blackwell", 5
    elif cc and cc[0] == 9:
        architecture = "Hopper"
    elif cc and cc[0] == 11:
        architecture = "Blackwell-family"
    elif cc and cc[0] >= 12:
        architecture = "Blackwell-family"

    if architecture == "unknown" and series:
        architecture = {
            20: "Turing",
            30: "Ampere",
            40: "Ada Lovelace",
            50: "Blackwell",
        }[series]
        tensor_core_generation = {20: 2, 30: 3, 40: 4, 50: 5}[series]

    cc_text = f"{cc[0]}.{cc[1]}" if cc else None
    return {
        "nvidia_architecture": architecture,
        "rtx_series": series,
        "compute_capability": cc_text,
        "tensor_core_generation": tensor_core_generation,
        "supports_fp16": bool(cc and cc >= (7, 0)),
        "supports_native_bf16": bool(cc and cc >= (8, 0)),
        "supports_fp8_weight_formats": bool(cc and cc >= (8, 9)),
    }


def _wheel_arch_support(capability: str | None, arch_flags: list[str]) -> str:
    """Compare the active PyTorch CUDA build's reported arch list to one GPU."""
    if not capability or not arch_flags:
        return "unknown"
    parsed = re.match(r"(\d+)\.(\d+)", capability)
    if not parsed:
        return "unknown"
    target = int(parsed.group(1)) * 10 + int(parsed.group(2))
    exact_sass = False
    compatible_sass = False
    forward_ptx = False
    target_major, target_minor = divmod(target, 10)
    for flag in arch_flags:
        sass = re.fullmatch(r"sm_(\d+)", flag.strip())
        ptx = re.fullmatch(r"compute_(\d+)", flag.strip())
        if sass:
            compiled = int(sass.group(1))
            compiled_major, compiled_minor = divmod(compiled, 10)
            if compiled == target:
                exact_sass = True
            elif compiled_major == target_major and compiled_minor <= target_minor:
                # NVIDIA cubin compatibility is guaranteed within a compute-
                # capability major version when the target GPU's minor version
                # is equal to or newer than the compiled cubin's minor version.
                compatible_sass = True
        if ptx and int(ptx.group(1)) <= target:
            forward_ptx = True
    if exact_sass:
        return "native-sass"
    if compatible_sass:
        return "binary-compatible-sass"
    if forward_ptx:
        return "ptx-jit"
    return "not-listed"


def _torch_version_info(torch: Any) -> dict[str, Any]:
    version = str(getattr(torch, "__version__", "unknown"))
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    arch_flags: list[str] = []
    try:
        arch_flags = list(torch.cuda.get_arch_list())
    except Exception:
        pass
    return {
        "pytorch_version": version,
        "cuda_runtime_version": str(cuda_version) if cuda_version else None,
        "rocm_runtime_version": str(hip_version) if hip_version else None,
        "torch_cuda_arch_list": arch_flags,
    }


def _detect_torch() -> tuple[str, list[dict[str, Any]], str | None, dict[str, Any]]:
    try:
        import torch
    except Exception as exc:
        return "unknown", [], f"PyTorch unavailable: {type(exc).__name__}", {}

    runtime = _torch_version_info(torch)
    devices: list[dict[str, Any]] = []
    try:
        if torch.cuda.is_available():
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                capability_tuple = None
                try:
                    capability_tuple = torch.cuda.get_device_capability(index)
                except Exception:
                    if hasattr(props, "major") and hasattr(props, "minor"):
                        capability_tuple = (int(props.major), int(props.minor))
                capability = (
                    f"{capability_tuple[0]}.{capability_tuple[1]}"
                    if capability_tuple else None
                )
                total_bytes = int(getattr(props, "total_memory", 0) or 0) or None
                free_bytes = None
                try:
                    with torch.cuda.device(index):
                        free, total = torch.cuda.mem_get_info()
                    free_bytes, total_bytes = int(free), int(total)
                except Exception:
                    pass

                name = str(getattr(props, "name", f"GPU {index}"))
                device = {
                    "index": index,
                    "name": name,
                    "backend": backend,
                    "total_vram_bytes": total_bytes,
                    "free_vram_bytes": free_bytes,
                    "vram_tier": memory_tier(total_bytes),
                    "pytorch_arch_support": _wheel_arch_support(
                        capability, runtime.get("torch_cuda_arch_list", [])
                    ),
                }
                if backend == "cuda":
                    device.update(classify_nvidia_gpu(name, capability))
                else:
                    device["compute_capability"] = capability
                devices.append(device)
            return backend, devices, None, runtime
    except Exception as exc:
        return "unknown", [], f"CUDA/ROCm probe failed: {type(exc).__name__}", runtime

    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            for index in range(xpu.device_count()):
                props = xpu.get_device_properties(index)
                total = getattr(props, "total_memory", None)
                devices.append({
                    "index": index,
                    "name": str(getattr(props, "name", f"Intel GPU {index}")),
                    "backend": "xpu",
                    "total_vram_bytes": int(total) if total else None,
                    "free_vram_bytes": None,
                    "vram_tier": memory_tier(total),
                    "pytorch_arch_support": "not-applicable",
                })
            return "xpu", devices, None, runtime
    except Exception as exc:
        return "unknown", [], f"Intel XPU probe failed: {type(exc).__name__}", runtime

    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", [{
                "index": 0,
                "name": "Apple Metal (unified memory)",
                "backend": "mps",
                "total_vram_bytes": None,
                "free_vram_bytes": None,
                "vram_tier": "unified-memory",
                "pytorch_arch_support": "not-applicable",
            }], None, runtime
    except Exception:
        pass
    return "cpu", [], None, runtime


def detect_nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    """NVIDIA inventory fallback when PyTorch is absent or cannot enumerate CUDA."""
    queries = (
        "name,memory.total,memory.free,compute_cap,pci.bus_id",
        "name,memory.total,memory.free",
    )
    last_error = None
    for query in queries:
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                check=False, capture_output=True, text=True, timeout=6,
            )
            if result.returncode:
                last_error = (result.stderr.strip() or "nvidia-smi returned a non-zero status")
                continue
            rows: list[dict[str, Any]] = []
            for index, columns in enumerate(csv.reader(result.stdout.splitlines(), skipinitialspace=True)):
                if len(columns) < 3:
                    continue
                try:
                    total = int(columns[1].strip()) * 1024 * 1024
                    free = int(columns[2].strip()) * 1024 * 1024
                except ValueError:
                    continue
                name = columns[0].strip()
                capability = columns[3].strip() if len(columns) > 3 else None
                bus_id = columns[4].strip() if len(columns) > 4 else None
                device = {
                    "index": index,
                    "name": name,
                    "backend": "cuda",
                    "total_vram_bytes": total,
                    "free_vram_bytes": free,
                    "vram_tier": memory_tier(total),
                    "pytorch_arch_support": "unknown",
                    "inventory_source": "nvidia-smi",
                    "pci_bus_id": bus_id,
                }
                device.update(classify_nvidia_gpu(name, capability))
                rows.append(device)
            if rows:
                return rows, None
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return [], last_error


def detect_cpu_name() -> str:
    reported = platform.processor().strip()
    if reported and reported.casefold() not in {"x86_64", "amd64", "aarch64", "arm64"}:
        return reported
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                key, separator, value = line.partition(":")
                if separator and key.strip().casefold() in {"model name", "hardware"}:
                    if value.strip():
                        return value.strip()
        except OSError:
            pass
    if platform.system() == "Darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=False, capture_output=True, text=True, timeout=3,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return reported or platform.machine() or "unknown"


def detect_hardware(comfyui: Path | None = None) -> dict[str, Any]:
    backend, devices, torch_note, runtime = _detect_torch()
    if not devices:
        fallback, fallback_error = detect_nvidia_smi()
        if fallback:
            backend, devices = "cuda (nvidia-smi fallback)", fallback
            if torch_note is None:
                torch_note = "NVIDIA devices inventoried with nvidia-smi; PyTorch compatibility is unverified."
        elif fallback_error and backend == "unknown":
            torch_note = f"{torch_note or ''}; nvidia-smi: {fallback_error}".strip("; ")

    disk = None
    if comfyui is not None:
        try:
            target = comfyui.expanduser().resolve()
            probe = target if target.exists() else target.parent
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            usage = shutil.disk_usage(probe)
            disk = {
                "path": str(probe),
                "total_bytes": usage.total,
                "free_bytes": usage.free,
            }
        except OSError:
            disk = {"path": str(comfyui), "error": "disk usage unavailable"}

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": detect_cpu_name(),
        "cpu_threads": os.cpu_count(),
        "ram": detect_memory(),
        "accelerator_backend": backend,
        "pytorch": runtime,
        "gpus": devices,
        "disk": disk,
        "probe_note": torch_note,
    }


def select_primary_gpu(devices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select one physical device; never sum memory across cards."""
    compatible = [
        item for item in devices
        if item.get("pytorch_arch_support") != "not-listed"
        and isinstance(item.get("total_vram_bytes"), (int, float))
    ]
    if not compatible:
        return None

    def rank(device: dict[str, Any]) -> tuple[int, float, int, float, int]:
        free = device.get("free_vram_bytes")
        total = device.get("total_vram_bytes") or 0
        has_free_measurement = int(isinstance(free, (int, float)))
        capability = device.get("compute_capability")
        try:
            major, minor = str(capability).split(".", 1)
            cc = int(major) * 10 + int(minor)
        except (ValueError, TypeError):
            cc = 0
        return (
            has_free_measurement,
            float(free if free is not None else total),
            int(total),
            cc,
            -int(device.get("index", 0)),
        )

    return max(compatible, key=rank)


def _cuda_visible_ids(devices: list[dict[str, Any]]) -> list[int]:
    usable = [
        item for item in devices
        if item.get("pytorch_arch_support") != "not-listed"
        and isinstance(item.get("index"), int)
    ]
    return sorted({int(item["index"]) for item in usable})


def launch_flags(snapshot: dict[str, Any], primary_index: int | None = None) -> list[str]:
    """Build conservative flags for current ComfyUI's dynamic-VRAM behavior."""
    devices = snapshot.get("gpus") or []
    nvidia_devices = [
        item for item in devices
        if item.get("backend") == "cuda"
        or snapshot.get("accelerator_backend") in {"cuda", "cuda (nvidia-smi fallback)"}
    ]
    flags: list[str] = []

    if nvidia_devices:
        selected = select_primary_gpu(nvidia_devices)
        if primary_index is not None:
            selected = next(
                (item for item in nvidia_devices
                 if item.get("index") == primary_index
                 and item.get("pytorch_arch_support") != "not-listed"),
                None,
            )
        usable_ids = _cuda_visible_ids(nvidia_devices)
        if selected and usable_ids:
            if len(nvidia_devices) > 1:
                if len(usable_ids) == len(nvidia_devices):
                    flags.extend(["--cuda-device", "all"])
                else:
                    # Explicitly hide devices that the installed PyTorch wheel
                    # does not list, even when the sole supported card is GPU 0.
                    flags.extend(["--cuda-device", ",".join(map(str, usable_ids))])
                flags.extend(["--default-device", str(selected["index"])])
            elif usable_ids[0] != 0:
                flags.extend(["--cuda-device", str(usable_ids[0])])
                flags.extend(["--default-device", str(selected["index"])])
        primary = selected
        if primary:
            total = primary.get("total_vram_bytes")
            free = primary.get("free_vram_bytes")
            total_gib = float(total) / GIB if total else None
            free_gib = float(free) / GIB if free is not None else None
            low_capacity = total_gib is not None and total_gib < 8
            pressured = free_gib is not None and free_gib < 4
            if low_capacity or pressured:
                flags.extend(["--cpu-vae", "--cache-none"])
            elif free_gib is not None and free_gib < 6:
                flags.append("--cache-none")
        return flags

    backend = snapshot.get("accelerator_backend", "unknown")
    if backend == "cpu" or (backend == "unknown" and not devices):
        return ["--cpu"]
    return []


def make_plan(
    snapshot: dict[str, Any],
    profile: str,
    primary_index: int | None = None,
) -> dict[str, Any]:
    devices = snapshot.get("gpus") or []
    nvidia_devices = [
        item for item in devices
        if item.get("backend") == "cuda"
        or snapshot.get("accelerator_backend") in {"cuda", "cuda (nvidia-smi fallback)"}
    ]
    primary = select_primary_gpu(nvidia_devices) if nvidia_devices else None
    if primary_index is not None:
        primary = next(
            (item for item in nvidia_devices
             if item.get("index") == primary_index
             and item.get("pytorch_arch_support") != "not-listed"),
            None,
        )
        if primary is None:
            raise ValueError(f"GPU index {primary_index} is not available or is not listed in this PyTorch build.")

    total_vram = primary.get("total_vram_bytes") if primary else None
    free_vram = primary.get("free_vram_bytes") if primary else None
    total_gib = _gib(total_vram)
    free_gib = _gib(free_vram)
    ram_gib = _gib((snapshot.get("ram") or {}).get("total_bytes"))
    free_ram_gib = _gib((snapshot.get("ram") or {}).get("available_bytes"))
    backend = snapshot.get("accelerator_backend", "unknown")

    usable_ids = _cuda_visible_ids(nvidia_devices)
    unsupported = [
        item for item in nvidia_devices
        if item.get("pytorch_arch_support") == "not-listed"
    ]
    notes: list[str] = []
    warnings: list[str] = []

    if len(nvidia_devices) > 1:
        notes.append(
            f"{len(nvidia_devices)} NVIDIA GPUs detected. The planner selects one primary GPU "
            "for capacity estimates; VRAM from separate cards is not pooled or added to model-fit calculations."
        )
        notes.append(
            "ComfyUI can keep multiple CUDA devices visible. A workflow or custom node must explicitly "
            "place work on secondary devices; visibility alone does not shard one model across all cards."
        )
    if unsupported:
        labels = ", ".join(
            f"GPU {item.get('index')} ({item.get('name')})"
            for item in unsupported
        )
        warnings.append(
            "The active PyTorch CUDA build does not list a native SASS or forward-PTX target for: "
            + labels + ". These devices are excluded from the generated CUDA visibility list."
        )

    if primary:
        cc = primary.get("compute_capability") or "unknown"
        series = primary.get("rtx_series")
        architecture = primary.get("nvidia_architecture", "unknown")
        notes.append(
            f"Primary device: GPU {primary.get('index')} {primary.get('name')} "
            f"({architecture}, compute capability {cc}, {total_gib} GiB total VRAM, "
            f"{free_gib if free_gib is not None else 'unknown'} GiB currently free)."
        )
        support = primary.get("pytorch_arch_support", "unknown")
        if support == "native-sass":
            notes.append("The installed PyTorch wheel reports a native CUDA SASS target for the primary GPU.")
        elif support == "ptx-jit":
            notes.append("The installed PyTorch wheel reports a forward-compatible PTX target for the primary GPU.")
        elif support == "unknown":
            warnings.append("PyTorch CUDA architecture support could not be verified; install/match a wheel for this GPU.")
        if architecture in {"Blackwell", "Blackwell-family"}:
            runtime = snapshot.get("pytorch") or {}
            cuda_version = runtime.get("cuda_runtime_version") or ""
            try:
                cuda_parts = tuple(int(part) for part in cuda_version.split(".")[:2])
            except ValueError:
                cuda_parts = ()
            if cuda_parts and cuda_parts < (12, 8):
                warnings.append(
                    f"RTX 50/Blackwell detected, but this PyTorch wheel reports CUDA {cuda_version}. "
                    "Blackwell support first arrived in PyTorch 2.7 with CUDA 12.8; use a current "
                    "PyTorch build whose architecture list includes this GPU."
                )
            elif not cuda_parts:
                warnings.append(
                    "RTX 50/Blackwell detected but the PyTorch CUDA runtime version is unknown. "
                    "Verify that the installed wheel contains an sm_120 target."
                )
        if architecture == "Turing":
            notes.append("Turing supports FP16; use FP16 as the conservative common precision.")
        elif architecture in {"Ampere", "Ada Lovelace", "Blackwell", "Blackwell-family", "Hopper"}:
            notes.append("This GPU architecture supports native BF16-class hardware paths; validate precision per model/workflow.")
        if primary.get("supports_fp8_weight_formats"):
            notes.append("FP8 weight formats may be available on this Ada/Blackwell-class device; they are not forced automatically.")

    if profile == "wan-ti2v-5b":
        if total_gib is None:
            notes.append("No discrete GPU VRAM capacity was detected. CPU/unified-memory execution is a fallback and may be slow.")
        elif total_gib < 8:
            warnings.append(
                "The primary GPU has less than 8 GiB VRAM. This is below the documented lower-bound "
                "for ComfyUI's Wan TI2V-5B native-offload route; reduce resolution/frame count or use a larger GPU."
            )
        elif free_gib is not None and free_gib < 4:
            warnings.append(
                "Less than 4 GiB VRAM is currently free on the primary GPU. Close other GPU workloads before generation."
            )
        else:
            notes.append(
                "Wan 2.2 TI2V-5B is the preferred first video route for lower-memory cards. "
                "Resolution, frame count, precision and ComfyUI version still determine actual peak memory."
            )
    elif profile.startswith("h3-singularity"):
        notes.append(
            "H3 Singularity is a large-model route. Its pruned INT8 diffusion checkpoint is about 21 GB on disk; "
            "checkpoint size is not a runtime VRAM requirement. Companion encoder and VAE files increase total storage."
        )
        notes.append(
            "Use the native H3 Ref2VA workflow and ComfyUI offloading. Measure peak VRAM and system RAM "
            "with the exact resolution, frame count and model revision."
        )
    else:
        notes.append(
            "Wan 2.2 14B is a high-memory route using matched high-noise/low-noise experts. "
            "Do not count VRAM on secondary cards as extra capacity for one model."
        )

    if ram_gib is not None and ram_gib < 24:
        warnings.append(
            "System RAM is below 24 GiB. Keep one model route active and monitor memory during CPU offloading, "
            "text-encoder loading and VAE decode."
        )
    elif ram_gib is not None and ram_gib < 48:
        notes.append("Use one large model route at a time; watch RAM during offloading and VAE decoding.")
    if free_ram_gib is not None and free_ram_gib < 8:
        warnings.append("Available system RAM is below 8 GiB. Close other applications before loading models.")

    if unsupported and not usable_ids:
        warnings.append("No NVIDIA device is confirmed compatible with the installed PyTorch CUDA architecture list.")
    if backend == "xpu":
        notes.append("Intel XPU detected. Match PyTorch, oneAPI and ComfyUI builds.")
    elif backend == "rocm":
        notes.append("AMD ROCm detected. Match the ROCm-enabled PyTorch build to the installed GPU and driver.")
    elif backend == "mps":
        notes.append("Apple Metal detected. Unified memory is shared with macOS; retain substantial headroom.")
    elif backend == "cpu":
        notes.append("No supported accelerator detected. CPU-only generation is slow and RAM-intensive.")

    aggregate_gib = sum(
        float(item.get("total_vram_bytes") or 0) / GIB
        for item in nvidia_devices
    ) if nvidia_devices else None

    return {
        "profile": profile,
        "gpu_count": len(nvidia_devices),
        "primary_gpu_index": primary.get("index") if primary else None,
        "primary_gpu_name": primary.get("name") if primary else None,
        "primary_vram_gib": total_gib,
        "primary_free_vram_gib": free_gib,
        "primary_vram_tier": memory_tier(total_vram),
        "aggregate_physical_vram_gib_information_only": round(aggregate_gib, 2) if aggregate_gib is not None else None,
        "compatible_cuda_device_ids": usable_ids,
        "excluded_cuda_device_ids": [item.get("index") for item in unsupported],
        "system_ram_gib": ram_gib,
        "available_ram_gib": free_ram_gib,
        "backend": backend,
        "suggested_comfyui_flags": launch_flags(snapshot, primary.get("index") if primary else None),
        "notes": notes,
        "warnings": warnings,
    }


def _format_device(device: dict[str, Any]) -> str:
    name = device.get("name", "unknown GPU")
    total = _gib(device.get("total_vram_bytes"))
    free = _gib(device.get("free_vram_bytes"))
    capability = device.get("compute_capability") or "unknown"
    architecture = device.get("nvidia_architecture") or device.get("backend") or "unknown"
    series = f" RTX {device['rtx_series']}000-series" if device.get("rtx_series") else ""
    support = device.get("pytorch_arch_support", "unknown")
    return (
        f"GPU {device.get('index')}: {name}{series} | {architecture} | CC {capability} | "
        f"{total} GiB total / {free if free is not None else 'unknown'} GiB free | "
        f"{device.get('vram_tier', 'unknown')} | PyTorch arch: {support}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, default=None, help="Optional ComfyUI/model-store path for disk inspection")
    parser.add_argument("--profile", choices=PROFILES, default="wan-ti2v-5b")
    parser.add_argument("--primary-device", type=int, default=None, help="Manually choose a detected compatible GPU index")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    snapshot = detect_hardware(args.comfyui)
    try:
        plan = make_plan(snapshot, args.profile, args.primary_device)
    except ValueError as exc:
        parser.error(str(exc))
    report = {"hardware": snapshot, "plan": plan}
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("FLASH RTX / COMFYUI HARDWARE MATRIX")
    print(f"OS: {snapshot['os']}")
    print(f"CPU: {snapshot['cpu']} ({snapshot['cpu_threads'] or 'unknown'} threads)")
    print(f"RAM: {_gib((snapshot.get('ram') or {}).get('total_bytes'))} GiB total; "
          f"{_gib((snapshot.get('ram') or {}).get('available_bytes'))} GiB available")
    print(f"Accelerator: {snapshot['accelerator_backend']}")
    pytorch = snapshot.get("pytorch") or {}
    if pytorch:
        print(
            f"PyTorch: {pytorch.get('pytorch_version', 'unknown')} | "
            f"CUDA runtime: {pytorch.get('cuda_runtime_version') or 'n/a'}"
        )
        if pytorch.get("torch_cuda_arch_list"):
            print("Compiled CUDA architectures: " + ", ".join(pytorch["torch_cuda_arch_list"]))
    if snapshot["gpus"]:
        for gpu in snapshot["gpus"]:
            print(_format_device(gpu))
    else:
        print("GPU: no supported accelerator inventory found")
    if snapshot.get("disk"):
        disk = snapshot["disk"]
        if "free_bytes" in disk:
            print(f"Disk ({disk['path']}): {_gib(disk['free_bytes'])} GiB free")
        else:
            print(f"Disk: {disk.get('error')}")

    print(f"\nPROFILE: {args.profile}")
    print(f"Primary GPU: {plan.get('primary_gpu_name') or 'none'}")
    print("Suggested ComfyUI flags: " + (" ".join(plan["suggested_comfyui_flags"]) or "(keep ComfyUI defaults)"))
    print("Command example: python main.py " + " ".join(plan["suggested_comfyui_flags"]))
    for note in plan["notes"]:
        print(f"NOTE: {note}")
    for warning in plan["warnings"]:
        print(f"WARNING: {warning}")
    if snapshot.get("probe_note"):
        print(f"PROBE: {snapshot['probe_note']}")
    print("\nVRAM capacity is evaluated per physical GPU. Aggregate VRAM is informational only.")
    print("This is a compatibility planner, not a benchmark or guaranteed model-fit test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
