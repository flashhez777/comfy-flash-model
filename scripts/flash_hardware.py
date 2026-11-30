#!/usr/bin/env python3
"""Inspect hardware and print conservative ComfyUI/Flash model recommendations.

This probe is read-only. It does not install drivers, change system settings,
benchmark hardware, or claim that a model will fit merely because its weights
fit on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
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
    total = values.get("MemTotal")
    available = values.get("MemAvailable", values.get("MemFree"))
    return total, available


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
        import psutil  # optional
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


def _detect_torch() -> tuple[str, list[dict[str, Any]], str | None]:
    try:
        import torch
    except Exception as exc:  # torch may be absent or fail to load due to a binary mismatch
        return "unknown", [], f"PyTorch unavailable: {type(exc).__name__}"

    devices: list[dict[str, Any]] = []
    try:
        if torch.cuda.is_available():
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                free_bytes = None
                total_bytes = int(getattr(props, "total_memory", 0) or 0) or None
                try:
                    with torch.cuda.device(index):
                        free, total = torch.cuda.mem_get_info()
                    free_bytes, total_bytes = int(free), int(total)
                except Exception:
                    pass
                devices.append({
                    "index": index,
                    "name": str(getattr(props, "name", f"GPU {index}")),
                    "total_vram_bytes": total_bytes,
                    "free_vram_bytes": free_bytes,
                    "compute_capability": (
                        f"{props.major}.{props.minor}"
                        if hasattr(props, "major") and hasattr(props, "minor") else None
                    ),
                })
            return backend, devices, None
    except Exception as exc:
        return "unknown", [], f"CUDA/ROCm probe failed: {type(exc).__name__}"

    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            for index in range(xpu.device_count()):
                props = xpu.get_device_properties(index)
                devices.append({
                    "index": index,
                    "name": str(getattr(props, "name", f"Intel GPU {index}")),
                    "total_vram_bytes": getattr(props, "total_memory", None),
                    "free_vram_bytes": None,
                })
            return "xpu", devices, None
    except Exception as exc:
        return "unknown", [], f"Intel XPU probe failed: {type(exc).__name__}"

    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", [{"index": 0, "name": "Apple Metal (unified memory)",
                            "total_vram_bytes": None, "free_vram_bytes": None}], None
    except Exception:
        pass
    return "cpu", [], None


def detect_nvidia_smi() -> list[dict[str, Any]]:
    """Fallback NVIDIA inventory when torch is not installed."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=4,
        )
        if result.returncode:
            return []
        rows = []
        for index, line in enumerate(result.stdout.splitlines()):
            columns = [item.strip() for item in line.split(",")]
            if len(columns) != 3:
                continue
            try:
                total = int(columns[1]) * 1024 * 1024
                free = int(columns[2]) * 1024 * 1024
            except ValueError:
                continue
            rows.append({"index": index, "name": columns[0],
                         "total_vram_bytes": total, "free_vram_bytes": free})
        return rows
    except (OSError, subprocess.SubprocessError):
        return []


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
    backend, devices, torch_note = _detect_torch()
    if not devices:
        fallback = detect_nvidia_smi()
        if fallback:
            backend, devices = "cuda (nvidia-smi fallback)", fallback

    memory = detect_memory()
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
        "ram": memory,
        "accelerator_backend": backend,
        "gpus": devices,
        "disk": disk,
        "probe_note": torch_note,
    }


def _gib(value: int | float | None) -> float | None:
    return round(float(value) / (1024 ** 3), 2) if value is not None else None


def launch_flags(snapshot: dict[str, Any]) -> list[str]:
    """Return conservative optional flags based on the largest detected GPU."""
    devices = snapshot.get("gpus") or []
    vram_values = [
        item.get("total_vram_bytes") for item in devices
        if isinstance(item.get("total_vram_bytes"), (int, float))
    ]
    if not vram_values:
        backend = snapshot.get("accelerator_backend", "unknown")
        if backend in {"mps", "xpu", "rocm", "cuda", "cuda (nvidia-smi fallback)"}:
            return []
        return ["--cpu"]
    vram_gib = max(vram_values) / (1024 ** 3)
    if vram_gib < 12:
        return ["--lowvram", "--cpu-vae", "--cache-none", "--preview-method", "none"]
    if vram_gib < 20:
        return ["--cpu-vae", "--cache-none"]
    return []


def make_plan(snapshot: dict[str, Any], profile: str) -> dict[str, Any]:
    devices = snapshot.get("gpus") or []
    vram = max(
        (item.get("total_vram_bytes", 0) or 0 for item in devices),
        default=0,
    )
    vram_gib = _gib(vram)
    ram_gib = _gib((snapshot.get("ram") or {}).get("total_bytes"))
    free_ram_gib = _gib((snapshot.get("ram") or {}).get("available_bytes"))
    backend = snapshot.get("accelerator_backend", "unknown")
    flags = launch_flags(snapshot)
    notes: list[str] = []

    if profile == "wan-ti2v-5b":
        if vram_gib is None:
            notes.append("No discrete GPU VRAM was detected. CPU execution is a fallback and will be very slow.")
        elif vram_gib < 8:
            notes.append("Below the 8 GB VRAM lower-bound published for ComfyUI's Wan 2.2 TI2V-5B offload route; expect OOM or severe constraints.")
        else:
            notes.append("Best starting video route for constrained GPUs. ComfyUI documents TI2V-5B with native offloading down to 8 GB VRAM; actual results depend on resolution, frame count, precision, and other GPU workloads.")
    elif profile.startswith("h3-singularity"):
        notes.append("Large-model route. The selected pruned INT8 diffusion file is about 21 GB on disk; the complete H3 stack is larger. Weight-file size is not a VRAM requirement.")
        notes.append("Use ComfyUI's native H3 Ref2VA workflow and offloading. Do not infer that this route fits from VRAM alone; measure peak VRAM and system RAM with the exact workflow and resolution.")
    else:
        notes.append("Wan 2.2 14B uses paired high-noise/low-noise experts and is a substantially heavier route than TI2V-5B. Keep the two experts matched to the chosen T2V or I2V workflow.")
    if ram_gib is not None and ram_gib < 24:
        notes.append("System RAM is below 24 GiB. Keep one model route active, close memory-heavy applications, and monitor available RAM; CPU offloading can exhaust system memory.")
    elif ram_gib is not None and ram_gib < 48:
        notes.append("Use one large model route at a time and monitor system RAM during text-encoder loading and VAE decode.")
    if free_ram_gib is not None and free_ram_gib < 8:
        notes.append("Available RAM is currently below 8 GiB. Close applications before loading models; swap is a crash cushion, not a substitute for RAM bandwidth.")
    if backend in ("rocm", "cuda (nvidia-smi fallback)"):
        notes.append("CUDA/ROCm-compatible accelerator detected. Ensure the installed PyTorch build matches the GPU driver/runtime.")
    elif backend == "xpu":
        notes.append("Intel XPU detected. Use a matching Intel/PyTorch XPU build and current ComfyUI support.")
    elif backend == "mps":
        notes.append("Apple Metal detected. Unified memory is shared with macOS; leave substantial memory headroom.")
    elif backend == "cpu":
        notes.append("No supported accelerator detected by this probe. CPU-only generation is possible for some graphs but is slow and RAM-intensive.")

    return {
        "profile": profile,
        "gpu_vram_gib": vram_gib,
        "system_ram_gib": ram_gib,
        "available_ram_gib": free_ram_gib,
        "backend": backend,
        "suggested_comfyui_flags": flags,
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, default=None, help="Optional ComfyUI/model-store path for disk inspection")
    parser.add_argument("--profile", choices=PROFILES, default="wan-ti2v-5b")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    snapshot = detect_hardware(args.comfyui)
    plan = make_plan(snapshot, args.profile)
    report = {"hardware": snapshot, "plan": plan}
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("FLASH HARDWARE REPORT")
    print(f"OS: {snapshot['os']}")
    print(f"CPU: {snapshot['cpu']} ({snapshot['cpu_threads'] or 'unknown'} threads)")
    print(f"RAM: {_gib((snapshot.get('ram') or {}).get('total_bytes'))} GiB total; "
          f"{_gib((snapshot.get('ram') or {}).get('available_bytes'))} GiB available")
    print(f"Accelerator: {snapshot['accelerator_backend']}")
    if snapshot["gpus"]:
        for gpu in snapshot["gpus"]:
            print(f"GPU {gpu.get('index')}: {gpu.get('name')} | "
                  f"{_gib(gpu.get('total_vram_bytes'))} GiB VRAM total | "
                  f"{_gib(gpu.get('free_vram_bytes'))} GiB free")
    else:
        print("GPU: no supported accelerator inventory found")
    if snapshot.get("disk"):
        disk = snapshot["disk"]
        if "free_bytes" in disk:
            print(f"Disk ({disk['path']}): {_gib(disk['free_bytes'])} GiB free")
        else:
            print(f"Disk: {disk.get('error')}")
    print(f"\nPROFILE: {args.profile}")
    print("Suggested ComfyUI flags: " + (" ".join(plan["suggested_comfyui_flags"]) or "(keep ComfyUI defaults)"))
    print("Command example: python main.py " + " ".join(plan["suggested_comfyui_flags"]))
    for note in plan["notes"]:
        print(f"NOTE: {note}")
    if snapshot.get("probe_note"):
        print(f"PROBE: {snapshot['probe_note']}")
    print("\nThis is a planning aid, not a benchmark or guaranteed fit test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
