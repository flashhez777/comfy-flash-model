#!/usr/bin/env python3
"""Dispatch whole ComfyUI API workflows to independent GPU-pinned workers.

Mixed RTX generations and different VRAM capacities use one worker process per
physical card. This is workload placement, not cross-card VRAM pooling.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

try:
    from scripts.flash_hardware import detect_hardware
    from scripts.flash_benchmark import ComfyAPI, ComfyAPIError, sample_nvidia_smi
except ImportError:
    from flash_hardware import detect_hardware
    from flash_benchmark import ComfyAPI, ComfyAPIError, sample_nvidia_smi


def load_pool(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    instances = data.get("instances") if isinstance(data, dict) else None
    if not isinstance(instances, list) or not instances:
        raise ValueError("Pool config must contain a non-empty 'instances' array.")
    result = []
    for item in instances:
        if not isinstance(item, dict):
            continue
        if not item.get("url") or not isinstance(item.get("gpu_index"), int):
            raise ValueError("Each enabled worker requires a URL and integer gpu_index.")
        if item.get("enabled", True):
            result.append({
                "name": str(item.get("name") or f"gpu-{item['gpu_index']}"),
                "url": str(item["url"]).rstrip("/"),
                "gpu_index": int(item["gpu_index"]),
            })
    if not result:
        raise ValueError("No enabled ComfyUI workers were configured.")
    return result


def _device_from_system_stats(stats: dict[str, Any]) -> dict[str, Any] | None:
    system = stats.get("system") if isinstance(stats.get("system"), dict) else {}
    devices = system.get("devices") or stats.get("devices") or []
    return devices[0] if isinstance(devices, list) and devices and isinstance(devices[0], dict) else None


def worker_status(worker: dict[str, Any], nvidia_samples: list[dict[str, Any]]) -> dict[str, Any]:
    api = ComfyAPI(worker["url"])
    try:
        stats = api.system_stats()
        api_error = None
    except ComfyAPIError as exc:
        stats, api_error = {}, str(exc)

    row = next((sample for sample in nvidia_samples if sample.get("index") == worker["gpu_index"]), None)
    if row:
        total = row.get("memory_total_bytes")
        used = row.get("memory_used_bytes")
        free = max(0, int(total) - int(used)) if total is not None and used is not None else None
        name = row.get("name")
        source = "nvidia-smi host device inventory"
    else:
        total = free = name = None
        source = "unknown"

    device = _device_from_system_stats(stats)
    if device:
        if isinstance(device.get("vram_free"), (int, float)):
            free = int(device["vram_free"])
            source = "ComfyUI /system_stats"
        if isinstance(device.get("vram_total"), (int, float)):
            total = int(device["vram_total"])
        name = device.get("name") or name

    try:
        queue = api.queue()
        depth = len(queue.get("queue_running", [])) + len(queue.get("queue_pending", []))
    except ComfyAPIError:
        depth = 1_000_000

    return {
        "name": worker["name"],
        "url": worker["url"],
        "gpu_index": worker["gpu_index"],
        "gpu_name": name,
        "free_vram_bytes": free,
        "total_vram_bytes": total,
        "free_vram_gib": round(free / (1024 ** 3), 2) if free is not None else None,
        "queue_depth": depth,
        "memory_source": source,
        "available": api_error is None,
        "error": api_error,
    }


def choose_worker(
    statuses: list[dict[str, Any]],
    min_free_vram_gib: float,
    require_idle: bool = False,
) -> dict[str, Any]:
    eligible = [
        item for item in statuses
        if item.get("available")
        and item.get("free_vram_gib") is not None
        and item["free_vram_gib"] >= min_free_vram_gib
        and (not require_idle or item.get("queue_depth", 0) == 0)
    ]
    if not eligible:
        raise RuntimeError(f"No reachable worker has at least {min_free_vram_gib:.2f} GiB free VRAM.")
    return min(
        eligible,
        key=lambda item: (
            int(item.get("queue_depth") or 0),
            -float(item.get("free_vram_gib") or 0),
        ),
    )


def submit_workflow(worker: dict[str, Any], prompt: dict[str, Any]) -> str:
    return ComfyAPI(worker["url"]).submit(prompt, str(uuid.uuid4()))


def build_launch_plan(comfyui_root: Path, port_base: int = 8188) -> list[str]:
    snapshot = detect_hardware()
    devices = [
        device for device in snapshot.get("gpus", [])
        if device.get("backend") == "cuda"
        and device.get("pytorch_arch_support") != "not-listed"
    ]
    main = comfyui_root.expanduser().resolve() / "main.py"
    if not main.is_file():
        raise FileNotFoundError(f"ComfyUI main.py was not found: {main}")
    if not devices:
        raise RuntimeError("No compatible NVIDIA CUDA devices were detected.")
    return [
        f'"{sys.executable}" "{main}" --cuda-device {int(device["index"])} --port {port_base + offset}'
        for offset, device in enumerate(devices)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan-launch")
    plan.add_argument("--comfyui", type=Path, required=True)
    plan.add_argument("--port-base", type=int, default=8188)

    dispatch = sub.add_parser("dispatch")
    dispatch.add_argument("--pool", type=Path, required=True)
    dispatch.add_argument("--workflow", type=Path, required=True)
    dispatch.add_argument("--min-free-vram-gib", type=float, default=4.0)
    dispatch.add_argument("--require-idle", action="store_true")
    dispatch.add_argument("--wait", action="store_true")
    dispatch.add_argument("--poll-interval", type=float, default=1.0)
    dispatch.add_argument("--timeout", type=float, default=3600)
    dispatch.add_argument("--output", type=Path, default=Path("flash-dispatch-result.json"))

    status = sub.add_parser("status")
    status.add_argument("--pool", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "plan-launch":
            for command in build_launch_plan(args.comfyui, args.port_base):
                print(command)
            print("\nStart each command as a separate ComfyUI process. Each process owns one GPU.")
            return 0

        workers = load_pool(args.pool)
        samples = sample_nvidia_smi()
        statuses = [worker_status(worker, samples) for worker in workers]
        if args.command == "status":
            print(json.dumps(statuses, indent=2))
            return 0

        prompt = json.loads(args.workflow.read_text(encoding="utf-8"))
        if not isinstance(prompt, dict) or not prompt:
            parser.error("Workflow must be a non-empty ComfyUI API prompt object.")
        chosen = choose_worker(statuses, args.min_free_vram_gib, args.require_idle)
        prompt_id = submit_workflow(chosen, prompt)
        result: dict[str, Any] = {
            "selected_worker": chosen,
            "prompt_id": prompt_id,
            "submitted_at_unix": time.time(),
            "completed": False,
        }
        if args.wait:
            api = ComfyAPI(chosen["url"])
            started = time.monotonic()
            while time.monotonic() - started < args.timeout:
                history = api.history(prompt_id)
                item = history.get(prompt_id, {}) if isinstance(history, dict) else {}
                prompt_status = item.get("status", {}) if isinstance(item, dict) else {}
                if isinstance(prompt_status, dict) and prompt_status.get("completed"):
                    result["completed"] = True
                    result["status"] = prompt_status
                    break
                time.sleep(max(0.1, args.poll_interval))
            if not result["completed"]:
                result["timeout_seconds"] = args.timeout

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0 if not args.wait or result["completed"] else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
