#!/usr/bin/env python3
"""Measure a real ComfyUI API workflow and retry conservative OOM reductions.

Run one model/workflow at a time for per-model isolation. VRAM is sampled with
nvidia-smi, so the numbers are device-wide and include other GPU processes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

OOM_MARKERS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "cuda error: out of memory",
    "cudnn_status_alloc_failed",
    "failed to allocate",
    "memory allocation failure",
)


class ComfyAPIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ComfyAPI:
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ComfyAPIError(f"ComfyUI returned HTTP {exc.code}: {body[:3000]}", exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ComfyAPIError(f"Unable to reach ComfyUI at {url}: {exc}") from exc
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"raw": raw.decode("utf-8", errors="replace")[:3000]}

    def system_stats(self) -> dict[str, Any]:
        value = self.request("/system_stats")
        return value if isinstance(value, dict) else {}

    def queue(self) -> dict[str, Any]:
        value = self.request("/queue")
        return value if isinstance(value, dict) else {}

    def submit(self, prompt: dict[str, Any], client_id: str) -> str:
        value = self.request("/prompt", {"prompt": prompt, "client_id": client_id})
        if not isinstance(value, dict) or not value.get("prompt_id"):
            raise ComfyAPIError("ComfyUI /prompt did not return a prompt_id: " + json.dumps(value)[:2000])
        return str(value["prompt_id"])

    def history(self, prompt_id: str) -> dict[str, Any]:
        value = self.request("/history/" + prompt_id)
        return value if isinstance(value, dict) else {}


def is_oom(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in OOM_MARKERS)


def extract_history_status(item: dict[str, Any]) -> tuple[bool, bool, str]:
    status = item.get("status")
    if not isinstance(status, dict):
        return False, False, ""
    status_str = str(status.get("status_str", "")).casefold()
    messages = json.dumps(status.get("messages", []), ensure_ascii=False)
    if status_str in {"error", "failed"} or "execution_error" in messages:
        return True, False, messages
    if status.get("completed") or status_str in {"success", "completed"}:
        return True, True, messages
    return False, False, messages


def _round_down_multiple(value: int, multiple: int) -> int:
    return max(multiple, (value // multiple) * multiple)


def _scale_frame_count(value: int, key: str) -> int:
    reduced = max(5, int(value * 0.75))
    if key == "num_frames" and value % 4 == 1:
        reduced = max(5, ((reduced - 1) // 4) * 4 + 1)
    return min(value - 1, reduced)


def apply_oom_adjustment(prompt: dict[str, Any], stage: int) -> tuple[dict[str, Any], list[str]]:
    """Apply one cumulative, logged edit; never change sampler steps or model precision."""
    candidate = copy.deepcopy(prompt)
    changes: list[str] = []
    if stage not in {1, 2, 3, 4}:
        raise ValueError("OOM recovery stage must be 1 through 4.")

    for node in candidate.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        node_name = str(node.get("class_type", "?"))

        if stage == 1:
            value = inputs.get("batch_size")
            if isinstance(value, int) and not isinstance(value, bool) and value > 1:
                inputs["batch_size"] = 1
                changes.append(f"{node_name}: batch_size {value}->1")

        elif stage == 2:
            width, height = inputs.get("width"), inputs.get("height")
            if (
                isinstance(width, int) and not isinstance(width, bool)
                and isinstance(height, int) and not isinstance(height, bool)
                and max(width, height) >= 640
            ):
                new_width = _round_down_multiple(int(width * 0.75), 64)
                new_height = _round_down_multiple(int(height * 0.75), 64)
                if new_width < width or new_height < height:
                    inputs["width"], inputs["height"] = new_width, new_height
                    changes.append(f"{node_name}: resolution {width}x{height}->{new_width}x{new_height}")

        elif stage == 3:
            for key in ("num_frames", "frame_count", "video_frames"):
                value = inputs.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 8:
                    reduced = _scale_frame_count(value, key)
                    if reduced < value:
                        inputs[key] = reduced
                        changes.append(f"{node_name}: {key} {value}->{reduced}")

        elif stage == 4:
            for key in ("tile_size", "vae_tile_size"):
                value = inputs.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 128:
                    reduced = _round_down_multiple(int(value * 0.75), 64)
                    if reduced < value:
                        inputs[key] = reduced
                        changes.append(f"{node_name}: {key} {value}->{reduced}")

    return candidate, changes


def collect_model_files(prompt: dict[str, Any]) -> list[str]:
    found = set()
    for node in prompt.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if isinstance(inputs, dict):
            for value in inputs.values():
                if isinstance(value, str) and value.casefold().endswith(".safetensors"):
                    found.add(Path(value).name)
    return sorted(found)


def sample_nvidia_smi() -> list[dict[str, Any]]:
    query = "index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=4,
        )
        if result.returncode:
            return []
        rows = []
        for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(fields) < 7:
                continue
            row: dict[str, Any] = {"index": int(fields[0].strip()), "name": fields[1].strip()}
            for key, raw in (
                ("memory_total_mib", fields[2]),
                ("memory_used_mib", fields[3]),
                ("utilization_percent", fields[4]),
                ("temperature_c", fields[5]),
                ("power_watts", fields[6]),
            ):
                try:
                    row[key] = float(raw.strip())
                except ValueError:
                    row[key] = None
            if row["memory_used_mib"] is not None:
                row["memory_used_bytes"] = int(row["memory_used_mib"] * 1024 * 1024)
            if row["memory_total_mib"] is not None:
                row["memory_total_bytes"] = int(row["memory_total_mib"] * 1024 * 1024)
            rows.append(row)
        return rows
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def sample_system_ram() -> dict[str, Any]:
    try:
        import psutil
        memory = psutil.virtual_memory()
        return {
            "total_bytes": int(memory.total),
            "available_bytes": int(memory.available),
            "used_bytes": int(memory.used),
            "percent": float(memory.percent),
        }
    except Exception:
        return {}


def baseline_for_device(rows: list[dict[str, Any]], index: int) -> float | None:
    for row in rows:
        if row.get("index") == index:
            return row.get("memory_used_mib")
    return None


def run_once(
    api: ComfyAPI,
    prompt: dict[str, Any],
    sample_interval: float,
    poll_interval: float,
    timeout: float,
) -> dict[str, Any]:
    client_id = str(uuid.uuid4())
    baseline_gpu = sample_nvidia_smi()
    baseline_ram = sample_system_ram()
    system_before = api.system_stats()
    prompt_id = api.submit(prompt, client_id)
    started = time.monotonic()
    last_sample = 0.0
    gpu_samples: dict[int, list[dict[str, Any]]] = {}
    ram_peak = int(baseline_ram.get("used_bytes", 0) or 0)
    completed = success = False
    error_text = ""

    while time.monotonic() - started < timeout:
        now = time.monotonic()
        if now - last_sample >= sample_interval:
            for sample in sample_nvidia_smi():
                gpu_samples.setdefault(int(sample["index"]), []).append(sample)
            ram = sample_system_ram()
            ram_peak = max(ram_peak, int(ram.get("used_bytes", 0) or 0))
            last_sample = now

        history = api.history(prompt_id)
        item = history.get(prompt_id, {}) if isinstance(history, dict) else {}
        if isinstance(item, dict):
            completed, success, error_text = extract_history_status(item)
            if completed:
                break
        time.sleep(poll_interval)

    elapsed = time.monotonic() - started
    if not completed:
        error_text = error_text or f"Timed out after {timeout} seconds waiting for prompt {prompt_id}."
    after_gpu = sample_nvidia_smi()
    for sample in after_gpu:
        gpu_samples.setdefault(int(sample["index"]), []).append(sample)
    after_ram = sample_system_ram()

    device_metrics = []
    for index, samples in sorted(gpu_samples.items()):
        valid = [sample for sample in samples if sample.get("memory_used_mib") is not None]
        if not valid:
            continue
        peak = max(valid, key=lambda sample: sample.get("memory_used_mib") or 0)
        first = valid[0]
        device_metrics.append({
            "index": index,
            "name": first.get("name"),
            "baseline_used_mib": baseline_for_device(baseline_gpu, index),
            "peak_used_mib": peak.get("memory_used_mib"),
            "peak_utilization_percent": max(
                (sample.get("utilization_percent") or 0 for sample in valid), default=0
            ),
            "peak_temperature_c": max(
                (sample.get("temperature_c") or 0 for sample in valid), default=0
            ),
            "samples": len(valid),
        })

    return {
        "prompt_id": prompt_id,
        "success": bool(completed and success),
        "completed": completed,
        "elapsed_seconds": round(elapsed, 3),
        "oom": is_oom(error_text),
        "error": error_text[-6000:] if error_text else None,
        "system_stats_before": system_before,
        "system_stats_after": api.system_stats(),
        "baseline_gpu": baseline_gpu,
        "final_gpu": after_gpu,
        "gpu_metrics": device_metrics,
        "baseline_system_ram": baseline_ram,
        "final_system_ram": after_ram,
        "peak_system_ram_used_bytes": ram_peak,
    }


def benchmark_workflow(
    server: str,
    prompt: dict[str, Any],
    model_label: str,
    runs: int = 1,
    max_oom_retries: int = 4,
    sample_interval: float = 0.5,
    poll_interval: float = 0.5,
    timeout: float = 3600,
    retry_cooldown: float = 2.0,
) -> dict[str, Any]:
    api = ComfyAPI(server)
    model_files = collect_model_files(prompt)
    attempts: list[dict[str, Any]] = []
    successful_runs = 0

    for run_index in range(1, runs + 1):
        active_prompt = copy.deepcopy(prompt)
        mutations: list[str] = []
        for attempt_index in range(max_oom_retries + 1):
            try:
                result = run_once(api, active_prompt, sample_interval, poll_interval, timeout)
            except ComfyAPIError as exc:
                result = {
                    "success": False,
                    "completed": True,
                    "oom": is_oom(str(exc)),
                    "error": str(exc),
                    "elapsed_seconds": 0.0,
                    "gpu_metrics": [],
                }
            result.update({
                "run_index": run_index,
                "attempt_index": attempt_index,
                "model_label": model_label,
                "model_files": model_files,
                "oom_recovery_mutations": list(mutations),
            })
            attempts.append(result)
            if result.get("success"):
                successful_runs += 1
                break
            if not result.get("oom") or attempt_index >= max_oom_retries:
                break

            adjusted, changes = apply_oom_adjustment(active_prompt, attempt_index + 1)
            if not changes:
                result["recovery_stopped_reason"] = (
                    "No safe batch/resolution/frame/tile fields were found in this API workflow."
                )
                break
            active_prompt = adjusted
            mutations.extend(changes)
            print(
                f"OOM on run {run_index}; retry {attempt_index + 1}/{max_oom_retries}: "
                + "; ".join(changes),
                flush=True,
            )
            time.sleep(max(0.0, retry_cooldown))

    successful = [item for item in attempts if item.get("success")]
    durations = [float(item.get("elapsed_seconds", 0.0)) for item in successful]
    return {
        "kind": "comfy-flash-real-workflow-benchmark",
        "server": server,
        "model_label": model_label,
        "model_files": model_files,
        "requested_runs": runs,
        "successful_runs": successful_runs,
        "attempts": len(attempts),
        "success_rate": round(successful_runs / runs, 4),
        "average_success_seconds": round(sum(durations) / len(durations), 3) if durations else None,
        "min_success_seconds": round(min(durations), 3) if durations else None,
        "max_success_seconds": round(max(durations), 3) if durations else None,
        "memory_scope": "nvidia-smi device-wide memory; includes other processes and is not isolated to ComfyUI tensors",
        "model_scope": "workflow-level measurement; isolate one model per workflow for per-model peak measurements",
        "aimdo_note": "Native ComfyUI/AIMDO paging is included in end-to-end run timing; no second allocator is installed.",
        "attempt_results": attempts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--workflow", type=Path, required=True, help="ComfyUI API-format prompt JSON")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-oom-retries", type=int, default=4)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--retry-cooldown", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("flash-model-benchmark.json"))
    args = parser.parse_args()

    if args.runs < 1 or args.max_oom_retries < 0:
        parser.error("--runs must be positive and --max-oom-retries cannot be negative.")
    try:
        prompt = json.loads(args.workflow.read_text(encoding="utf-8"))
        if not isinstance(prompt, dict) or not prompt:
            parser.error("Workflow must be a non-empty ComfyUI API prompt object.")
        result = benchmark_workflow(
            args.server, prompt, args.model_label,
            runs=args.runs,
            max_oom_retries=args.max_oom_retries,
            sample_interval=args.sample_interval,
            poll_interval=args.poll_interval,
            timeout=args.timeout,
            retry_cooldown=args.retry_cooldown,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary = {key: value for key, value in result.items() if key != "attempt_results"}
        print(json.dumps(summary, indent=2))
        print(f"Detailed benchmark report: {args.output}")
        return 0 if result["successful_runs"] == args.runs else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
