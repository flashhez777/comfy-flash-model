import json
import tempfile
import unittest
from pathlib import Path

from scripts.flash_benchmark import (
    apply_oom_adjustment,
    collect_model_files,
    extract_history_status,
    is_oom,
)
from scripts.flash_dispatcher import choose_worker, load_pool
from scripts.flashcuda import architecture_string, validate_toolchain, version_tuple
from scripts.flashpytorch import (
    inspect_aimdo,
    precision_recommendation,
    safe_optimization_plan,
)


class FlashBenchmarkRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.prompt = {
            "1": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 1024, "height": 768, "batch_size": 4},
            },
            "2": {
                "class_type": "WanImageToVideo",
                "inputs": {"num_frames": 81},
            },
            "3": {
                "class_type": "VAEDecodeTiled",
                "inputs": {"tile_size": 512, "vae_tile_size": 512},
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "flash-model.safetensors"},
            },
        }

    def test_batch_size_recovery_is_conservative(self):
        changed, edits = apply_oom_adjustment(self.prompt, 1)
        self.assertEqual(changed["1"]["inputs"]["batch_size"], 1)
        self.assertEqual(self.prompt["1"]["inputs"]["batch_size"], 4)
        self.assertEqual(len(edits), 1)
        self.assertNotIn("steps", json.dumps(changed))

    def test_resolution_recovery_scales_to_64_multiple(self):
        changed, edits = apply_oom_adjustment(self.prompt, 2)
        width = changed["1"]["inputs"]["width"]
        height = changed["1"]["inputs"]["height"]
        self.assertEqual(width % 64, 0)
        self.assertEqual(height % 64, 0)
        self.assertLess(width, 1024)
        self.assertLess(height, 768)
        self.assertEqual(len(edits), 1)

    def test_frame_recovery_preserves_wan_four_n_plus_one(self):
        changed, edits = apply_oom_adjustment(self.prompt, 3)
        frames = changed["2"]["inputs"]["num_frames"]
        self.assertLess(frames, 81)
        self.assertEqual(frames % 4, 1)
        self.assertEqual(len(edits), 1)

    def test_tile_recovery_only_changes_existing_tile_fields(self):
        changed, edits = apply_oom_adjustment(self.prompt, 4)
        self.assertLess(changed["3"]["inputs"]["tile_size"], 512)
        self.assertLess(changed["3"]["inputs"]["vae_tile_size"], 512)
        self.assertEqual(self.prompt["3"]["inputs"]["tile_size"], 512)
        self.assertEqual(len(edits), 2)

    def test_no_unknown_parameter_mutation(self):
        changed, edits = apply_oom_adjustment(
            {"1": {"class_type": "Unknown", "inputs": {"steps": 50}}}, 1
        )
        self.assertEqual(changed["1"]["inputs"]["steps"], 50)
        self.assertEqual(edits, [])

    def test_model_files_are_discovered(self):
        self.assertEqual(collect_model_files(self.prompt), ["flash-model.safetensors"])

    def test_oom_detection(self):
        self.assertTrue(is_oom("CUDA out of memory while allocating tensor"))
        self.assertTrue(is_oom("CUDNN_STATUS_ALLOC_FAILED"))
        self.assertFalse(is_oom("invalid workflow node"))

    def test_history_success_and_error(self):
        completed, success, _ = extract_history_status({
            "status": {"status_str": "success", "completed": True, "messages": []}
        })
        self.assertTrue(completed)
        self.assertTrue(success)
        completed, success, message = extract_history_status({
            "status": {
                "status_str": "error",
                "completed": True,
                "messages": [["execution_error", {"exception_message": "CUDA out of memory"}]],
            }
        })
        self.assertTrue(completed)
        self.assertFalse(success)
        self.assertIn("out of memory", message)


class FlashDispatcherTests(unittest.TestCase):
    def test_selects_worker_with_least_queue_then_highest_free_memory(self):
        statuses = [
            {"name": "a", "available": True, "free_vram_gib": 22.0, "queue_depth": 2},
            {"name": "b", "available": True, "free_vram_gib": 15.0, "queue_depth": 0},
            {"name": "c", "available": True, "free_vram_gib": 18.0, "queue_depth": 0},
        ]
        self.assertEqual(choose_worker(statuses, 8.0)["name"], "c")

    def test_rejects_insufficient_worker_memory(self):
        statuses = [
            {"name": "a", "available": True, "free_vram_gib": 3.0, "queue_depth": 0},
            {"name": "b", "available": False, "free_vram_gib": 40.0, "queue_depth": 0},
        ]
        with self.assertRaises(RuntimeError):
            choose_worker(statuses, 4.0)

    def test_require_idle_filters_queued_workers(self):
        statuses = [
            {"name": "a", "available": True, "free_vram_gib": 24.0, "queue_depth": 1},
            {"name": "b", "available": True, "free_vram_gib": 12.0, "queue_depth": 0},
        ]
        self.assertEqual(choose_worker(statuses, 8.0, require_idle=True)["name"], "b")

    def test_pool_file_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pool.json"
            path.write_text(json.dumps({
                "instances": [
                    {"name": "gpu0", "url": "http://127.0.0.1:8188", "gpu_index": 0},
                    {"name": "disabled", "url": "http://127.0.0.1:8189", "gpu_index": 1, "enabled": False},
                ]
            }), encoding="utf-8")
            pool = load_pool(path)
            self.assertEqual(len(pool), 1)
            self.assertEqual(pool[0]["gpu_index"], 0)


class FlashCudaToolchainTests(unittest.TestCase):
    def test_version_parser(self):
        self.assertEqual(version_tuple("release 12.8, V12.8.93"), (12, 8, 93))
        self.assertIsNone(version_tuple("unknown"))

    def test_architecture_union_for_mixed_cards(self):
        devices = [
            {"index": 0, "compute_capability": "7.5"},
            {"index": 1, "compute_capability": "8.6"},
            {"index": 2, "compute_capability": "8.9"},
            {"index": 3, "compute_capability": "12.0"},
        ]
        self.assertEqual(architecture_string(devices, 0, True), "7.5;8.6;8.9;12.0")
        self.assertEqual(architecture_string(devices, 2, False), "8.9")

    def test_blackwell_rejects_old_runtime_and_compiler(self):
        with self.assertRaises(RuntimeError):
            validate_toolchain("12.0", "12.4", (12, 8))
        with self.assertRaises(RuntimeError):
            validate_toolchain("12.0", "12.8", (12, 4))

    def test_blackwell_accepts_cuda_12_8_toolchain(self):
        self.assertEqual(validate_toolchain("12.0", "12.8", (12, 8)), [])

    def test_turing_without_nvcc_returns_actionable_warning(self):
        warnings = validate_toolchain("7.5", "12.8", None)
        self.assertTrue(any("nvcc" in warning for warning in warnings))


class FlashPyTorchPlanningTests(unittest.TestCase):
    def test_turing_uses_fp16_baseline(self):
        result = precision_recommendation({
            "name": "RTX 2080 Ti",
            "compute_capability": "7.5",
            "nvidia_architecture": "Turing",
        })
        self.assertEqual(result["preferred_inference_dtype"], "float16")
        self.assertFalse(result["bf16"])
        self.assertFalse(result["fp8"])

    def test_ampere_uses_bf16_capable_path_without_forcing_fp8(self):
        result = precision_recommendation({
            "name": "RTX 3090",
            "compute_capability": "8.6",
            "nvidia_architecture": "Ampere",
        })
        self.assertEqual(result["preferred_inference_dtype"], "bfloat16")
        self.assertTrue(result["bf16"])
        self.assertFalse(result["fp8"])

    def test_blackwell_can_test_fp8_but_does_not_force_it(self):
        result = precision_recommendation({
            "name": "RTX 5090",
            "compute_capability": "12.0",
            "nvidia_architecture": "Blackwell",
        })
        self.assertTrue(result["fp8"])
        self.assertEqual(result["preferred_inference_dtype"], "bfloat16")

    def test_safe_plan_uses_runtime_precision_and_tf32(self):
        result = safe_optimization_plan(
            {"name": "RTX 4090", "compute_capability": "8.9", "nvidia_architecture": "Ada Lovelace"},
            {"pytorch_version": "2.8.0", "cuda_runtime_version": "12.8"},
        )
        self.assertTrue(result["tf32_for_float32_matmul"])
        self.assertEqual(result["float32_matmul_precision"], "high")

    def test_aimdo_cuda_runtime_compatibility_is_reported(self):
        result = inspect_aimdo(
            {"pytorch_version": "2.8.0", "cuda_runtime_version": "12.8"},
            "cuda",
        )
        self.assertTrue(result["torch_version_ok"])
        self.assertTrue(result["runtime_ok"])
        self.assertIn("allocator", result["integration"])


if __name__ == "__main__":
    unittest.main()
