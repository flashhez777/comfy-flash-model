import unittest

from scripts.flash_hardware import (
    classify_nvidia_gpu,
    launch_flags,
    _wheel_arch_support,
    make_plan,
    memory_tier,
)


GIB = 1024 ** 3


def gpu(index, name, vram, free, capability, arch="native-sass", backend="cuda"):
    item = {
        "index": index,
        "name": name,
        "backend": backend,
        "total_vram_bytes": int(vram * GIB),
        "free_vram_bytes": int(free * GIB),
        "pytorch_arch_support": arch,
    }
    if backend == "cuda":
        item.update(classify_nvidia_gpu(name, capability))
    return item


class NvidiaGenerationTests(unittest.TestCase):
    def test_pytorch_binary_and_ptx_architecture_compatibility(self):
        self.assertEqual(_wheel_arch_support("8.6", ["sm_86"]), "native-sass")
        self.assertEqual(_wheel_arch_support("8.9", ["sm_86"]), "binary-compatible-sass")
        self.assertEqual(_wheel_arch_support("8.0", ["sm_86"]), "not-listed")
        self.assertEqual(_wheel_arch_support("12.0", ["compute_86"]), "ptx-jit")
        self.assertEqual(_wheel_arch_support("12.0", ["sm_89"]), "not-listed")

    def test_rtx_20_turing(self):
        item = classify_nvidia_gpu("NVIDIA GeForce RTX 2080 Ti", "7.5")
        self.assertEqual(item["rtx_series"], 20)
        self.assertEqual(item["nvidia_architecture"], "Turing")
        self.assertFalse(item["supports_native_bf16"])
        self.assertFalse(item["supports_fp8_weight_formats"])

    def test_rtx_30_ampere(self):
        item = classify_nvidia_gpu("NVIDIA GeForce RTX 3090", "8.6")
        self.assertEqual(item["rtx_series"], 30)
        self.assertEqual(item["nvidia_architecture"], "Ampere")
        self.assertTrue(item["supports_native_bf16"])
        self.assertFalse(item["supports_fp8_weight_formats"])

    def test_rtx_40_ada(self):
        item = classify_nvidia_gpu("NVIDIA GeForce RTX 4090", "8.9")
        self.assertEqual(item["rtx_series"], 40)
        self.assertEqual(item["nvidia_architecture"], "Ada Lovelace")
        self.assertTrue(item["supports_fp8_weight_formats"])

    def test_rtx_50_blackwell(self):
        item = classify_nvidia_gpu("NVIDIA GeForce RTX 5090", "12.0")
        self.assertEqual(item["rtx_series"], 50)
        self.assertEqual(item["nvidia_architecture"], "Blackwell")
        self.assertEqual(item["tensor_core_generation"], 5)
        self.assertTrue(item["supports_native_bf16"])
        self.assertTrue(item["supports_fp8_weight_formats"])

    def test_professional_rtx_5000_ada_not_misclassified_as_geforce_50(self):
        item = classify_nvidia_gpu("NVIDIA RTX 5000 Ada Generation", "8.9")
        self.assertIsNone(item["rtx_series"])
        self.assertEqual(item["nvidia_architecture"], "Ada Lovelace")

    def test_architecture_uses_compute_capability_before_name(self):
        item = classify_nvidia_gpu("NVIDIA GeForce RTX 5090", "8.9")
        self.assertEqual(item["rtx_series"], 50)
        self.assertEqual(item["nvidia_architecture"], "Ada Lovelace")


class MemoryTierTests(unittest.TestCase):
    def test_all_vram_buckets(self):
        cases = [
            (2, "under-4-GiB"),
            (4, "4-to-6-GiB"),
            (6, "6-to-8-GiB"),
            (8, "8-to-12-GiB"),
            (12, "12-to-16-GiB"),
            (16, "16-to-24-GiB"),
            (24, "24-to-32-GiB"),
            (32, "32-to-48-GiB"),
            (48, "48-GiB-or-more"),
        ]
        for amount, expected in cases:
            with self.subTest(amount=amount):
                self.assertEqual(memory_tier(amount * GIB), expected)

    def test_unknown_memory(self):
        self.assertEqual(memory_tier(None), "unknown")
        self.assertEqual(memory_tier(0), "unknown")


class MultiGpuPlanningTests(unittest.TestCase):
    def snapshot(self, devices, ram_gib=64, backend="cuda", os_name="Linux"):
        return {
            "os": os_name,
            "accelerator_backend": backend,
            "gpus": devices,
            "ram": {
                "total_bytes": int(ram_gib * GIB),
                "available_bytes": int(ram_gib * 0.7 * GIB),
            },
            "pytorch": {
                "pytorch_version": "2.15.0",
                "cuda_runtime_version": "13.2",
                "torch_cuda_arch_list": ["sm_75", "sm_86", "sm_89", "sm_120"],
            },
        }

    def test_single_gpu_primary(self):
        device = gpu(0, "NVIDIA GeForce RTX 2060", 6, 5, "7.5")
        plan = make_plan(self.snapshot([device]), "wan-ti2v-5b")
        self.assertEqual(plan["primary_gpu_index"], 0)
        self.assertEqual(plan["primary_vram_gib"], 6)
        self.assertTrue(any("less than 8" in x for x in plan["warnings"]))

    def test_every_generation_mixed_in_one_machine(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 2080 Ti", 11, 8, "7.5"),
            gpu(1, "NVIDIA GeForce RTX 3090", 24, 21, "8.6"),
            gpu(2, "NVIDIA GeForce RTX 4090", 24, 18, "8.9"),
            gpu(3, "NVIDIA GeForce RTX 5090", 32, 29, "12.0"),
        ]
        plan = make_plan(self.snapshot(devices), "wan-ti2v-5b")
        self.assertEqual(plan["gpu_count"], 4)
        self.assertEqual(plan["primary_gpu_index"], 3)
        self.assertEqual(plan["compatible_cuda_device_ids"], [0, 1, 2, 3])
        self.assertIn("--cuda-device", plan["suggested_comfyui_flags"])
        self.assertIn("--default-device", plan["suggested_comfyui_flags"])
        self.assertIn("not pooled", plan["notes"][0])

    def test_different_vram_cards_are_not_summed_for_fit(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 3060", 12, 10, "8.6"),
            gpu(1, "NVIDIA GeForce RTX 4070", 12, 8, "8.9"),
            gpu(2, "NVIDIA GeForce RTX 5090", 32, 2, "12.0"),
        ]
        plan = make_plan(self.snapshot(devices), "wan-ti2v-5b")
        self.assertEqual(plan["aggregate_physical_vram_gib_information_only"], 56)
        self.assertEqual(plan["primary_gpu_index"], 0)
        self.assertEqual(plan["primary_vram_gib"], 12)

    def test_architecture_missing_from_torch_wheel_is_excluded(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 5090", 32, 28, "12.0", arch="not-listed"),
            gpu(1, "NVIDIA GeForce RTX 4090", 24, 20, "8.9", arch="native-sass"),
        ]
        plan = make_plan(self.snapshot(devices), "wan-ti2v-5b")
        self.assertEqual(plan["primary_gpu_index"], 1)
        self.assertEqual(plan["excluded_cuda_device_ids"], [0])
        self.assertEqual(plan["compatible_cuda_device_ids"], [1])
        self.assertTrue(any("does not list" in x for x in plan["warnings"]))

    def test_mixed_gpu_uses_supported_ids_when_one_card_is_excluded(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 5090", 32, 28, "12.0", arch="not-listed"),
            gpu(1, "NVIDIA GeForce RTX 3090", 24, 20, "8.6"),
        ]
        flags = launch_flags(self.snapshot(devices))
        self.assertIn("--cuda-device", flags)
        self.assertIn("1", flags)
        self.assertNotIn("all", flags)

    def test_supported_gpu_zero_is_not_exposed_with_unsupported_gpu_one(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 4090", 24, 20, "8.9"),
            gpu(1, "NVIDIA GeForce RTX 5090", 32, 28, "12.0", arch="not-listed"),
        ]
        flags = launch_flags(self.snapshot(devices))
        self.assertEqual(flags[:4], ["--cuda-device", "0", "--default-device", "0"])
        self.assertNotIn("all", flags)

    def test_all_generation_pairs_and_vram_capacity_pairs(self):
        models = [
            ("NVIDIA GeForce RTX 2060", "7.5"),
            ("NVIDIA GeForce RTX 3060", "8.6"),
            ("NVIDIA GeForce RTX 4060", "8.9"),
            ("NVIDIA GeForce RTX 5060", "12.0"),
        ]
        capacities = (4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 80)
        for left_name, left_cc in models:
            for right_name, right_cc in models:
                for left_vram in capacities:
                    for right_vram in capacities:
                        with self.subTest(
                            left=left_name, right=right_name,
                            left_vram=left_vram, right_vram=right_vram,
                        ):
                            devices = [
                                gpu(0, left_name, left_vram, max(1, left_vram - 1), left_cc),
                                gpu(1, right_name, right_vram, max(1, right_vram - 1), right_cc),
                            ]
                            plan = make_plan(self.snapshot(devices), "wan-ti2v-5b")
                            self.assertIn(plan["primary_gpu_index"], (0, 1))
                            self.assertEqual(
                                plan["aggregate_physical_vram_gib_information_only"],
                                left_vram + right_vram,
                            )
                            expected = max(
                                (devices[0], devices[1]),
                                key=lambda item: (
                                    item["free_vram_bytes"],
                                    item["total_vram_bytes"],
                                    int(item["compute_capability"].split(".")[0]) * 10
                                    + int(item["compute_capability"].split(".")[1]),
                                    -item["index"],
                                ),
                            )
                            self.assertEqual(plan["primary_gpu_index"], expected["index"])
                            self.assertEqual(plan["primary_vram_gib"], expected["total_vram_bytes"] / GIB)

    def test_manual_primary_device_override(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 3090", 24, 20, "8.6"),
            gpu(1, "NVIDIA GeForce RTX 4090", 24, 15, "8.9"),
        ]
        plan = make_plan(self.snapshot(devices), "wan-ti2v-5b", primary_index=0)
        self.assertEqual(plan["primary_gpu_index"], 0)

    def test_bad_manual_gpu_index_is_rejected(self):
        devices = [gpu(0, "NVIDIA GeForce RTX 4090", 24, 20, "8.9")]
        with self.assertRaises(ValueError):
            make_plan(self.snapshot(devices), "wan-ti2v-5b", primary_index=5)

    def test_unified_memory_gpu_is_not_misreported_as_cpu(self):
        self.assertEqual(launch_flags(self.snapshot([], backend="mps")), [])

    def test_cpu_fallback_is_explicit(self):
        self.assertEqual(launch_flags(self.snapshot([], backend="cpu")), ["--cpu"])

    def test_low_memory_uses_current_dynamic_vram_friendly_flags(self):
        device = gpu(0, "NVIDIA GeForce RTX 2060", 6, 3, "7.5")
        flags = launch_flags(self.snapshot([device]))
        self.assertIn("--cpu-vae", flags)
        self.assertIn("--cache-none", flags)
        self.assertNotIn("--lowvram", flags)

    def test_windows_multi_gpu_exposes_all_devices(self):
        devices = [
            gpu(0, "NVIDIA GeForce RTX 3060", 12, 10, "8.6"),
            gpu(1, "NVIDIA GeForce RTX 4070", 12, 8, "8.9"),
        ]
        flags = launch_flags(self.snapshot(devices, os_name="Windows"))
        self.assertIn("--cuda-device", flags)
        self.assertIn("all", flags)
        self.assertIn("--default-device", flags)

    def test_h3_disk_size_is_not_runtime_vram(self):
        device = gpu(0, "NVIDIA GeForce RTX 4090", 24, 20, "8.9")
        plan = make_plan(self.snapshot([device]), "h3-singularity-v2")
        self.assertTrue(any("not a runtime VRAM requirement" in item for item in plan["notes"]))


if __name__ == "__main__":
    unittest.main()
