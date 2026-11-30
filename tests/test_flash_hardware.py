import unittest

from scripts.flash_hardware import launch_flags, make_plan


class HardwarePlanningTests(unittest.TestCase):
    def snapshot(self, vram_gib, ram_gib=32, backend="cuda"):
        return {
            "accelerator_backend": backend,
            "gpus": ([{
                "total_vram_bytes": int(vram_gib * 1024 ** 3),
                "free_vram_bytes": int(vram_gib * 0.8 * 1024 ** 3),
                "name": "test GPU",
            }] if vram_gib else []),
            "ram": {
                "total_bytes": int(ram_gib * 1024 ** 3),
                "available_bytes": int(ram_gib * 0.7 * 1024 ** 3),
            },
        }

    def test_low_vram_flags_are_conservative(self):
        flags = launch_flags(self.snapshot(8))
        self.assertIn("--lowvram", flags)
        self.assertIn("--cpu-vae", flags)
        self.assertIn("--cache-none", flags)

    def test_high_vram_keeps_defaults(self):
        self.assertEqual(launch_flags(self.snapshot(24)), [])

    def test_cpu_fallback_is_explicit(self):
        self.assertEqual(launch_flags(self.snapshot(0, backend="cpu")), ["--cpu"])

    def test_unified_memory_gpu_is_not_misreported_as_cpu(self):
        self.assertEqual(launch_flags(self.snapshot(0, backend="mps")), [])

    def test_wan_five_b_notes_8gb_boundary(self):
        plan = make_plan(self.snapshot(6), "wan-ti2v-5b")
        self.assertTrue(any("8 GB" in item for item in plan["notes"]))

    def test_h3_note_distinguishes_disk_size_from_vram(self):
        plan = make_plan(self.snapshot(24), "h3-singularity-v2")
        self.assertTrue(any("not a VRAM requirement" in item for item in plan["notes"]))


if __name__ == "__main__":
    unittest.main()
