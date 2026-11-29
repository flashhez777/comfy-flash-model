import json
import tempfile
import unittest
from pathlib import Path
from scripts.install_flash_omni_models import install_asset, load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "flash_omni_models.json"

class FlashOmniManifestTests(unittest.TestCase):
    def test_manifest_profiles_reference_valid_assets(self):
        data = load_manifest(MANIFEST)
        self.assertIn("h3-singularity-v2", data["profiles"])
        self.assertIn("wan-ti2v-5b", data["profiles"])
        for ids in data["profiles"].values():
            self.assertTrue(ids)
            self.assertTrue(set(ids).issubset(data["assets"]))

    def test_h3_profile_includes_required_asset_types(self):
        data = load_manifest(MANIFEST)
        ids = data["profiles"]["h3-singularity-v2"]
        targets = {data["assets"][asset_id]["target"] for asset_id in ids}
        self.assertEqual(targets, {"diffusion_models", "text_encoders", "vae"})

    def test_unknown_asset_reference_is_rejected(self):
        bad = {"assets":{"ok":{"repo_id":"org/model","filename":"weights.safetensors","target":"vae"}},
               "profiles":{"broken":["not-present"]}}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.json"
            path.write_text(json.dumps(bad),encoding="utf-8")
            with self.assertRaises(ValueError): load_manifest(path)

    def test_dry_run_does_not_download(self):
        asset={"repo_id":"unit/test-model","filename":"fake_model.safetensors","target":"diffusion_models"}
        with tempfile.TemporaryDirectory() as tmp:
            result=install_asset("fake",asset,Path(tmp),token=None,force=False,dry_run=True)
            self.assertEqual(result["status"],"dry-run")
            self.assertFalse(Path(result["path"]).exists())

if __name__ == "__main__":
    unittest.main()
