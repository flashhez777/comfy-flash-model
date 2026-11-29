import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.check_dataset import inspect_dataset


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_image(self, name="scene.jpg"):
        Image.new("RGB", (768, 512), (80, 90, 100)).save(self.root / name)

    def test_valid_image_caption_pair(self):
        self.make_image()
        (self.root / "scene.txt").write_text("a red car parked beside a lake", encoding="utf-8")
        errors, warnings, checked = inspect_dataset(self.root, 512)
        self.assertEqual(errors, [])
        self.assertEqual(checked, 1)

    def test_missing_caption_is_error(self):
        self.make_image()
        errors, _, checked = inspect_dataset(self.root, 512)
        self.assertEqual(checked, 1)
        self.assertTrue(any("Missing caption" in item for item in errors))

    def test_trigger_token_in_caption_is_warning(self):
        self.make_image()
        (self.root / "scene.txt").write_text("flashcinematic, a red car", encoding="utf-8")
        errors, warnings, _ = inspect_dataset(self.root, 512)
        self.assertEqual(errors, [])
        self.assertTrue(any("Remove the trigger token" in item for item in warnings))

    def test_missing_dataset_is_error(self):
        errors, _, checked = inspect_dataset(self.root / "missing", 512)
        self.assertEqual(checked, 0)
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
