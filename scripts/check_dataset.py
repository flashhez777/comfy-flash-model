#!/usr/bin/env python3
"""Validate image/caption pairs before spending time or GPU memory on training."""
from __future__ import annotations

import argparse
import hashlib
import sys
import warnings as python_warnings
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
    from PIL.Image import DecompressionBombError
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: python -m pip install Pillow") from exc

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGE_PIXELS = 120_000_000


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(
    root: Path,
    min_side: int,
    recursive: bool = False,
) -> tuple[list[str], list[str], int]:
    errors: list[str] = []
    notices: list[str] = []
    checked = 0

    if min_side < 1:
        return ["Minimum image side must be a positive integer."], [], 0
    if not root.exists() or not root.is_dir():
        return [f"Dataset directory does not exist or is not a directory: {root}"], [], 0

    candidates = root.rglob("*") if recursive else root.iterdir()
    images = sorted(
        path for path in candidates
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        return [f"No supported images found inside: {root}"], [], 0

    seen_hashes: dict[str, str] = {}
    image_stems: set[Path] = set()
    for image_path in images:
        checked += 1
        relative = image_path.relative_to(root)
        caption_path = image_path.with_suffix(".txt")
        image_stems.add(relative.with_suffix(""))

        if not caption_path.is_file():
            errors.append(f"Missing caption sidecar: {caption_path.relative_to(root)}")
            continue
        try:
            caption = caption_path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            errors.append(f"Cannot read {caption_path.relative_to(root)}: {exc}")
            continue
        if not caption:
            errors.append(f"Caption is empty: {caption_path.relative_to(root)}")
        if "flashcinematic" in caption.casefold():
            notices.append(
                f"Remove the trigger token from {caption_path.relative_to(root)}; "
                "the training config adds it automatically."
            )

        try:
            image_hash = _hash_file(image_path)
            previous = seen_hashes.get(image_hash)
            if previous:
                notices.append(
                    f"Duplicate image content: {relative} matches {previous}."
                )
            else:
                seen_hashes[image_hash] = str(relative)

            with python_warnings.catch_warnings():
                python_warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
                    if width < 1 or height < 1:
                        errors.append(f"Invalid image dimensions: {relative}")
                    elif min(width, height) < min_side:
                        notices.append(
                            f"Low resolution ({width}x{height}): {relative}"
                        )
                    if width * height > MAX_IMAGE_PIXELS:
                        errors.append(
                            f"Image is too large ({width}x{height}, over {MAX_IMAGE_PIXELS:,} pixels): {relative}"
                        )
        except (UnidentifiedImageError, DecompressionBombError, Image.DecompressionBombWarning,
                OSError, ValueError) as exc:
            errors.append(f"Unreadable or unsafe image {relative}: {exc}")

    caption_files = root.rglob("*.txt") if recursive else root.glob("*.txt")
    for caption_path in sorted(caption_files):
        relative_stem = caption_path.relative_to(root).with_suffix("")
        if relative_stem not in image_stems:
            notices.append(f"Caption has no matching image: {caption_path.relative_to(root)}")

    if len(images) < 30:
        notices.append(
            f"Only {len(images)} images found. A varied, rights-cleared 30–100 image starting set is recommended."
        )
    return errors, notices, checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing images and matching .txt captions")
    parser.add_argument("--min-side", type=int, default=512, help="Warn below this image side length (default: 512)")
    parser.add_argument("--recursive", action="store_true", help="Inspect nested folders as well")
    args = parser.parse_args()

    errors, notices, checked = inspect_dataset(args.dataset, args.min_side, args.recursive)
    print(f"Checked images: {checked}")
    for item in notices:
        print(f"WARNING: {item}")
    for item in errors:
        print(f"ERROR: {item}")
    if errors:
        print(f"Dataset validation failed: {len(errors)} error(s), {len(notices)} warning(s).")
        return 1
    print(f"Dataset validation passed: {checked} image(s), {len(notices)} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
