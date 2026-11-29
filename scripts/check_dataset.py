#!/usr/bin/env python3
"""Validate image/caption pairs for Comfy-Flash-Model training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: python -m pip install Pillow") from exc

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inspect_dataset(root: Path, min_side: int) -> tuple[list[str], list[str], int]:
    errors: list[str] = []
    warnings: list[str] = []
    checked = 0

    if not root.exists() or not root.is_dir():
        return [f"Dataset directory does not exist or is not a directory: {root}"], [], 0

    images = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        errors.append(f"No supported images found directly inside: {root}")
        return errors, warnings, checked

    for image_path in images:
        checked += 1
        caption_path = image_path.with_suffix(".txt")
        if not caption_path.is_file():
            errors.append(f"Missing caption sidecar: {caption_path.name}")
            continue
        try:
            caption = caption_path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            errors.append(f"Cannot read {caption_path.name}: {exc}")
            continue
        if not caption:
            errors.append(f"Caption is empty: {caption_path.name}")
        if "flashcinematic" in caption.lower():
            warnings.append(f"Remove the trigger token from {caption_path.name}; the training config adds it automatically.")
        try:
            with Image.open(image_path) as im:
                im.verify()
            with Image.open(image_path) as im:
                width, height = im.size
                if min(width, height) < min_side:
                    warnings.append(f"Low resolution ({width}x{height}): {image_path.name}")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"Unreadable image {image_path.name}: {exc}")

    image_stems = {p.stem for p in images}
    for caption_path in sorted(root.glob("*.txt")):
        if caption_path.stem not in image_stems:
            warnings.append(f"Caption has no matching image: {caption_path.name}")

    if len(images) < 30:
        warnings.append(f"Only {len(images)} images found. A broader 30–100 image starting set is recommended.")
    return errors, warnings, checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing images and matching .txt captions")
    parser.add_argument("--min-side", type=int, default=512, help="Warn below this image side length (default: 512)")
    args = parser.parse_args()

    errors, warnings, checked = inspect_dataset(args.dataset, args.min_side)
    print(f"Checked images: {checked}")
    for item in warnings:
        print(f"WARNING: {item}")
    for item in errors:
        print(f"ERROR: {item}")
    if errors:
        print(f"Dataset validation failed: {len(errors)} error(s), {len(warnings)} warning(s).")
        return 1
    print(f"Dataset validation passed: {checked} image(s), {len(warnings)} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
