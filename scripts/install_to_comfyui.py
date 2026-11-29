#!/usr/bin/env python3
"""Install a trained Comfy-Flash-Model LoRA into a ComfyUI models/loras folder."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lora", type=Path, help="Path to a trained .safetensors LoRA")
    parser.add_argument("--comfyui", type=Path, required=True, help="Root directory of the ComfyUI installation")
    parser.add_argument("--name", default=None, help="Optional destination filename")
    args = parser.parse_args()

    source = args.lora.expanduser().resolve()
    root = args.comfyui.expanduser().resolve()
    destination_dir = root / "models" / "loras"
    if not source.is_file():
        print(f"ERROR: LoRA file not found: {source}", file=sys.stderr)
        return 2
    if source.suffix.lower() != ".safetensors":
        print("ERROR: expected a .safetensors file", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"ERROR: ComfyUI directory not found: {root}", file=sys.stderr)
        return 2

    destination_dir.mkdir(parents=True, exist_ok=True)
    filename = args.name or source.name
    if not filename.lower().endswith(".safetensors"):
        filename += ".safetensors"
    destination = destination_dir / filename
    if source.resolve() == destination.resolve():
        print(f"Already installed: {destination}")
        print(f"SHA-256: {sha256(destination)}")
        return 0
    shutil.copy2(source, destination)
    print(f"Installed: {destination}")
    print(f"Size: {destination.stat().st_size:,} bytes")
    print(f"SHA-256: {sha256(destination)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
