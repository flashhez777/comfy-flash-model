#!/usr/bin/env python3
"""Install selected Flash Omni assets into standard ComfyUI model folders."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    raise SystemExit(
        "Install dependency: python -m pip install --upgrade huggingface_hub"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "flash_omni_models.json"
VALID_TARGETS = {"diffusion_models", "text_encoders", "vae"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assets = data.get("assets")
    profiles = data.get("profiles")
    if not isinstance(assets, dict) or not isinstance(profiles, dict):
        raise ValueError("Manifest must contain object fields 'assets' and 'profiles'.")

    for asset_id, asset in assets.items():
        if not isinstance(asset, dict) or asset.get("target") not in VALID_TARGETS:
            raise ValueError(f"Asset {asset_id!r} has an invalid target folder.")
        remote = PurePosixPath(str(asset.get("filename", "")))
        if (
            remote.is_absolute()
            or not remote.parts
            or ".." in remote.parts
            or not asset.get("repo_id")
        ):
            raise ValueError(f"Asset {asset_id!r} has an invalid repository path.")

    for profile, ids in profiles.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Profile {profile!r} must contain a non-empty list.")
        missing = set(ids) - set(assets)
        if missing:
            raise ValueError(f"Profile {profile!r} references unknown assets: {sorted(missing)}")
    return data


def install_asset(
    asset_id: str,
    asset: dict[str, Any],
    comfyui: Path,
    token: str | None,
    force: bool,
    dry_run: bool,
) -> dict[str, Any]:
    target_dir = comfyui / "models" / asset["target"]
    destination = target_dir / PurePosixPath(asset["filename"]).name

    if destination.exists() and destination.is_file() and destination.stat().st_size > 0 and not force:
        return {
            "asset": asset_id,
            "status": "already-present",
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        }

    print(f"\n[{asset_id}] {asset['repo_id']} :: {asset['filename']}\n  -> {destination}")
    if dry_run:
        return {"asset": asset_id, "status": "dry-run", "path": str(destination)}

    target_dir.mkdir(parents=True, exist_ok=True)
    if not target_dir.is_dir():
        raise OSError(f"Target is not a directory: {target_dir}")

    # Keep temporary downloads on the destination filesystem. os.replace then
    # publishes a completed file atomically, retaining any old file on failure.
    with tempfile.TemporaryDirectory(prefix=".flash-omni-download-", dir=str(target_dir)) as temp_dir:
        downloaded = hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            local_dir=temp_dir,
            token=token,
        )
        downloaded_path = Path(downloaded)
        if not downloaded_path.is_file() or downloaded_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded asset is empty or missing: {asset_id}")
        os.replace(downloaded_path, destination)

    return {
        "asset": asset_id,
        "status": "installed",
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "repo_id": asset["repo_id"],
        "filename": asset["filename"],
    }


def write_install_manifest(comfyui: Path, profile: str, results: list[dict[str, Any]]) -> Path:
    report_path = comfyui / "models" / ".comfy-flash-omni-manifest.json"
    previous: dict[str, Any] = {}
    if report_path.exists():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}

    installed = previous.get("installed_assets", {})
    if not isinstance(installed, dict):
        installed = {}
    for result in results:
        if result["status"] in {"installed", "already-present"}:
            installed[result["asset"]] = result

    report = {
        "project": "Comfy-Flash-Omni",
        "profile_last_installed": profile,
        "installed_assets": installed,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=".flash-omni-manifest-", suffix=".tmp", dir=str(report_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        os.replace(temporary_name, report_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comfyui",
        required=True,
        type=Path,
        help="ComfyUI root directory or persistent model-store root",
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=[
            "all",
            "h3-singularity-v2",
            "h3-singularity-v1.3",
            "wan-ti2v-5b",
            "wan-t2v-14b",
            "wan-i2v-14b",
        ],
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--force", action="store_true", help="Replace existing files")
    parser.add_argument("--dry-run", action="store_true", help="Preview without creating directories or downloading")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Required acknowledgement for the very large 'all' profile",
    )
    args = parser.parse_args()

    comfyui = args.comfyui.expanduser().resolve()
    if not comfyui.exists() or not comfyui.is_dir():
        parser.error(f"ComfyUI/model-store root does not exist or is not a directory: {comfyui}")
    if args.profile == "all" and not args.yes:
        parser.error(
            "The 'all' profile downloads every model variant and can consume well over 100 GB. "
            "Use --yes only after reviewing the asset list; otherwise select one profile."
        )

    try:
        manifest = load_manifest(args.manifest.expanduser().resolve())
        if args.profile == "all":
            asset_ids = list(dict.fromkeys(
                asset_id
                for group in manifest["profiles"].values()
                for asset_id in group
            ))
        else:
            asset_ids = manifest["profiles"][args.profile]

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        print(
            f"Flash Omni profile: {args.profile}\n"
            f"ComfyUI/model-store root: {comfyui}\n"
            f"Assets selected: {len(asset_ids)}"
        )
        print("Only selected assets are downloaded. Check disk space and upstream terms first.")

        results = []
        for asset_id in asset_ids:
            result = install_asset(
                asset_id,
                manifest["assets"][asset_id],
                comfyui,
                token,
                args.force,
                args.dry_run,
            )
            results.append(result)
            print(f"  {result['status']}: {result['path']}")

        if not args.dry_run:
            report_path = write_install_manifest(comfyui, args.profile, results)
            print(f"Install manifest: {report_path}")

        print("Done. Restart ComfyUI or refresh model lists.")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
