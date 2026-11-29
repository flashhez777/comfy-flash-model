#!/usr/bin/env python3
"""Install selected Flash Omni assets into standard ComfyUI model folders."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
from typing import Any
try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    raise SystemExit("Install dependency: python -m pip install --upgrade huggingface_hub") from exc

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
    if not isinstance(data.get("assets"), dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError("Manifest must contain object fields 'assets' and 'profiles'.")
    for asset_id, asset in data["assets"].items():
        if not isinstance(asset, dict) or asset.get("target") not in VALID_TARGETS:
            raise ValueError(f"Asset {asset_id!r} has an invalid target folder.")
        remote = Path(asset.get("filename", ""))
        if remote.is_absolute() or ".." in remote.parts or not asset.get("repo_id"):
            raise ValueError(f"Asset {asset_id!r} has an invalid repository path.")
    for profile, ids in data["profiles"].items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Profile {profile!r} must contain a non-empty list.")
        missing = set(ids) - set(data["assets"])
        if missing:
            raise ValueError(f"Profile {profile!r} references unknown assets: {sorted(missing)}")
    return data

def install_asset(asset_id: str, asset: dict[str, Any], comfyui: Path, token: str | None,
                  force: bool, dry_run: bool) -> dict[str, Any]:
    target_dir = comfyui / "models" / asset["target"]
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / Path(asset["filename"]).name
    if destination.exists() and destination.stat().st_size > 0 and not force:
        return {"asset": asset_id, "status": "already-present", "path": str(destination),
                "bytes": destination.stat().st_size}
    print(f"\n[{asset_id}] {asset['repo_id']} :: {asset['filename']}\n  -> {destination}")
    if dry_run:
        return {"asset": asset_id, "status": "dry-run", "path": str(destination)}
    # Temporary directory is on the target filesystem, so the final move avoids
    # a second full-size copy when the filesystem supports atomic rename.
    with tempfile.TemporaryDirectory(prefix=".flash-omni-download-", dir=str(target_dir)) as temp_dir:
        downloaded = hf_hub_download(repo_id=asset["repo_id"], filename=asset["filename"],
                                     local_dir=temp_dir, token=token)
        downloaded_path = Path(downloaded)
        if not downloaded_path.is_file() or downloaded_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded asset is empty or missing: {asset_id}")
        if destination.exists():
            destination.unlink()
        shutil.move(str(downloaded_path), str(destination))
    return {"asset": asset_id, "status": "installed", "path": str(destination),
            "bytes": destination.stat().st_size, "sha256": sha256_file(destination),
            "repo_id": asset["repo_id"], "filename": asset["filename"]}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", required=True, type=Path, help="ComfyUI root directory or persistent model-store root")
    parser.add_argument("--profile", required=True, choices=["all", "h3-singularity-v2", "h3-singularity-v1.3",
                        "wan-ti2v-5b", "wan-t2v-14b", "wan-i2v-14b"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--token", default=None, help="Prefer HF_TOKEN or HUGGINGFACE_HUB_TOKEN environment variables")
    parser.add_argument("--force", action="store_true", help="Replace existing files")
    parser.add_argument("--dry-run", action="store_true", help="List downloads without retrieving weights")
    args = parser.parse_args()
    comfyui = args.comfyui.expanduser().resolve()
    if not comfyui.exists() or not comfyui.is_dir():
        parser.error(f"ComfyUI root does not exist or is not a directory: {comfyui}")
    try:
        manifest = load_manifest(args.manifest.expanduser().resolve())
        if args.profile == "all":
            asset_ids = list(dict.fromkeys(i for group in manifest["profiles"].values() for i in group))
        else:
            asset_ids = manifest["profiles"][args.profile]
        token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        print(f"Flash Omni profile: {args.profile}\nComfyUI root: {comfyui}\nAssets selected: {len(asset_ids)}")
        print("Weights are large; confirm disk space and upstream licenses before proceeding.")
        results = []
        for asset_id in asset_ids:
            result = install_asset(asset_id, manifest["assets"][asset_id], comfyui, token, args.force, args.dry_run)
            results.append(result)
            print(f"  {result['status']}: {result['path']}")
        if not args.dry_run:
            report_path = comfyui / "models" / ".comfy-flash-omni-manifest.json"
            previous = {}
            if report_path.exists():
                try: previous = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError): previous = {}
            installed = previous.get("installed_assets", {})
            for result in results:
                if result["status"] == "installed": installed[result["asset"]] = result
                elif result["status"] == "already-present": installed.setdefault(result["asset"], result)
            report_path.write_text(json.dumps({"project":"Comfy-Flash-Omni",
                "profile_last_installed":args.profile,"installed_assets":installed}, indent=2), encoding="utf-8")
            print(f"Install manifest: {report_path}")
        print("Done. Restart ComfyUI or refresh model lists.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
