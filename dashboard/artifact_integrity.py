"""Integrity verification for runtime model artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from config import MODEL_DIR, ROOT

MANIFEST_PATH = ROOT / "artifacts" / "model_checksums.json"
REQUIRED_ARTIFACTS = (
    "lightgbm_model.pkl",
    "scaler.pkl",
    "live_ood_reference.pkl",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(
    manifest_path: Path = MANIFEST_PATH,
    model_dir: Path = MODEL_DIR,
) -> dict[str, str]:
    """Refuse to load when required artifacts are absent or differ from manifest."""
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Artifact checksum manifest is missing: {manifest_path}. "
            "Train the model and create the manifest with scripts/verify_artifacts.py --write."
        )
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read artifact checksum manifest: {exc}") from exc
    expected = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(expected, dict):
        raise RuntimeError("Artifact checksum manifest must contain an 'artifacts' object")

    errors = []
    actual_digests = {}
    for filename in REQUIRED_ARTIFACTS:
        path = model_dir / filename
        if not path.is_file():
            errors.append(f"required artifact is missing: {path}")
            continue
        digest = _sha256(path)
        actual_digests[filename] = digest
        expected_digest = expected.get(filename)
        if not isinstance(expected_digest, str) or len(expected_digest) != 64:
            errors.append(f"manifest has no valid SHA-256 for {filename}")
        elif digest != expected_digest.lower():
            errors.append(f"SHA-256 mismatch for {path}")
    if errors:
        raise RuntimeError("Artifact integrity check failed: " + "; ".join(errors))
    return actual_digests


def write_artifact_manifest(
    manifest_path: Path = MANIFEST_PATH,
    model_dir: Path = MODEL_DIR,
) -> dict[str, str]:
    """Record current hashes after an intentional model/scaler/OOD rebuild."""
    missing = [name for name in REQUIRED_ARTIFACTS if not (model_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            "Cannot create artifact manifest; missing: " + ", ".join(missing)
        )
    hashes = {name: _sha256(model_dir / name) for name in REQUIRED_ARTIFACTS}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"algorithm": "sha256", "artifacts": hashes}, indent=2) + "\n",
        encoding="utf-8",
    )
    return hashes
