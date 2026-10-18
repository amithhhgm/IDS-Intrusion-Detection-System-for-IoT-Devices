#!/usr/bin/env python3
"""Check or intentionally update the required runtime artifact checksum manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.artifact_integrity import verify_artifacts, write_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="record hashes for the current model, scaler, and OOD reference",
    )
    args = parser.parse_args()
    try:
        hashes = (
            write_artifact_manifest()
            if args.write else verify_artifacts()
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for name, digest in hashes.items():
        print(f"{name}: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
