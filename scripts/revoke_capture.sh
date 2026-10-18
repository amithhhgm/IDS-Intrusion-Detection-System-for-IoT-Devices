#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PYTHON="$(readlink -f "$ROOT_DIR/venv/bin/python" 2>/dev/null || true)"

if [[ -z "$VENV_PYTHON" || ! -x "$VENV_PYTHON" ]]; then
    printf 'ERROR: project venv interpreter not found at %s\n' "$ROOT_DIR/venv/bin/python" >&2
    exit 1
fi
if ! command -v getcap >/dev/null 2>&1; then
    printf 'ERROR: getcap is not installed; cannot identify the interpreter capability.\n' >&2
    exit 1
fi

CAPABILITIES="$(getcap -r "$ROOT_DIR/venv" /usr/bin /usr/local/bin 2>/dev/null || true)"
MATCHES="$(printf '%s\n' "$CAPABILITIES" | awk '/cap_net_raw/ && /python/ {print $1}')"
if [[ -z "$MATCHES" ]]; then
    printf 'No Python interpreter with cap_net_raw was found in the project venv, /usr/bin, or /usr/local/bin.\n'
    exit 0
fi

while IFS= read -r interpreter; do
    [[ -n "$interpreter" ]] || continue
    resolved="$(readlink -f "$interpreter")"
    printf 'sudo setcap -r %s\n' "$resolved"
done <<< "$MATCHES"