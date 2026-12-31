#!/usr/bin/env bash
# Regenerates the hash-pinned requirement files CI installs with `pip install --require-hashes`.
# Run after changing dependencies in ml/pyproject.toml. Existing pins are kept where they still
# fit; pass --upgrade to move everything to the latest allowed versions. Needs uv (https://docs.astral.sh/uv/),
# which can resolve for another platform: Linux CI uses CPU-only torch wheels, macOS CI the
# PyPI ones.
set -euo pipefail
cd "$(dirname "$0")/.."
out=.github/requirements
mkdir -p "$out"
common=(--python-version 3.12 --generate-hashes --quiet "$@")

# The ML tests on Linux: CPU torch from PyTorch's index, everything else from PyPI.
uv pip compile ml/pyproject.toml --extra dev --extra torch "${common[@]}" \
  --python-platform x86_64-manylinux_2_28 \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --emit-index-url \
  --output-file "$out/ml-linux.txt"

# The Core ML parity job on Apple silicon macOS 15 runners (uv assumes macOS 13 otherwise, and
# current torch only ships macOS 14+ wheels).
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile ml/pyproject.toml --extra dev --extra torch "${common[@]}" \
  --python-platform aarch64-apple-darwin \
  --output-file "$out/ml-macos.txt"

# The engine's pybind11 module and its tests.
printf 'pybind11\npytest\n' | uv pip compile - "${common[@]}" \
  --python-platform x86_64-manylinux_2_28 \
  --output-file "$out/bindings.txt"
