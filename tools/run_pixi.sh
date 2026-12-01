#!/usr/bin/env bash
set -Eeuo pipefail

project_root="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
node="${project_root}/install/bin/igris_c_inference_node"

: "${CONDA_PREFIX:?Run this script with 'pixi run --locked run <arguments>'.}"

if [[ ! -x "${node}" ]]; then
  echo "Build output is missing. Run 'pixi run --locked build' first." >&2
  exit 1
fi

# Keep shared libraries from the locked environment, independent of the shell.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib"
exec "${node}" "$@"
