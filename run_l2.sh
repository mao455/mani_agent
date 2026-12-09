#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export GS_CACHE_FILE_PATH="$PWD/.cache/genesis"
export TI_OFFLINE_CACHE_FILE_PATH="$PWD/.cache/taichi"
exec "${MANI_PYTHON:-.venv/bin/python}" -m mani_l2 --checkpoint checkpoints/l2_contact.pt "$@"
