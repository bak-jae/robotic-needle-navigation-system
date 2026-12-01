#!/usr/bin/env bash
# Source this file before launching Slicer. It only exports paths and does not
# open devices, start ROS nodes, home axes, or issue motion commands.
# Existing environment overrides win, so each PC can use its own storage paths.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'Use: source scripts/current_environment.sh\n' >&2
  exit 1
fi
needle_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NEEDLE_PROBE_TO_IMAGE="${NEEDLE_PROBE_TO_IMAGE:-${needle_repo_root}/config/ProbeToImage.h5}"
export NEEDLE_TRACKER_PYTHON="${NEEDLE_TRACKER_PYTHON:-${needle_repo_root}/.venv-needle-tracker/bin/python}"
export NEEDLE_MODEL="${NEEDLE_MODEL:-${needle_repo_root}/slicer_modules/NeedleNavigation/tracker_runtime/best_model.pt}"
export NEEDLE_DEVICE="${NEEDLE_DEVICE:-auto}"
export NEEDLE_RECORD_DIR="${NEEDLE_RECORD_DIR:-${needle_repo_root}/runtime/volume_recordings}"
unset needle_repo_root
