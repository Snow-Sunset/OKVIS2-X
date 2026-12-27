#!/usr/bin/env bash
# Reproduce the precision-oriented campus_train0 profiles with a local build.
# Usage: profile.sh vio|fusion BAG NEW_RUN_DIR NODE [seconds [offset]]
set -eo pipefail
R=$(realpath "$(dirname "$0")/../..")
export OKVIS_CUDA_PREPROCESS=1 OKVIS_CUDA_LIGHTGLUE=1 OKVIS_HFNET_CUDA=1
export OKVIS_CUDA_SP_HOST_NORM=1
export OKVIS_CUDA_MAP=0 OKVIS_CUDA_RANSAC=0 OKVIS_ROOT_BA=${OKVIS_ROOT_BA:-0}
if [[ $1 == fusion ]]; then
  export LIDAR_RELIABLE=true OKVIS_PRUNE_FIXED_LIDAR=1 OKVIS_LIDAR_GROUP_WEIGHT=1
  export OKVIS_LIDAR_GLOBAL_ONLY=${OKVIS_LIDAR_GLOBAL_ONLY:-1}
  export SE_CONFIG="$R/config/vbr/se2-campus-train0-planes.yaml"
fi
exec bash "$R/tools/vbr_perf/replay.sh" "$@"
