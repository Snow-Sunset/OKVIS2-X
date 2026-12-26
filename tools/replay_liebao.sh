#!/usr/bin/env bash
# ROS 2 Humble. Usage: bash tools/replay_liebao.sh BAG [offset_s [duration_s [rate]]]
# Duration is wall time. Use 0 to run to the end of the bag.
set -eo pipefail
bag=$(realpath "${1:?Pass the directory containing metadata.yaml}")
offset=${2:-0}
duration=${3:-0}
rate=${4:-1}
repo=$(realpath "$(dirname "$0")/..")
ws=$(realpath "$repo/../..")
source /opt/ros/humble/setup.bash
source "$ws/install/setup.bash"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-102} GLOG_logtostderr=1
mkdir -p "$ws/results"
out=$(mktemp -d "$ws/results/liebao-trt-XXXXXX")
echo "Logs and trajectory: $out"
"$ws/install/okvis/lib/okvis/okvis2x_node_subscriber" --ros-args \
  -p config_filename:="$repo/config/liebao/okvis2_mono_imu.yaml" \
  -p se_config_filename:="$repo/config/liebao/okvis2_se2_lidar.yaml" \
  -p image_transport:=compressed_cuda -p csv_path:="$out" \
  -r /okvis/cam0/image_raw/compressed:=/cam0/compressed -r /okvis/imu0:=/imu \
  >"$out/node.log" 2>&1 &
pid=$!
stop_node() {
  kill -INT "$pid" 2>/dev/null || true
  wait "$pid"
}
trap stop_node EXIT
sleep 4
kill -0 "$pid"
timeout -s INT -k 4 "$duration" ros2 bag play "$bag" --start-offset "$offset" \
  -r "$rate" --read-ahead-queue-size 120 --topics /cam0/compressed /imu \
  >"$out/bag.log" 2>&1 || test $? = 124
sleep 2
trap - EXIT
stop_node
csv="$out/okvis2-final_trajectory.csv"
test -s "$csv" && test "$(wc -l < "$csv")" -gt 1 || {
  echo "No poses exported. Check $out/node.log" >&2
  exit 1
}
wc -l "$csv"
