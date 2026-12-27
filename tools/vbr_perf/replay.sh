#!/usr/bin/env bash
# Usage: replay.sh vio|fusion BAG NEW_RUN_DIR EXECUTABLE [seconds [offset]]
set -eo pipefail
R=$(realpath "$(dirname "$0")/../..")
W=$(realpath "$R/../..")
mode=$1; bag=$(realpath "$2"); out=$(realpath -m "$3"); exe=$(realpath -s "$4")
duration=${5:--1}; offset=${6:-0}
cd "$R"
source "$W/install/setup.bash"
[[ -x $exe && -s $bag/metadata.yaml ]] || exit 2
mkdir "$out"
# A build-tree executable normally cannot find the DBoW vocabulary via argv[0].
if [[ ! -s $(dirname "$exe")/../../share/okvis/resources/small_voc.yml.gz ]]; then
  mkdir -p "$out/prefix/lib/okvis" "$out/prefix/share/okvis"
  ln -s "$R/resources" "$out/prefix/share/okvis/resources"
  ln -s "$exe" "$out/prefix/lib/okvis/okvis2x_node_subscriber"
  exe="$out/prefix/lib/okvis/okvis2x_node_subscriber"
fi
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-93} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GLOG_logtostderr=1 QT_QPA_PLATFORM=offscreen
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OKVIS_CERES_CUDA=0 OKVIS_FRAME_TIMING=1 OKVIS_LIDAR_CUDA=1
ulimit -c 0
sha256sum "$exe" model/superpoint_960x800.engine model/superpoint_lightglue_512.engine \
  model/moge-2-vits-normal-280x140.engine > "$out/inputs.sha256"
cam=config/vbr/okvis2-campus-train0-mono-superpoint-lightglue-moge.yaml
topics=(/camera_left/image_raw /imu/data)
if [[ $mode == fusion ]]; then
  sed -e '/^camera_parameters:/e sed -n "/^lidar:/,/^camera_parameters:/{ /^camera_parameters:/!p; }" config/vbr/okvis2-lidar-driving.yaml' -e 's/enable_submapping: false/enable_submapping: true/' "$cam" >"$out/node.yaml"
  grep -q '^lidar:' "$out/node.yaml"
  grep -q 'enable_submapping: true' "$out/node.yaml"
  topics+=(/ouster/points)
elif [[ $mode == vio ]]; then cp "$cam" "$out/node.yaml"
else exit 2; fi
if [[ ${OKVIS_FINAL_BA:-0} == 1 ]]; then
  sed -i -e 's/do_final_ba: false/do_final_ba: true/' -e 's/memory_bounded: true/memory_bounded: false/' "$out/node.yaml"
  grep -q 'do_final_ba: true' "$out/node.yaml"
  grep -q 'memory_bounded: false' "$out/node.yaml"
  # The final BA writes fullBa.png relative to the working directory.
  ln -s "$R/model" "$out/model"
fi
cp "${SE_CONFIG:-config/vbr/se2-lidar-driving.yaml}" "$out/se.yaml"
if [[ $mode == fusion && ${OKVIS_PLANES_ONLY:-0} == 1 ]]; then
  sed -i 's/build_lidar_pointcloud_map: true/build_lidar_pointcloud_map: false/' "$out/se.yaml"
fi
printf '%s\n' "$mode $bag $exe $duration $offset" >"$out/run.txt"
env |grep -E '^(LIDAR_RELIABLE|OKVIS_|ROS_DOMAIN|OPENBLAS_|OMP_|OPENCV_|CUDA_)' >>"$out/run.txt"
[[ ${OKVIS_FINAL_BA:-0} == 1 ]] && cd "$out"
"$exe" --ros-args -p config_filename:="$out/node.yaml" -p se_config_filename:="$out/se.yaml" -p lidar_reliable_replay:="${LIDAR_RELIABLE:-false}" -p image_transport:=raw -p csv_path:="$out" -p global_lidar_pcd.enabled:=false -r /okvis/cam0/image_raw:=/camera_left/image_raw -r /okvis/imu0:=/imu/data -r /okvis/lidar:=/ouster/points >"$out/node.log" 2>&1 &
node=$!
echo "$node" > "$out/node.pid"
stop() {
 for p in ${play:-} ${mon:-} ${gpu:-}; do kill -TERM "$p" 2>/dev/null || :; done
 kill -INT "$node" 2>/dev/null || :
 if ! wait "$node" || [[ ! -s $out/okvis2-final_trajectory.csv ]]; then
   echo 'node failed' >> "$out/run.txt"
   exit 1
 fi
}
trap stop EXIT
trap 'exit 130' INT TERM
sleep 5
kill -0 "$node"
ros2 bag play "$bag" --read-ahead-queue-size 160 --disable-keyboard-controls --delay 2 --start-offset "$offset" --playback-duration "$duration" -r 1 --topics "${topics[@]}" >"$out/bag.log" 2>&1 &
play=$!
echo "$play" > "$out/player.pid"
LC_ALL=C pidstat -h -H -u -r -p "$node,$play" 1 > "$out/cpu.log" & mon=$!
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 1 >"$out/gpu.csv" & gpu=$!
wait "$play"
unset play
kill -0 "$node"
echo 'playback finished' >> "$out/run.txt"
sleep 3
