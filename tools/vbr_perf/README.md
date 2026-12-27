# VBR campus_train0 性能与精度复测

## 用 ROS 2 原生命令启动 RViz 并回放

先在每个 Bash 终端加载同一工作区。桌面终端须有可用的图形会话。默认使用 `/home/gc/slam_data/vbr/campus_train0`，按 1 倍速回放约 602 秒。两种启动方式任选一种。

```bash
cd /home/gc/slam_project/visual_slam/okvis2x_ros2_ws
source install/setup.bash
```

### 双终端

终端 1 启动节点与 RViz，等窗口出现后再播放。

```bash
ros2 launch okvis campus_train0.launch.py action:=node mode:=fusion rviz:=true
```

终端 2 启动播放器。

```bash
ros2 launch okvis campus_train0.launch.py action:=play mode:=fusion
```

两处都改成 `mode:=vio` 就是单目 VIO。两个终端的 ROS_DOMAIN_ID 要一致。播放结束后等 3 秒，在终端 1 按一次 Ctrl+C，等最终轨迹写完。也可以在终端 2 执行下面的指令让节点保存并退出，保留 RViz 窗口。

```bash
ros2 service call /okvis/shutdown std_srvs/srv/SetBool '{data: true}'
```

终端 2 也可以直接使用原生播放器，单目模式删除末尾的 `/ouster/points`。不要同时运行两个播放器。

```bash
ros2 bag play /home/gc/slam_data/vbr/campus_train0 \
  --rate 1 --clock 30 --read-ahead-queue-size 160 --delay 2 \
  --topics /camera_left/image_raw /imu/data /ouster/points
```

### 单终端自动回放

```bash
ros2 launch okvis campus_train0.launch.py action:=all mode:=fusion rviz:=true
```

`action:=all` 启动节点和 RViz，播放器延迟 5 秒后开始，结束后等待 3 秒再停止节点，保留 RViz 窗口供检查。关闭 RViz 结束该 launch。提前关闭会中断回放。单目用 `mode:=vio`。要先测试 30 秒，加 `duration:=30`。输出在终端打印的 `~/.ros/okvis/campus-<mode>-*/` 新目录，包含本轮配置与 `okvis2-final_trajectory.csv`。命令 `ros2 launch okvis campus_train0.launch.py --show-args` 可查所有参数。

- 橙色线为在线轨迹，青色点为视觉地图点，三色坐标轴表示车体，左侧显示左目原图。默认跟随车体，可在 Views 中选 Campus overview 查看全程范围，选 Follow vehicle 切回跟随。融合模式显示白色 Ouster 当前扫描，不生成全局 PCD。初始化时需要等待约 5 秒数据才有有效位姿。
- 融合使用完整图模式。实时显示的是 VIO，退出时才将雷达约束纳入联合求解。最终结果以 CSV 为准。回放停止后雷达显示器可能提示没有新数据。
- 本机使用独立编译的 `okvis2x_node_campus` 链接，保留原 `okvis2x_node_subscriber`。新编译工作区若没有该链接，默认使用包中正常安装的 `okvis2x_node_subscriber`，需包含可选的 `publish_body_tf` 参数。使用当前源码及 RViz 插件构建，模型放在仓库 `model/`，必要时加 `root:=/path/to/OKVIS2-X`。运行无需加载手动脚本。录像时钟由播放器发布，图形进程使用模拟时间。此入口不打开逐帧性能日志。

## 独立平方根 BA

[实现、限制和测量结果](../../docs/root-ba.md)。所有新路径默认关闭。以下命令分开启动节点和播放器，在本机选用独立编译的 `okvis2x_node_root`。新工作区正常安装后自动选用 `okvis2x_node_subscriber`。请在启动日志中核实程序名，旧节点不识别这些实验开关。

```bash
# 终端 1
ros2 launch okvis campus_train0.launch.py action:=node mode:=fusion rviz:=true \
  root_ba:=cuda-fp32 root_global:=cuda root_marginal:=true
# 终端 2
ros2 launch okvis campus_train0.launch.py action:=play mode:=fusion
```

要单独验证全局视觉 BA，在关闭 RViz 的情况下运行下方短片段。`final_ba:=true` 会在本轮配置副本中保留完整历史，并在退出时展开关键帧执行两轮 BA。实际内存开销随数据集增大。

```bash
ros2 launch okvis campus_train0.launch.py action:=all mode:=vio rviz:=false \
  root_global:=cuda root_marginal:=true final_ba:=true duration:=18
```

## 编译与自动采样

工作目录为 OKVIS2-X 仓库根目录。在已有 ROS 2 Jazzy 工作区中使用 TensorRT 引擎、CUDA、pidstat、nvidia-smi、NumPy 和 SciPy。以下示例为 RTX 4060 Ti，计算能力 8.9。独立构建不覆盖现有 install 下的节点。

```bash
W=$(realpath ../..)
source "$W/install/setup.bash"
export PATH=/usr/local/cuda/bin:/usr/bin:/bin:$PATH
B="$W/build/okvis-vbr"
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_NN=OFF -DBUILD_ROS2=ON -DUSE_HFNET=ON -DUSE_LIDAR_CUDA=ON \
  -DUSE_MOGE_TRT=ON -DUSE_ROOT_CUDA=ON -DBUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_INSTALL_PREFIX="$B/dist"
cmake --build "$B" --target okvis2x_node_subscriber okvis_root_ba_test -j4
OPENBLAS_NUM_THREADS=1 "$B/okvis_ceres/okvis_root_ba_test"
V=/home/gc/slam_data/vbr/campus_train0
mkdir -p "$W/results"
D=$(mktemp -d "$W/results/campus-XXXXXX")
E="$B/okvis2x_node_subscriber"
bash tools/vbr_perf/profile.sh vio "$V" "$D/vio_exact" "$E"
bash tools/vbr_perf/profile.sh fusion "$V" "$D/fusion_graph" "$E"
```

两个模式都用左目与 /imu/data。融合模式另接收 /ouster/points，从原 VBR 双目文件读取雷达外参。保留单目相机及其 IMU 参数。默认融合模式把雷达因子送到完整图，实时输出 VIO，在回放结束时计算融合轨迹。要复现会失跟的实验性实时紧耦合模式，在 profile.sh 前设置 OKVIS_LIDAR_GLOBAL_ONLY=0。融合定位配置只生成平面地图，关闭累计 XYZ 点云、网格和全局 PCD 导出。需要 XYZ 时可以把 se 配置中的 build_lidar_pointcloud_map 改回 true 并重新测量。可靠 DDS 仅适用于支持该服务质量的回放端。实际雷达驱动默认仍是 best effort。

直接使用 replay.sh 可独立切换各路径。参数顺序为模式、bag 目录、全新输出目录、节点路径、可选回放秒数和起点偏移秒数。配置中如有 enable_cuda 会覆盖部分旧环境开关。脚本使用的单目 YAML 没有此项。各轮应串行运行，避免争用同一块 GPU。可以给每次调用设置独立的 ROS_DOMAIN_ID。

## 精度与占用

按 [VBR 官方清单](https://github.com/rvp-group/vbr-devkit/blob/main/python/vbr_devkit/download/manifest.json) 获取[参考轨迹](https://www.diag.uniroma1.it/campus_train0/campus_train0_gt.txt)。将其放在输出根目录 D。ref_vio 和 ref_fusion 目录可通过 replay.sh 对旧节点复测生成。

```bash
/usr/bin/python3 tools/vbr_perf/evaluate.py "$D/campus_train0_gt.txt" \
  "$D/vio_exact" "$D/fusion_graph" > "$D/results.json"
/usr/bin/python3 tools/vbr_perf/plot.py "$D"
```

上例只需两个优化目录。要对照旧节点，在命令中追加 ref_vio 和 ref_fusion 的目录路径。matched 是各轮自身可匹配的真值，common 是所有传入目录共有的时间戳。对重复时间戳只保留最后一次状态。对齐前将 IMU 位姿右乘 T_SL。位置误差采用刚体对齐，禁止缩放。RPE 使用相隔 1 秒、间隔误差小于 5 毫秒的相对变换，平移和旋转分别统计 RMSE。拒绝没有播放完成标记的运行。若采集脚本在关机时没有取得可靠退出码，可以显式使用 --allow-unverified-exit 做故障分析，并检查 exit_verified 和原始日志。绘图只显示最大位置误差小于 100 米的轨迹，所有失败运行的指标仍须保留。

节点和播放器的 pidstat 每秒采样。100% 代表一个逻辑 CPU。combined_cpu 只统计两进程都有样本的秒。thread_cpu_pct 按阶段的线程 CPU 时间除以采样时长计算，仅计调用线程。子阶段包含在父阶段中。进程总 CPU 包含未分阶段的 ROS、建图、驱动、其他工作线程。GPU 利用率、显存和功率是整卡值。CPU 统计包含播放器等待启动和结束后的短暂停留，不含启动节点前五秒及 SIGINT 后的离线收尾。

## 开关与边界

| 位置或开关 | 作用 |
| --- | --- |
| ROS 节点 main | 检测到 OpenBLAS 时调用 openblas_set_num_threads(1)，然后允许 YAML 覆盖。OpenCV 默认单线程 |
| performance_parameters | 可配置整数 openblas_threads、opencv_threads、visualization_on_demand 和 visualization_max_fps，默认依次为 1、1、1、5。帧率 0 代表不限帧。只有启用 display_matches 时才检查订阅者 |
| OKVIS_CUDA_PREPROCESS=1 | 灰度 8 位上传，固定点缩放并直接写入 SuperPoint 的 TensorRT 输入。双轴降采样仍由 OpenCV 的面积滤波处理 |
| OKVIS_HFNET_CUDA=1 | 启用原有 GPU 峰值检测、排序、贪心筛选和描述子采样 |
| OKVIS_CUDA_SP_HOST_NORM=1 | 在上述路径中把最后的归一化交回 Eigen，保持累加顺序。精度复测使用 |
| OKVIS_CUDA_LIGHTGLUE=1 | 设备端双向最优匹配，保留严格阈值和并列时取最小下标的规则 |
| OKVIS_CUDA_MAP=1 | 实验开关。RadTan 针孔投影至少 256 点。已初始化浮点地图描述子搜索要求单匹配线程、至少 64 个地图候选。GPU 浮点归约顺序可能改变边界匹配 |
| OKVIS_CUDA_RANSAC=1 | 实验开关。单相机且至少 64 对匹配时，使用 FP64 并行计算 GP3P 假设的角误差。采样、求解和停止准则在 OpenGV 中，时序匹配的其他 RANSAC 沿用原路径 |
| OKVIS_ROOT_BA=1 或 mixed | 仓库自带 Ceres 的实验路径。三维地标做局部 Givens QR，mixed 只将该步改为 FP32。其余状态累加、求解和回代用 FP64。秩亏、消元结构不符或保留维度大于 512 时回退。仅供对照 |
| OKVIS_ROOT_BA | 对应 root_ba。可选 native、native-fp32、cuda、cuda-fp32。独立实时 BA，保留单帧位姿更新的原路径 |
| OKVIS_ROOT_THREADS | 对应 root_threads。仅 CPU 地标分块并行，建议从 1 开始。多线程需 OpenMP |
| OKVIS_ROOT_GLOBAL | 对应 root_global。模式同独立实时 BA，选择完整图求解器，不主动触发完整图优化 |
| OKVIS_ROOT_MARGINAL=1 | 对应 root_marginal:=true。两位姿视觉边缘化，含外参可变路径 |
| OKVIS_FINAL_BA=1 | 回放工具开关，对应 final_ba:=true。全历史 BA 会取消当次回放的内存上限 |
| OKVIS_PRUNE_FIXED_LIDAR=1 | 实时图仅在窗口长期冻结时移除双端已固定的子地图因子，保留单端活动因子与独立完整图 |
| OKVIS_LIDAR_GLOBAL_ONLY=1 | 只对完整图添加雷达点面因子，避免在小窗口反复使用延迟约束。无回环配置在退出时进行完整图求解，在线里程计仍为 VIO |
| OKVIS_LIDAR_GROUP_WEIGHT=1 | 关联门限不变，点面残差的标准差乘 sqrt(max(1,N/4))。N 为提交批次的点数，包括子地图批次。启发式控制同一批相关点的总权重，会改变鲁棒损失作用区间 |
| lidar_visual_keyframes 和 lidar_waiting_scans | se 配置中分别控制是否保留视觉关键帧判据、允许的等待扫描数。未指定时仍按低覆盖率请求视觉关键帧，默认仅缓存一个等待扫描 |

运行下列命令可检查局部 QR 和 GPU 地图路径。实验选项保持独立，以免在缺少匹配规模或精度证据时影响常用模式。

```bash
OKVIS_CUDA_PREPROCESS=1 OKVIS_CUDA_LIGHTGLUE=1 OKVIS_HFNET_CUDA=1 \
OKVIS_CUDA_SP_HOST_NORM=1 OKVIS_ROOT_BA=1 OKVIS_CUDA_MAP=1 OKVIS_CUDA_RANSAC=1 \
bash tools/vbr_perf/replay.sh vio "$V" "$D/qr_map_smoke" "$E" 20
```

短包不会保证触发异常重投影恢复。用日志中的实际启用标记、回退日志和各阶段样本数判断。根目录 CMake 配置时会对 external/ceres-solver 应用仓库内的补丁，改变该子模块的工作树。使用系统 Ceres 时没有这些扩展。
