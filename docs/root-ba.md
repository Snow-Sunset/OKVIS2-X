# OKVIS2-X 平方根 BA

## 验证结论

VBR campus_train0 全包、1 倍速、无 RViz，节点 CPU 每秒采样。两次完整回放使用加入分段计时和小图直接 QR 选择前的求解器快照，最终版本另做了短段对照。每个模式在 11,962 个共同真值时间戳上计算刚体对齐后的位置 ATE RMSE。

| 模式 | 节点 CPU 均值 / P95 | 位置 ATE | BA 平均耗时 |
|---|---|---|---|
| 单目 VIO 基线 | 59.37% / 67.7% | 4.351 m | 11.18 ms |
| 单目 VIO，native | 64.92% / 73.0% | 4.339 m | 13.46 ms |
| VIO + LiDAR 基线 | 117.00% / 136.0% | 4.327 m | 11.25 ms |
| VIO + LiDAR，实时 cuda-fp32，全图 cuda，平方根边缘化 | 127.94% / 148.7% | 4.488 m | 15.68 ms |

单目末段重复时间戳上有 3 次回退。融合收到并处理全部 12,043 帧雷达，回退 0 次。融合节点峰值 174%，3.79% 的采样超过 150%，退出时全图到达迭代上限。实时开销与融合精度尚未达到替换基线的要求。[本机详细报告](/home/gc/slam_project/visual_slam/okvis2x_ros2_ws/results/root-ba-1227/REPORT.md) 和 [CPU 与轨迹对照图](/home/gc/slam_project/visual_slam/okvis2x_ros2_ws/results/root-ba-1227/root-ba.png) 保留了分项、运行边界和原始结果路径。

## 如何选择

所有独立求解开关默认关闭。VBR 的实时精度基线沿用原版 Ceres。对照命令和构建步骤见[复测说明](../tools/vbr_perf/README.md)。环境变量用于直接启动节点或调用采样脚本。ROS 2 launch 入口请使用对应的 launch 参数。

| 环境变量 | ROS 2 参数 | 生效范围 |
| --- | --- | --- |
| `OKVIS_ROOT_BA` | `root_ba` | 实时多状态优化 |
| `OKVIS_ROOT_GLOBAL` | `root_global` | 回环、子地图完整图、最终视觉 BA |
| `OKVIS_ROOT_THREADS` | `root_threads` | OpenMP 地标 QR 线程上限，launch 默认 1 |
| `OKVIS_ROOT_MARGINAL=1` | `root_marginal:=true` | 两位姿视觉先验，支持固定和可调外参 |
| `OKVIS_FINAL_BA=1` | `final_ba:=true` | VBR 测试副本开启完整历史和两轮离线 BA |

两个求解器选择器分别支持以下模式。

| 模式 | 视觉雅可比 | 地标 QR | 剩余状态和验收 |
| --- | --- | --- | --- |
| `0` | Ceres 原路径 | Ceres 原路径 | 原求解器 |
| `native` | CPU 双精度 | CPU 双精度 | CPU 双精度 |
| `native-fp32` | CPU 双精度 | CPU 单精度 SIMD | CPU 双精度 |
| `cuda` | RadTan 针孔 GPU 双精度 | GPU 双精度 | CPU 双精度 |
| `cuda-fp32` | RadTan 针孔 GPU 双精度 | GPU 单精度 | CPU 双精度 |

旧的 `OKVIS_ROOT_BA=1` 和 `mixed` 仍用于对照。它们在 Ceres 的 Schur 路径内替换地标消元，仍需构造状态正规方程。新求解器复用已有因子和流形，独立管理线性化、信赖域迭代、消元、状态求解和回代。它采用混合精度，未实现全程单精度。只优化最新状态时仍执行原来的 Ceres DENSE_QR。

## 实现

1. [Solver.cpp](../okvis_ceres/src/root/Solver.cpp) 每次求解从现有 `ceres::Problem` 读取一次拓扑。固定因子只改变常数项，因此日志中的代价只统计活动因子。对耦合多个地标的深度约束，把关联点保留到每个因子最多消元一个点。IMU、深度、先验和点面等一般因子调用原代价函数，并通过当前流形得到切空间导数。重投影优先使用已有的最小雅可比。步长验收重新计算双精度鲁棒代价，接受前不写回状态。失败或遇到不支持的参数边界时，由 ViGraph 记录回退并调用原求解器。
2. 每张图独立保存工作区。每个点只分配本地可见状态列，按行排列 `[J_point J_state -r]`，顶部三行放阻尼。使用固定 2×3、2×6 和 3×3 块，复用连续矩阵存储和 CUDA 缓冲区。[CPU 内核](../okvis_ceres/src/root/Kernels.cpp) 每批静态分配 32 个地标，用固定长度 Eigen 向量同时旋转两行。少于 64 个地标时串行执行。
3. [CUDA 内核](../okvis_ceres/src/root/Kernels.cu) 每线程计算一个 RadTan 观测的加权残差和位姿、地标、外参雅可比。每个 warp 消去一个点的三列。其他相机模型使用 CPU 求导，也可以参与批量 GPU QR。每次线性化需要传输观测和局部块，GPU 两个批次各有一次流同步。小窗口的传输与等待成本可能超过并行收益。
4. [Reduced.cpp](../okvis_ceres/src/root/Reduced.cpp) 在局部消元后的雅可比上直接做分块 Householder QR。按列关联行数排序，在处理每组 16 列时只引入已出现非零项的行。使用 LP64 LAPACK 3.4+ 的 DGEQRT、DGEMQRT。稠密工作区超过 800 万个标量，或全局保留自由度超过 512 时，切换到带列缩放的稀疏 LSQR。最多 240 次内迭代，外层用 LM 验收。两条路径均不构造全局正规方程。单个图的地标及因子局部存储上限为 2²⁷ 个双精度元素，超出后回退。
5. [Marginalization.cpp](../okvis_ceres/src/root/Marginalization.cpp) 对地标的三列做薄 SVD，在雅可比空间投影，沿用弱约束方向的原始阈值。对堆叠的状态列和残差一起 QR，在小的 R 上去除规范自由度并生成相对位姿先验。兼容原协方差接口时才从最终先验重建信息矩阵。IMU 帧删除依然合并预积分。雷达完整图、最终全历史视觉 BA 和两位姿边缘化分别由不同条件触发。

## 如何验证实际走了哪个分支

检查 `node.log` 的 `Root BA`、`gpu_obs`、`points`、`Root marginalization` 和 `fallback`。其中 `gpu_obs` 统计由 GPU 批量求导的观测数量。求解收敛和是否回退需分别检查。达到迭代上限但存在有效下降步时会报告 `NO_CONVERGENCE`。

为兼容历史结果，采样字段 `ceres_total_ms` 始终表示当前求解器总耗时。新版本还记录 `root_cuda_projection_ms`、`root_landmark_qr_ms`、`root_reduced_solve_ms` 和 `root_back_substitution_ms`。它们是原有阶段的子项，包含主机准备、传输和等待时间，不能再与总计相加。

```bash
# 先按复测说明定义 V、D、E，以下每轮都需要新的输出目录
OKVIS_ROOT_BA=0 bash tools/vbr_perf/profile.sh vio "$V" "$D/ref" "$E" 30
OKVIS_ROOT_BA=native OKVIS_ROOT_THREADS=1 \
  bash tools/vbr_perf/profile.sh vio "$V" "$D/cpu" "$E" 30
OKVIS_ROOT_BA=cuda-fp32 \
  bash tools/vbr_perf/profile.sh vio "$V" "$D/gpu" "$E" 30
OKVIS_FINAL_BA=1 OKVIS_ROOT_GLOBAL=cuda OKVIS_ROOT_MARGINAL=1 \
  bash tools/vbr_perf/profile.sh vio "$V" "$D/expanded" "$E" 18
OKVIS_ROOT_BA=cuda-fp32 OKVIS_ROOT_GLOBAL=cuda OKVIS_ROOT_MARGINAL=1 \
  bash tools/vbr_perf/profile.sh fusion "$V" "$D/fusion" "$E"
/usr/bin/python3 tools/vbr_perf/evaluate.py "$D/campus_train0_gt.txt" \
  "$D/ref" "$D/cpu" "$D/gpu" > "$D/window.json"
```
