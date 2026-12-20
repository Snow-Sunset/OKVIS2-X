# 单目 VIO 的 SuperPoint、LightGlue、LK 精化与 MoGe 补点

两份离线配置仅使用一台相机和 IMU。SuperPoint 提取特征，LightGlue 负责相邻帧关联，单层 LK 对通过匹配的观测进行亚像素精化。滑窗优先用多视角几何建点，低视差时可用 MoGe-2 补点。回环、最终全局 BA、子地图和实时截止时间均关闭。

| 单目配置 | 原图尺寸 | MoGe 输入宽 × 高 | MoGe 模型路径 |
|---|---:|---:|---|
| [VBR campus_train0](../config/vbr/okvis2-campus-train0-mono-superpoint-lightglue-moge.yaml) | 1388 × 700 | 280 × 140 | `model/moge-2-vits-normal-280x140.engine` |
| [GEOOE Urban_Tunnel01](../config/GEOOE/okvis2-Urban_Tunnel01-mono-superpoint-lightglue-moge.yaml) | 1224 × 1024 | 210 × 182 | `model/moge-2-vits-normal.engine` |

## 构建和权重

在仓库根目录运行。构建开关 `USE_HFNET` 提供共用的 TensorRT 特征提取和 CUDA 后处理。两份配置均设置 `use_hfnet: false`，只加载 SuperPoint 和 LightGlue 特征引擎。还需 CUDA Toolkit、TensorRT 开发库和 `trtexec`。

```bash
cmake -S . -B build-sp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_ROS2=OFF -DBUILD_APPS=ON -DHAVE_LIBREALSENSE=OFF \
  -DUSE_NN=OFF -DUSE_HFNET=ON -DUSE_MOGE_TRT=ON -DUSE_LIDAR_CUDA=OFF \
  -DBUILD_POINT_TO_PLANE_TESTS=ON
cmake --build build-sp -j 4
ctest --test-dir build-sp --output-on-failure \
  -R 'monocular|temporal_frontend|tracking_frontend|vi_initializer|frame_archive|drt_init|adaptive_imu_noise'
```

已有兼容本机 GPU 的引擎时可以跳过转换。转换脚本分别检查权重校验和与引擎加载。示例环境为 PyTorch 2.5.1、ONNX 1.18、ONNX Runtime 1.22 和 TensorRT 11.5。使用 TensorRT 回放时无须安装 Python 推理库。

- [SuperPoint 与 LightGlue 转换脚本](../tools/convert_superpoint_lightglue.py)默认从 Torch Hub 的 `checkpoints` 目录读取 `superpoint_v1.pth` 和 `superpoint_lightglue_v0-1_arxiv.pth`。可用 `--weights` 指定其他目录。[上游发布页](https://github.com/cvg/LightGlue/releases/tag/v0.1_arxiv)的 `superpoint_lightglue.pth` 需按上述缓存文件名保存。使用前请核对[上游许可](https://github.com/cvg/LightGlue#license)。
- [MoGe-2 ViT-S](https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/tree/e50ffda41565591092adea54c6ac83d6212e1e23) 采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，仅限非商业使用。相机宽高比或 token 预算变化时需按目标尺寸重新转换。两份示例共享特征引擎，分别使用不同尺寸的 MoGe 引擎。

```bash
python3 tools/convert_superpoint_lightglue.py --width 960 --height 800 --points 512
bash tools/fetch_moge2_small.sh
python3 tools/convert_moge2_trt.py --camera 1388 700 --tokens 196 \
  --output model/moge-2-vits-normal-280x140.engine
python3 tools/convert_moge2_trt.py --camera 1224 1024 --tokens 196 \
  --output model/moge-2-vits-normal.engine
```

## VBR 回放与评估

在 ROS 2 Jazzy 环境下设置 `BAG` 为包含 `metadata.yaml` 的 MCAP 目录，`DATA` 为新的输出目录，`GT` 为官方 `campus_train0_gt.txt`。转换只读取 `/camera_left/image_raw` 和 `/imu/data`。Bayer RGGB8 解码为灰度，消息头时间戳以纳秒保留，重复时间戳取最后一条。完整序列需要约 11 GiB 临时图像空间。可以给转换命令加 `--max-frames 600` 做短回放。

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 tools/vbr_ros2_to_mono.py "$BAG" "$DATA"
mkdir -p results/campus-mono
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export OKVIS_HFNET_CUDA=1 OKVIS_FRAME_TIMING=1
build-sp/okvis_app_synchronous \
  config/vbr/okvis2-campus-train0-mono-superpoint-lightglue-moge.yaml \
  "$DATA" results/campus-mono
/usr/bin/python3 tools/evaluate_monocular_vio.py "$GT" \
  results/campus-mono/okvis2-vio-final_trajectory.csv \
  --vbr-calibration config/vbr/okvis2-lidar-driving.yaml --tolerance 0.000001
```

[评估脚本](../tools/evaluate_monocular_vio.py)用 NumPy 做 SE(3) 对齐，固定尺度为 1。VBR 真值以雷达为原点，评估时额外使用 PyYAML 和 SciPy 读取原始标定的 `T_SL`，按 `p_WL = p_WS + R_WS t_SL` 换算位置。雷达没有参与状态估计。脚本提供 1 秒位移长度误差和运动段 10 秒位移长度比误差，两项都只比较位移长度。

对于 Urban_Tunnel01，使用校正图像话题 `/left_camera/compressed` 和 `/imu/data` 整理为相同的 `cam0/data.csv`、`cam0/data/`、`imu0/data.csv` 目录。回放时使用表中 GEOOE 的配置。参考轨迹以 IMU 为原点时，评估省略 `--vbr-calibration`。

## 几何与深度门控

1. [时序关联](temporal-frontend.md#superpoint--lightglue-单目跟踪)保留 LightGlue 的轨迹 ID 和原始检测坐标。LK 往返误差超过 0.5 px 或修正超过 2 px 时回退到原始观测。原始和精化观测的重投影标准差分别为 1.5 px 和 1.0 px。
2. [多视角三角化](../okvis_frontend/src/MonocularTriangulation.cpp)按轨迹收集滑窗观测，优先选择支持观测多、归一化视差大的参考帧。运动过滤使用历史观测拟合路标，再用当前观测做马氏距离检验。几何退化时跳过该检验。
3. [MoGe 对齐](../okvis_frontend/src/MonocularDepth.cpp)每两帧推理一次，在相机逆深度域用成熟几何点拟合尺度和偏移。拟合集至少 12 个内点，独立验证集至少 4 个点。再检查跨帧投影、相对深度方差和几何一致性。每帧最多补 8 个未成熟点。纯旋转时不会靠网络深度强行建点。
4. [滑窗精化](../okvis_ceres/src/MonocularViRefinement.cpp)根据局部尺度与加速度计零偏的可观性控制补点和零偏保护。两次连续尺度检查均通过后才允许补点。第 5 秒和第 15 秒附近尝试扩大局部窗口并精化。静止或纯旋转启动仍需等待足够运动激励。
5. 两份配置均关闭 `moge_depth_factors` 与 `moge_ordinal`。网络深度只用于给新点提供初值，后续由重投影和 IMU 约束优化。额外逆深度与序数残差需显式开启，序数残差依赖逆深度残差。省略 `moge_model` 可关闭网络推理。

检查日志中的 `extractor=superpoint_lightglue`、`LightGlue LK refined`、`MoGe anchors` 和 `MonoVIO state`。后者的 `seeds` 是实际补点数。程序写出完整轨迹后，还应检查 `TRACKING FAILURE` 和轨迹是否发散。
