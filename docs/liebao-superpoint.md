# 猎豹单目 IMU 回放

本机验证环境为 ROS 2 Humble、CUDA 12.4、TensorRT 10.3.0.26 和 RTX 2080 Ti。
引擎按 GPU 和 TensorRT 版本生成，不能直接用于 Jetson。三个 .engine 文件由 Git 忽略，
换机器时需从 visualmain_ws/src/model/engines_x86_64 复制 superpoint、lightglue、
moge 子目录到本仓库的 model 下，保留目录名。

## 编译

在 okvis2_ws 下执行。USE_HFNET 是本项目已有的 TensorRT 编译开关，
运行时不要求启用 HFNet。可通过 TENSORRT_ROOT 选择包含 include/NvInfer.h
和 lib/libnvinfer.so 的目录。切换版本时需清除 CMake 缓存中的旧路径。

```bash
source /opt/ros/humble/setup.bash
export TENSORRT_ROOT="$HOME/Third_party/TensorRT-10.3"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:$LD_LIBRARY_PATH"
MAKEFLAGS=-j5 colcon build --packages-up-to okvis --symlink-install --cmake-args \
  -DUSE_HFNET=ON -DTensorRT_ROOT="$TENSORRT_ROOT" -DCMAKE_CUDA_ARCHITECTURES=75
```

## 回放

```bash
cd src/OKVIS2-X
bag="$HOME/Visual_Data/SLAM_Date/Ours_Dataset/公司园区_猎豹相机/2026-08-24-13-34-51"
bash tools/replay_liebao.sh "$bag" 17 60 1
```

三个可选参数依次为跳过的包内秒数、实际回放时长（秒）、倍率。省略三个参数可从头跑到包尾。
脚本仅回放 /cam0/compressed 和 /imu，使用 nvJPEG 解码，输出到工作区 results 下的新目录。
单目动态初始化需要足够运动。可在 node.log 中查找 Dynamic VI init succeeded、
MoGe aligned 和 MoGe seeded。重复时间戳被现有 IMU 队列拒收。

## 前端设置

两份 YAML 中模型路径相对于配置文件所在目录。use_superpoint 打开 SuperPoint 特征提取与
LightGlue 帧间及双目匹配。引擎最多接受 1024 个点。lightglue_threshold 是互匹配置信度下限，
hfnet_matching_threshold 是地图匹配使用的归一化浮点描述子 L2 距离上限。
use_moge 可单独关闭。关闭 use_superpoint 时也需关闭 use_moge。

MoGe 在相机 0 的关键帧运行，和双目匹配及异常值剔除并行。后端在缓存时等待推理完成。
深度只在至少 20 个已初始化地图点可用、尺度中值在 0.25 到 4 之间，
且至少 60% 的比例落在中值正负 25% 内时缓存。每帧最多补 50 个低视差点，
仍需通过 RANSAC 和两帧重投影校验。不向优化器添加深度残差。
猎豹配置关闭回环。VBR 配置启用回环，缺少 HFNet 全局引擎时使用 BRISK 词袋检索和
LightGlue 几何验证。

## 两帧推理测试

在 OKVIS2-X 下执行，传入有重叠的两张图片。

```bash
cmake --build ../../build/okvis --target okvis_learned_features_test -j4
../../build/okvis/okvis_frontend/okvis_learned_features_test \
  config/liebao/okvis2_mono_imu.yaml first.jpg second.jpg
```
