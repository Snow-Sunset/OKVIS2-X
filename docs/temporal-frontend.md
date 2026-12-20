# LK 轨迹前端与 BRISK 地图恢复

前端默认按以下流程处理图像，普通同步路径和独立跟踪路径使用相同的轨迹身份。

1. `detectAndDescribe()`：按 VINS-Fusion 策略做金字塔 LK 跟踪——已有 3D 估计的活跃轨迹用
   IMU 预测位姿投影作为初值，先跑 1 层 LK（`OPTFLOW_USE_INITIAL_FLOW`），成功点数不足 10
   时自动退回 3 层无初值 LK；随后从上一帧位置反向 1 层 LK 检查（默认 0.5 px）并按 1 px
   边界过滤。优先保留长轨迹，在圆形 mask 外补充 BRISK 点，最后计算 BRISK 描述子。
   双目启用 `use_stereo_tracking` 时，cam1 不独立检测/维护时序轨迹，而是从 cam0 做左右
   3 层双向 LK（同样 0.5 px 阈值、1 px 边界）并直接继承 cam0 的 `FeatureTrack{id, length}`。
2. `matchToMap()`：成熟轨迹通过历史观测中的轨迹 ID（双目跨相机共享同一轨迹 ID）直接连接
   已经初始化的地图点，检查重投影，并进入原有鲁棒位姿优化。长度在 2 到 `track_min_length - 1`
   之间的连续轨迹是 reservation，不参加地图描述子匹配。新检测点和未成功直连的成熟轨迹
   保留原有 BRISK 地图恢复。回环地图融合仍使用原有匹配方式。
3. `matchMotionStereo()`：保留上一后端帧及按重叠率排序的关键帧作为参考；按相同轨迹 ID
   构造 temporal pairs，在相机反投影射线上运行相对位姿/纯旋转 RANSAC。验证通过后才
   使用原有 `triangulateFast()` 三角化，经非平行、正深度、两帧重投影检查，再创建地图点
   和观测。已有未初始化地图点更新前还要验证其全部已有观测。小于 8 对的集合等待更多
   观测，不绕过几何检查。`matchStereo()` 在启用 `use_stereo_tracking` 时对 cam0/cam1
   直接按共享轨迹 ID 配对三角化（替代 BRISK stereo 匹配），其他相机对保留 BRISK stereo，
   并继续跳过 reservation。

单目可选用[多视角三角化与 MoGe-2 深度先验](monocular-triangulation.md)。
开启 `use_monocular_multiview` 后，单目时序建点会在关键帧和活动 IMU 帧中按轨迹选择参考，
用其余观测验证和精化深度。不开启时保持上述顺序。仅设置多视角开关不会启动神经网络。

成熟指轨迹长度达到门限；是否已有可靠地图点是另一状态。成熟轨迹可以尚未建图；轨迹
连续性本身不代表三维几何有效。单目初始化期间，至少 15 个连续跟踪点允许系统继续等待
轨迹成熟和有效视差，避免因 reservation 阶段没有地图观测而反复重置。

## 配置

在已有相机配置的 `frontend_parameters` 中增加以下可选字段，省略时也使用这些默认值：

```yaml
frontend_parameters:
  use_temporal_tracking: true
  track_min_length: 3
  track_min_distance: 20.0
  track_max_fb_error: 0.5
  track_max_gap: 0.5
  track_use_prediction: true
  use_stereo_tracking: true
  use_monocular_multiview: false
  use_monocular_motion_filter: false
```

`track_min_length` 至少为 2。`track_min_distance` 是圆形 mask 的像素半径；
`track_max_fb_error` 是 LK 前后向检查的最大像素误差（默认 0.5 px，与 VINS-Fusion 一致）；
`track_max_gap` 单位为秒；`track_use_prediction` 控制是否使用 IMU 预测位姿投影作为
1 层 LK 初值（失败自动退回 3 层）；`use_stereo_tracking` 控制是否启用 cam0→cam1
双向 LK 跟踪并让 cam1 继承 cam0 轨迹 ID（设为 `false` 可恢复双目独立跟踪与 BRISK stereo）。
LK 使用 21×21 窗口，无初值/退回时 3 层金字塔、有预测初值及反向检查时 1 层金字塔，图像边界为 1 px。
跟踪输入为 `CV_8UC1` 灰度图。`max_num_keypoints` 同时限制保留轨迹和补点后的总点数。

图像尺寸改变、时间不递增或间隔超过 `track_max_gap` 时，跟踪器终止旧轨迹。
轨迹 ID 单调分配，系统重置也不复用旧 ID。轨迹长度统计该相机成功处理的连续图像，
不会因后端未接纳某帧而重置。LK 丢失后即使 BRISK 恢复到同一地图点，也分配新的轨迹 ID。

将 `use_temporal_tracking` 设为 `false` 可恢复原有 BRISK 检测、地图匹配和描述子时序
匹配，用于同数据段对照。`independent_tracking` 仅控制线程和接纳策略，与此开关独立。

## 前后端交接

`copyTrackingFrame()` 复制轨迹 ID 和长度，并让后端从自己的有效历史观测解析地图绑定，
不直接接纳前端 pose-only 求解的图观测。后端反馈快照包含局部地图和轨迹到地图点的绑定；
图合并后的新绑定覆盖前端缓存。前端只保留当前图像仍可见轨迹的绑定。后端重置通过新版本
失效反馈清除旧绑定。轨迹元数据随 `Frame` 复制、冷图像释放和同构建的 payload 归档保留；
payload 格式版本变为 `OKVFRM03`，逐观测保存像素标准差，不兼容旧构建的临时 payload 文件。保存地图中的历史帧
可以没有轨迹元数据，仍可用 BRISK 恢复和回环。

## 特征跟踪帧数可视化

```yaml
output_parameters:
  display_matches: true
```

图像仅叠加小绿点和跟踪帧数，例如 `18` 表示该特征已经连续跟踪 18 帧。出生帧计为 1。
不显示轨迹 ID、地图点 ID、关联来源、地图重投影或底部统计栏，图像尺寸保持不变。
旧配置中的 `display_track_ids` 不再影响绘图。

ROS 图像话题（节点命名空间内）：`cam0_tracks`/`cam1_tracks` 为独立前端每个已处理图像的
跟踪帧数，`cam0_matches`/`cam1_matches` 为后端接纳帧的同类视图。彩色相机使用 `rgb0_tracks`
和 `rgb0_matches`。两路各自使用容量 1 的队列和后台绘图线程，忙时替换旧图，不阻塞跟踪。
同步模式使用 `*_matches`。帧数统计连续处理的相机图像，不是后端接纳帧数。
绘图读取入队时复制的观测信息，后续后端图更新不会改变已排队的帧数。

## SuperPoint + LightGlue 单目跟踪

[单目示例](../config/GEOOE/okvis2-Urban_Tunnel01-mono-superpoint-lightglue-moge.yaml)沿用 VI 精化、动态过滤、多视角三角化和 MoGe 补点。配置中同时指定 `superpoint_engine`、`lightglue_engine`，开启 `use_temporal_tracking`，关闭 `use_hfnet` 和回环。[VBR 示例](../config/vbr/okvis2-campus-train0-mono-superpoint-lightglue-moge.yaml)使用相同前端。两组相机的宽高比不同，需要分别构建 MoGe 引擎。

- **检测**。SuperPoint 接收 960×800 灰度图，在网络内除以 255。对分数图做半径 4 的局部极大值检测、最小间距筛选和亚像素插值，取最多 512 个特征。按 SuperPoint 的 `align_corners=True` 坐标约定采样 256 维描述子并归一化，观测位置映射到原始相机图像。沿用项目的 NMS 和亚像素细化，检测位置可能与上游 Python 默认实现有差别。
- **时序匹配**。上一帧和当前帧各用 N 行输入。每行含 256 维描述子、按原图中心和最长边一半归一化的 xy、一个注意力偏置。补齐行偏置为 −10000，所有注意力和最终指派均屏蔽补齐项。使用九层 LightGlue，不做提前停止或点裁剪。只接受双向最大且分数严格超过 `lightglue_threshold` 的匹配。没有匹配的点分配新 ID，遇到空帧或过长时间间隔不会继承旧 ID。下一帧 LightGlue 的输入始终沿用原始检测坐标及对应描述子。
- **地图关联**。成熟轨迹仍按 ID 关联地图点，地图恢复用 256 维描述子的 L2 距离，阈值由 `superpoint_map_threshold` 设置。LightGlue 只匹配相邻帧，不直接改变后端因子。记录 `extractor=superpoint_lightglue` 和抽样的 `LightGlue matches` 日志。

### 可选 LK 精化和观测权重

在 `frontend_parameters` 中打开 `lightglue_lk_refinement`。每个图像对都从上一帧原始检测坐标出发，用 LightGlue 对应的当前帧坐标初始化单层 LK。精化坐标只用于当前帧反投影、几何检查和后端测量。前向或反向失败、越界、位移修正过大或往返误差超限，均保留原坐标、原匹配和原始点的噪声。日志每 100 次输出一组 `LightGlue LK refined=… matched=…`。

| 参数 | Urban_Tunnel01 示例 | 含义 |
|---|---:|---|
| `lightglue_lk_refinement` | true | 全局默认关闭。需同时配置单目 SuperPoint 和 LightGlue |
| `lightglue_lk_window` | 15 | 原图像素窗口边长，至少 3 的奇数 |
| `lightglue_lk_max_correction` | 2.0 | 相对本帧原始检测坐标的最大修正，单位 px |
| `track_max_fb_error` | 0.5 | 最大往返误差，单位 px |
| `superpoint_pixel_sigma` | 1.5 | 新点、未精化点或精化失败点的像素标准差，默认 1.0 px |
| `lightglue_lk_pixel_sigma` | 1.0 | 通过精化检测的像素标准差，配置省略时沿用原始点的值 |
| `track_use_prediction` | false | 在 SuperPoint 路径上控制是否额外收紧成熟轨迹的地图关联门限 |

重投影信息矩阵为 I/σ²。示例中原始点的信息权重是精化点的 4/9。仅当前观测携带该权重，下一帧重新判定。关键点尺寸、三角化视差门限、运动过滤和初始化器的原始尺度保持不变。BRISK 与 HF-Net 仍使用尺寸对应的 64/size²。地图候选在历史观测全部被过滤时直接丢弃。成熟与未成熟浮点描述子都比较平方 L2，配置项 `superpoint_map_threshold` 仍填欧氏距离，例如 0.7 在内部换算为 0.49。

开启额外的预测检查时，单目系统初始化后使用 IMU 传播位姿投影已绑定地图点。至少有 20 个具有三次以上观测的路标且预测残差中位数 ≤4 px 时，门限取原阈值与 max(6 px, 4 × 中位数) 的较小值。同一路标有多个合格候选时优先保留较长轨迹。关闭此项仍执行原有地图投影检查、视觉惯性优化和配置中的运动过滤。建议在目标序列上单独验证此开关。

编译参数、模型转换和回放指令见[单目运行说明](monocular-triangulation.md)。

## 验证

在启用 `BUILD_TESTS` 或 `BUILD_POINT_TO_PLANE_TESTS` 的构建中：

```bash
cmake --build <build-dir> --target okvis_temporal_frontend_test okvis_tracking_frontend_test okvis_frame_archive_test
ctest --test-dir <build-dir> -R 'okvis_(temporal_frontend|tracking_frontend|frame_archive)' --output-on-failure
```

覆盖图像平移下的 LK 精度、描述子删除/重排后的 ID、圆形 mask、间隔重置、年轻轨迹预留、
描述子不一致时的成熟轨迹关联、未成熟浮点地图点阈值、LK 修正与回退、观测噪声归档、预测门限、延迟图合并反馈、时序 RANSAC 外点过滤及单目建图。
真实序列的精度、跟踪存活率及实时耗时仍需使用相同输入频率与配置做回放对比。
