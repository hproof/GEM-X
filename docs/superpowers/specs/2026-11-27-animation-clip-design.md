# 由 .pt 生成 Unity AnimationClip 设计

日期：2026 年 11 月 27 日。

## 一、目标与动机

`job_261127` 的三段视频已经生成 Motion 结果 `.pt`。现在希望把 `.pt` 变成 Unity 里
可直接播放的 Humanoid AnimationClip，保存到 `job_261127/anim/`。

已确认的交互方式是**两步**：先用 Python 从 `.pt` 生成一份供 Unity 使用的
`clip.json`，再在 Unity 编辑器里点按钮烘焙成 `.anim`。Unity 不负责启动 WSL 或 Python。

动作内容采用**世界空间根运动**：Clip 包含骨骼旋转和整段 Hips 轨迹，播放时通过
Animator 的 Apply Root Motion 驱动角色移动和转向。

## 二、已确认的需求

- 输入：`job_*/motion/<视频名>.pt`，每段视频一个 Clip。
- 中间数据：Python 生成单文件 `clip.json`，Unity 侧读取。
- 输出：`job_*/anim/<视频名>.anim`，标准 Humanoid Clip。
- 目标角色：Unity 场景或预制体里带有效 Humanoid Animator 的对象，由工具选择。
- 世界空间根运动：包含 `RootT`（Hips 位移）和 `RootQ`（Hips 朝向）。
- 不启动 WSL/Python；不修改场景、角色或现有组件；不生成 Timeline 或 Animator Controller。

## 三、现状核查

- `.pt` 为 `gem_body_video_predictions_v1`，三段均已后处理（接触/IK）。
- `pred_soma_params_global` 是 Y 向上、单位米的 world rollout；角色面向约 -Z，
  左手系判断与 Unity 不同，需要一次 Z 轴翻转。
- `PoseApplier` 已实现 Humanoid 重定向：77 关节映射（含手指）、跨级父映射、
  参考骨轴转换、身体朝向校准，可直接复用其数学。
- 现有 `PoseApplier` 的骨骼映射表是私有静态字段，烘焙工具需要复用或抽取。
- 工程内没有 `.anim` 或动画生成代码；Unity 版本 2022.3.62f1。
- 无头/编辑模式验证可通过 UnityMCP 完成；UnityMCP 未在 GEM-X 会话加载，但可直连
  127.0.0.1:8080 调用工具。

## 四、方案选择

### 4.1 触发方式

| 方案 | 取舍 |
| --- | --- |
| Unity 自动调用 WSL Python | 一步完成；耦合进程、路径和环境，失败难排查 |
| **Unity 只读预生成的 clip.json（已选）** | 两步操作；Unity 侧简单稳定，Python 失败容易定位 |
| Unity 直接读逐帧 JSON | 不新增 Python；上千 TextAsset 导入慢，且是相机空间，不适合根运动 |

**已选 B（预生成 clip.json）**。

### 4.2 Clip 表示

| 方案 | 取舍 |
| --- | --- |
| **Humanoid 肌肉曲线（已选）** | 标准 Humanoid Clip，可跨角色复用；需要 HumanPoseHandler 烘焙 |
| Generic Transform 曲线 | 实现简单；绑定当前骨架路径，不能重定向到其他 Humanoid |

### 4.3 根运动

| 方案 | 取舍 |
| --- | --- |
| 原地旋转 | 简单；丢失走位和起伏 |
| **世界空间根运动（已选）** | 保留整段位移和转向；需要 Apply Root Motion |

## 五、详细设计

### 5.1 总流程

```text
motion/<视频名>.pt
  └─ [Python: video_to_anim.py clip]
       └─ clip/<视频名>.clip.json
            └─ [Unity 窗口: 生成 AnimationClip]
                 └─ anim/<视频名>.anim
```

Python 命令示例（在 WSL 执行）：

```bash
python scripts/video_to_anim.py clip \
  --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
  --videos 20261127-142155.mp4 --device cuda
```

### 5.2 Python 侧：`clip` 子命令

新增 `clip` 子命令，核心逻辑放在 `gem/inference/video_to_anim.py`：

- 读取 `motion/<视频名>.pt`，校验格式和 `pred_soma_params_global`。
- 默认使用已修正的世界空间参数；`.pt` 未后处理时加 `--postprocess` 先做几何修正。
- 用 `MotionGeometry` 逐帧重建 77 关节的参考/预测变换，同时取 Hips 世界位置。
- 坐标转换到 Unity：`S = diag(1, 1, -1)`，位置 `p @ S`，旋转 `S @ R @ S`；
  世界参数已是 Y 向上，不再做相机空间的正立翻转。
- 输出 `job_*/clip/<视频名>.clip.json`，紧凑 JSON，浮点保留 6 位小数。

Schema：

```json
{
  "format": "gemx_unity_anim_clip_v1",
  "fps": 30.0,
  "frame_count": 386,
  "joint_names": ["Hips", "Spine1", "..."],
  "parent_indices": [-1, 0, "..."],
  "reference_world_rotations": [77 × 4 扁平数组，xyzw],
  "posed_world_rotations": [T × 77 × 4 扁平数组，xyzw],
  "hips_world_positions": [T × 3 扁平数组，米],
  "reference_positions": {
    "Hips": [3], "Head": [3], "LeftLeg": [3], "RightLeg": [3]
  },
  "source": {
    "video": "...",
    "model": "...",
    "postprocessed": true,
    "pt_windows_path": "G:\\...\\motion\\<视频名>.pt",
    "pt_size": 12345678,
    "pt_mtime_ns": 1760000000000000000
  }
}
```

`source` 记录源 `.pt` 的 Windows 路径、大小和修改时间。Python 在 WSL 运行时把
`/mnt/g/...` 转成 `G:\...`；Unity 侧据此判断 `clip.json` 是否落后于 `.pt`。

- 扁平数组是为了 `JsonUtility` 能直接反序列化。
- `reference_positions` 只导出身体朝向校准需要的 4 个关节。
- Hips 世界位置用于根运动；旋转取自 `posed_world_rotations` 的第一项。
- 体积估算：每帧约 2.5 KB，1283 帧约 3.3 MB，三段合计约 6–7 MB。

### 5.3 Unity 侧：烘焙工具

新增编辑器工具（仅 Editor）：

- `Assets/Editor/VideoToAnimClipBakerWindow.cs`：菜单/窗口，字段包括
  `clip.json`、目标人体、输出目录、覆盖开关；按钮“生成 AnimationClip”。
- `Assets/Editor/VideoToAnimClipBaker.cs`：烘焙核心，可被窗口和测试调用。
- `Assets/Scripts/PoseClipData.cs`：`JsonUtility` 反序列化用的数据类。
- 从 `PoseApplier` 抽取共享的 Humanoid 映射与参考姿态读取：
  - `Assets/Scripts/PoseHumanoidMapping.cs`（77 关节到 `HumanBodyBones` 的映射）
  - `Assets/Scripts/PoseReferenceSkeleton.cs`（从 `Avatar.humanDescription.skeleton` 读参考旋转/位置）
  - `PoseApplier` 改为调用这两个公共类，行为不变，现有测试继续通过。

烘焙流程：

1. 校验 `clip.json` 的格式、帧率、帧数、关节数量和数值有限性；用
   `source.pt_windows_path` 的大小和修改时间判断数据是否过期。过期、文件缺失或
   无法访问 `.pt` 时默认拒绝生成；窗口提供“允许使用过期数据”开关。
2. 校验目标对象有且只有一个有效 Humanoid Animator；拒绝运行模式。
3. 克隆目标对象到临时对象（不修改场景），禁用渲染器，位置/旋转置零，
   缩放设为一；初始化 `Animator` 与 `HumanPoseHandler`。Clip 按单位缩放烘焙，
   播放时由角色对象的缩放统一缩放根运动。
4. 从 Avatar 读取目标参考旋转和参考位置。
5. 用 `reference_positions` 和 Hips/Head/LeftLeg/RightLeg 的目标参考位置计算
   源到目标的朝向对齐 `A`（沿用 `PoseApplier` 的 BodyFrame 算法）。
6. 逐帧：
   - 用 `PoseRetargetingMath.ApplyMappedRotations` 写入克隆骨骼的局部旋转。
   - 计算常量根旋转偏移 `Qoff`，使首帧 Hips 朝向等于目标参考朝向；
     `Qoff` 只改变整段动画的全局朝向，子骨骼局部旋转不受影响。
   - Hips 世界位置 = 目标参考 Hips 位置 +
     `Qoff × A × (p[t] − p[0]) × 位移缩放`。
     位移必须与朝向使用同一个 `Qoff`，否则会出现“面朝 A、走向 B”。
     窗口提供“位移缩放”，默认 1.0，表示按源数据的米数播放。
   - 用 `HumanPoseHandler.GetHumanPose` 读出 95 个肌肉值、`bodyPosition`、`bodyRotation`。
7. 销毁临时对象。
8. 创建 `AnimationClip`：`frameRate = fps`，关键帧时间 `i / fps`；写入肌肉曲线
   （`HumanTrait.MuscleName`）和 `RootT.x/y/z`、`RootQ.x/y/z/w`；线性插值。
9. `AssetDatabase.CreateAsset` 到 `job_*/anim/<视频名>.anim`，刷新资源并选中资产。

播放语义：

- Clip 首帧的位移增量为零，朝向对齐到目标参考姿态；角色不会跳变。
- 播放时角色是否移动取决于 Animator 的 **Apply Root Motion**；工具不修改该设置，
  文档中写明。
- 不使用 Generic 曲线，因此 Clip 可重定向到其他 Humanoid 角色。

### 5.4 目录与忽略

```text
job_261127/
  motion/<视频名>.pt
  clip/<视频名>.clip.json     # 生成物，忽略
  anim/<视频名>.anim          # 交付物，保留入库
```

`clip/` 与 `clip.meta` 加入 Unity `.gitignore`；`anim/` 不忽略。
30 fps 全帧关键帧下 `.anim` 体积较大（实测三段合计约 112 MB），是否入库由使用者决定。

### 5.5 操作文档

更新 `gem-x-unity/docs/视频转动作序列.md`，增加：

- 生成 `clip.json` 的 Python 命令与参数。
- Unity 菜单/窗口的使用步骤、目标选择和 Apply Root Motion 说明。
- Clip 的数据含义、限制与常见问题。

### 5.6 验证

1. Python 单元测试：Z 轴换基、扁平数组尺寸、帧数、数值有限、旋转正交、schema。
2. 用 `20261127-142155.pt` 导出 `clip.json`，检查约 386 帧、约 1 MB。
3. Unity 编辑模式先做一次性 spike：确认 `HumanPoseHandler` 能读回当前姿态。
   Humanoid 肌肉曲线是本轮的硬性交付；若 spike 失败，暂停实现并回到设计讨论，
   不静默改成 Generic 曲线。
4. 烘焙 `142155`：检查 `.anim` 存在、长度约 12.8 秒、肌肉曲线和 Root 曲线数量正确。
5. 根运动验收：允许在临时目录创建一次性的 AnimatorController 或 Playable 预览位移，
   验证后删除、不提交；同时检查 `RootT`/`RootQ` 曲线（首帧位移为零、朝向对齐）。
   检查位移相对身体朝向的关系时必须与源数据用同一坐标约定：Z 轴换基是镜像变换，
   会改变叉积得到的“前向”符号，不能简单要求点积为正，而应与源数据的对应值一致。
6. 在编辑器预览播放，检查根位移方向、朝向和脚底；必要时调整 Z 轴换基或对齐。
7. 通过 UnityMCP 读取控制台，确认无错误。UnityMCP 不可用时改用手动编辑器操作或
   EditMode 测试，不影响交付；必要时请用户重新启动服务。

跨角色复用由 Humanoid 肌肉曲线本身保证；本轮只在现有 `female_skin_new` 上验收，
不额外准备第二个 Humanoid 角色。

## 六、边界

### 目标

- 每段 `.pt` 生成一个 `clip.json` 和一个 Humanoid `.anim`。
- Clip 含世界空间根运动，可跨 Humanoid 角色复用。
- 工具只在编辑模式运行，不修改场景。

### 非目标

- Unity 不调用 Python；不做一键 `.pt` 到 `.anim`。
- 不交付 Timeline、Animator Controller、循环、事件或 AssetBundle；
  验证根运动时可以创建一次性临时 controller/Playable，验证后删除、不提交。
- 不做多人物、非 Humanoid、手部独立模型。
- 不编辑或合并已有 Clip；不额外准备第二个 Humanoid 角色做跨角色验收。

### 反目标

- 不把 Clip 绑定到具体角色的骨骼路径（Generic 曲线）。
- 不把相机空间数据当作根运动。
- 不在校验失败时留下半个 `.anim` 或修改场景。
- 不静默使用过期或缺失的 `clip.json`。

## 七、待构建者决定

- `clip.json` 放在 `clip/` 还是 `motion/`；建议 `clip/`。
- 共享映射/参考姿态抽取的具体类名与文件位置。
- 关键帧精度与是否删除首尾重复关键帧。
- 烘焙进度显示方式（同步进度条或分帧异步）。
