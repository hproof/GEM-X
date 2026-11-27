# 由 .pt 生成 Unity AnimationClip 实现计划

日期：2026 年 11 月 27 日。
设计稿：`docs/superpowers/specs/2026-11-27-animation-clip-design.md`。

## 目标

为 `job_261127` 的三段 `.pt` 增加两步式转换：Python 生成 `clip.json`，Unity 编辑器
工具烘焙成 Humanoid `AnimationClip`，保存到 `job_261127/anim/`。

## 交付物

GEM-X（Windows 仓库，开发源）：

- `gem/inference/video_to_anim.py`（修改：新增 `clip` 子命令与纯函数）
- `scripts/video_to_anim.py`（修改：`clip` 入口）
- `tests/inference/test_video_to_anim.py`（修改：clip 导出测试）

gem-x-unity：

- `Assets/Scripts/PoseHumanoidMapping.cs`（新增，抽取 77 关节映射）
- `Assets/Scripts/PoseReferenceSkeleton.cs`（新增，抽取 Avatar 参考骨架读取）
- `Assets/Scripts/PoseRetargetingMath.cs`（修改：公开 BodyFrame/对齐辅助）
- `Assets/Scripts/PoseApplier.cs`（修改：改用共享类，行为不变）
- `Assets/Scripts/PoseClipData.cs`（新增，JsonUtility 数据类）
- `Assets/Editor/VideoToAnimClipBaker.cs`（新增，烘焙核心）
- `Assets/Editor/VideoToAnimClipBakerWindow.cs`（新增，窗口/菜单）
- `Assets/Tests/EditMode/VideoToAnimClipBakerTests.cs`（新增）
- `Assets/Tests/EditMode/PoseHumanoidMappingTests.cs`（新增）
- `.gitignore`（增加 `clip/`）
- `docs/视频转动作序列.md`（更新）

生成物：

- `job_261127/clip/<视频名>.clip.json`（忽略）
- `job_261127/anim/<视频名>.anim`（交付）

## 约束

- Unity 不调用 Python；两步流程。
- Humanoid 肌肉曲线是硬性交付；`HumanPoseHandler` spike 失败即暂停并回到设计。
- 世界空间根运动；首帧位移为零，朝向对齐目标参考姿态。
- 不修改场景、不交付 controller；验证可建一次性临时 controller 后删除。
- 运行环境：Unity 2022.3.62f1；WSL `aigc` / conda `gem-x`。

## 任务

### T1 Python：`clip` 导出与测试

在 `gem/inference/video_to_anim.py` 中新增：

- 世界坐标换基：
  - `UNITY_WORLD_BASIS = diag(1, 1, -1)`。
  - 位置 `p @ S`；旋转 `S @ R @ S`；四元数 `xyzw`。
  - 世界参数已是 Y 向上，不做相机空间的正立翻转。
- `build_clip_payload(result, transforms, names, parents, source)`：
  - `reference_world_rotations`：77×4 扁平。
  - `posed_world_rotations`：T×77×4 扁平。
  - `hips_world_positions`：T×3 扁平，取 Hips 变换位置换基后的值。
  - `reference_positions`：Hips、Head、LeftLeg、RightLeg 的参考位置（换基后）。
  - `source`：video、model、postprocessed、`pt_windows_path`、`pt_size`、`pt_mtime_ns`。
- WSL 路径转 Windows：`/mnt/g/...` → `G:\...`；已是 Windows 路径则原样；
  其他路径保留原值，并让 Unity 侧在不可访问时提示。
- `export_clip_job(...)`：
  - 复用 `discover_videos`、`load_result`、`select_motion_parameters`、
    `MotionGeometry`。
  - 默认使用修正后的世界参数；`.pt` 未后处理且传 `--postprocess` 时执行修正。
  - 输出 `job/clip/<视频名>.clip.json`，紧凑 JSON，浮点 6 位小数。
  - 校验：帧数、fps、数值有限、每帧旋转正交、Hips 位置有限。
- CLI 新增 `clip` 子命令：
  - `--job`、`--videos`、`--device`、`--postprocess`、`--output-root`。
  - 复用 `--soma-assets` 默认值。
- `scripts/video_to_anim.py` 自动支持（同一 `main`）。

测试（`tests/inference/test_video_to_anim.py`）：

- Z 轴换基：一个已知旋转/位置换基后的期望值。
- 扁平数组尺寸：`T×77×4`、`T×3`、`77×4`。
- `reference_positions` 包含 4 个关节且是换基后的值。
- 路径转换：`/mnt/g/...`、`/mnt/c/...`、已是 Windows 路径。
- 非法：帧数不一致、非有限位置、非正交旋转。
- 过期字段：`pt_size`、`pt_mtime_ns`、`pt_windows_path` 写入 payload。

验证：`pytest tests/inference/test_video_to_anim.py` 通过；ruff 通过。

### T2 Unity：抽取共享 Humanoid 映射与参考骨架

- 新建 `PoseHumanoidMapping.cs`：
  - 把 `PoseApplier` 的 `HumanoidMap`/`BuildHumanoidMap` 原样迁出，公开
    `TryGet(string, out HumanBodyBones)`。
- 新建 `PoseReferenceSkeleton.cs`：
  - `Capture(Animator, Transform character)` 返回骨骼 →（参考世界旋转、参考世界位置）。
  - 逻辑复用 `PoseApplier.EnsureReference`/`CaptureReference`。
- 在 `PoseRetargetingMath` 中公开 `BodyFrame(Vector3[] points)` 和
  `ComputeAlignment(sourcePositions, targetPositions)`（四点校准）。
- `PoseApplier` 改为调用共享类；删除私有重复实现；行为和序列化字段不变。
- 测试：
  - `PoseHumanoidMappingTests`：77 个源名称能映射的数量、手指映射、
    未知名称返回 false。
  - 现有 `PoseApplierTests` 全量通过（重点回归真实模型用例）。

验证：Unity EditMode 测试中现有 PoseApplier 测试与新增映射测试通过。

### T3 Spike：编辑模式 HumanPoseHandler

在 Unity 编辑器里做一次性验证（可通过 UnityMCP `execute_code` 或临时 EditMode 测试）：

1. 从场景或 `Assets/Model/female_skin_new.fbx` 创建一个 Humanoid Animator 实例。
2. 用 `HumanPoseHandler` 设置/读取 `HumanPose`：
   - 构造 `new HumanPoseHandler(animator.avatar, animator.transform)`。
   - 直接修改 Hips/四肢 localRotation 后 `GetHumanPose(ref pose)`，确认肌肉值随变换变化。
   - 若未变化，尝试 `animator.Update(0f)`、`animator.Rebind()` 或
     `SetHumanPose` 往返，找到可用的编辑模式路径。
3. 记录结论：是否需要 Update/Rebind、每帧耗时。

**闸门**：无法稳定读回真实姿态则停止实现，带结论回到设计讨论；不得改用 Generic 曲线。

### T4 Unity：clip 数据、烘焙核心与窗口

`PoseClipData.cs`：

- `[Serializable]` 类，字段与 schema 一致：`format`、`fps`、`frame_count`、
  `joint_names`、`parent_indices`、`reference_world_rotations`、
  `posed_world_rotations`、`hips_world_positions`、`reference_positions`（4 个
  `float[3]`）、`source`。
- 解析后做一次结构校验（长度、数量、格式）。

`VideoToAnimClipBaker.cs`（Editor）：

- `Bake(TextAsset clip, GameObject target, string outputPath, float displacementScale, bool allowStale, Action<float,string> progress)`。
- 校验：
  - schema、fps > 0、frame_count、数组长度、数值有限。
  - `source.pt_windows_path`：文件存在、大小一致、mtime 与 `pt_mtime_ns` 相差 ≤2 秒；
    过期默认拒绝，`allowStale` 放行。
  - 目标 Humanoid Animator 唯一、编辑模式、Avatar 有效。
- 克隆目标到临时对象：
  - `Object.Instantiate(target)`，挂到临时根；位置/旋转置零，缩放保留；
  - 关闭 Renderer/碰撞等无关组件；保留 Animator，`Rebind`。
- 捕获目标参考旋转/位置（`PoseReferenceSkeleton`）。
- 计算对齐 `A`：源 `reference_positions` 与目标 Hips/Head/LeftLeg/RightLeg
  参考位置。
- 逐帧：
  - 用共享映射找到骨骼和源索引；要求 Hips 已映射，可选关节缺失跳过。
  - `PoseRetargetingMath.ApplyMappedRotations` 写入局部旋转。
  - 计算常量根旋转偏移 `Qoff = targetReferenceHipsWorldRotation *
    inverse(frame0 hips.rotation)`；每帧 `hips.rotation = Qoff * hips.rotation`。
  - Hips 世界位置 = 目标参考 Hips 世界位置 +
    `Qoff * A * (hips_world_positions[t] - hips_world_positions[0]) * displacementScale`；
    位移必须跟着同一个 `Qoff` 旋转，否则会出现“面朝 A、走向 B”。
  - 读取 `HumanPose`（肌肉、bodyPosition、bodyRotation）；按 T3 的结论决定
    是否需要 `animator.Update(0)`。
  - 进度回调。
- 销毁临时对象（`finally`）。
- 构建 Clip：
  - `new AnimationClip { frameRate = fps }`。
  - 肌肉曲线：`EditorCurveBinding { path = "", type = typeof(Animator),
    propertyName = HumanTrait.MuscleName[i] }`。
  - 根曲线：`RootT.x/y/z`、`RootQ.x/y/z/w`。
  - 关键帧时间 `i / fps`，切线设为线性，避免过冲。
  - 保存到 `outputPath`；失败时删除未完成的资产。
  - 可选：`AnimationUtility.SetAnimationClipSettings` 关闭 loop。

`VideoToAnimClipBakerWindow.cs`（Editor）：

- 菜单 `Tools/视频转动作/生成 AnimationClip`。
- 字段：`clip.json`（TextAsset）、目标人体、输出路径（默认按 clip 路径推断
  `clip/ → anim/`、扩展名 `.anim`）、位移缩放（默认 1）、允许过期、覆盖。
- 按钮：校验 → 进度条 → 生成 → 选中资产；失败显示中文原因和日志。
- 记住上次选择（EditorPrefs），不修改场景。

测试：

- `PoseClipData` 解析：合法、缺字段、长度不符。
- 过期判断：size 不同 / mtime 超差 / 文件不存在 / allowStale。
- 曲线构建（不依赖 Avatar）：用合成帧数据生成 Clip，校验长度、曲线数量、
  `RootT` 首帧为 0。
- 真实模型集成测试可选：若 `Assets/Model/female_skin_new.fbx` 存在，
  烘焙 2–3 帧并检查 `HumanPose` 非空；模型缺失时跳过。

### T5 文档与忽略

- `.gitignore` 增加：
  ```gitignore
  /Assets/VideoToAnim/*/clip/
  /Assets/VideoToAnim/*/clip.meta
  ```
- 更新 `docs/视频转动作序列.md`：
  - 生成 `clip.json` 的命令与参数。
  - Unity 窗口步骤、目标选择、输出位置、位移缩放、允许过期。
  - Apply Root Motion 的说明：开启后角色随 Clip 移动/转向。
  - 限制：单个视频一个 Clip、Humanoid、30 fps、世界空间。

### T6 验证

1. Python 全量相关测试 + ruff。
2. 同步 GEM-X 新代码到 WSL 副本，生成 `142155` 的 `clip.json`：
   ```bash
   python scripts/video_to_anim.py clip \
     --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
     --videos 20261127-142155.mp4 --device cuda
   ```
   检查约 386 帧、约 1 MB、扁平数组尺寸、`source.pt_*` 正确。
3. UnityMCP 可用时执行 T3 spike；不可用时请用户启动 MCP 或手动运行 EditMode 测试。
4. 在 Unity 用窗口烘焙 `142155`：
   - `.anim` 位于 `job_261127/anim/20261127-142155.anim`；
   - 长度约 12.83 秒；肌肉曲线约 95 条 + 7 条根曲线；
   - 控制台无错误。
5. 根运动验证：临时创建不提交的 AnimatorController 或 Playable，挂到目标角色，
   开启 Apply Root Motion，预览前后移动和转向；验证后删除。
6. 视觉检查若干时间点：朝向、脚底、根位移方向；位移相对朝向的关系与源数据用同一
   坐标约定比较（Z 轴换基会翻转叉积符号，符号相反但数值对应是正确的）；
   必要时调整 Z 轴换基或对齐。
7. 通过后烘焙另外两段，检查 `anim/` 三个文件与体积。

### T7 最终检查

- Windows 与 WSL 仓库的新增文件一致。
- 未修改场景、未提交 controller、未生成 Timeline。
- 未自动提交；如需提交由用户明确要求。

## 验收标准

- [ ] `clip` 子命令可生成三段 `clip.json`，schema、帧数、体积符合预期。
- [ ] Unity 窗口可从 `clip.json` 生成 `.anim`，不修改场景。
- [ ] Clip 为 Humanoid 肌肉曲线，含 `RootT`/`RootQ`，首帧位移为零。
- [ ] 目标角色播放时朝向、脚底、根位移方向正确。
- [ ] 过期 `clip.json` 默认被拒绝，可选择放行。
- [ ] 工程内只新增 `anim/` 交付物；`clip/` 已忽略。
- [ ] 现有 PoseApplier 测试和新增测试通过。

## 风险与处理

| 风险 | 处理 |
| --- | --- |
| `HumanPoseHandler` 编辑模式读不回 | T3 闸门；失败停止并回到设计 |
| 根位移方向或左右镜像 | 用临时 controller 预览；必要时调整 Z 轴换基 |
| 目标身高与源差异导致滑步 | 窗口“位移缩放”调节 |
| 目标缺少部分手指骨骼 | 可选关节跳过，Hips 必需 |
| `clip.json` 与 `.pt` 时间戳精度 | size 精确 + mtime 2 秒容差；不可访问时提示 |
| UnityMCP 不可用 | 请用户重启服务，或改用 EditMode 测试/手动窗口 |
| 全量烘焙耗时 | 每段几十秒；逐段后台/进度条，失败不影响已生成资产 |

## 实施顺序

T1 → T2 → T3（闸门）→ T4 → T5 → T6 → T7。
T1–T2 可并行准备；T3 结论决定 T4 的具体做法。
