# 视频转动作序列与 JSON 导出设计

日期：2026 年 11 月 27 日。

## 一、目标与动机

`G:\git_proj\gem-x-unity` 是一个 Unity 2022.3 工程，`Assets/VideoToAnim/job_261127`
下已经有 3 段角色动作视频。希望在 WSL `aigc` 的 GEM-X 环境中把它们转成时序动作，
交给 Unity 使用。

动作的**主产物是 `.pt`**（含相机空间与世界空间 SOMA 参数），后续由它生成
AnimationClip。JSON 不再是每轮默认产物，而是按需把 `.pt` 转成可逐帧查看的数据，
供检查、调试和以后做 AnimationClip 的中间格式。

同时需要在 Unity 工程 `G:\git_proj\gem-x-unity\docs\` 留下一份可复用的中文操作文档，
以后换 job 或换视频能照着执行，不必重新查代码和环境；以后直接从 Unity 工程打开
Claude Code 时，还能借助该工程配置的 UnityMCP 完成查看与验证。

## 二、已确认的需求

- 视频来源：Unity 工程内的 `Assets/VideoToAnim/job_*/`，当前任务为 `job_261127`。
- 推理位置：WSL 发行版 `aigc`，Conda 环境 `gem-x`，仓库 `/home/hproof/git-proj/GEM-X`。
- **默认只生成 `.pt`**，每段视频一个，放在 `job_261127/motion/`。
- 另外提供一个手动工具，把 `.pt` 转成 JSON：**一个总的概览 JSON + 每帧一个 JSON 文件**，
  输出到 `job_261127/json/`，仅在需要逐帧查看时执行。
- AnimationClip 合成留到后续阶段，直接以 `.pt` 为输入，本轮不做，也不修改 Unity 角色的动画资产。
- 操作文档放在 Unity 工程 `G:\git_proj\gem-x-unity\docs\`，中文。以后可以直接在
  Unity 工程里打开 Claude Code，使用该文档，并通过在 `gem-x-unity` 中配置的
  UnityMCP 做查看与验证。GEM-X 仓库只保留本设计文档。

## 三、现状核查

- 视频（原始帧率与时长）：
  - `20261127-142116.mp4`：710×990，23 fps，984 帧，42.78 s
  - `20261127-142149.mp4`：714×992，30 fps，899 帧，29.97 s
  - `20261127-142155.mp4`：720×774，23 fps，296 帧，12.87 s
- 均为绿幕渲染的单个灰色人形角色，全身可见，适合现有 Body Motion 管线。
- 已与使用者确认：**同一视频内相机固定**，跨视频机位可以不同。
- 绿幕背景几乎没有 SIFT 特征，`camera.mode: background` 在首尾帧就会报错，
  因此作业配置改用 `camera.mode: static`。
- 3 段都短于 60 秒，不需要 `--start/--duration` 分片。
- Motion 管线在 WSL 已实测可用：`gem-infer motion-video` 输出相机会话与世界空间 SOMA 参数、
  原生 77 关键点观测和相机参数，支持 `--postprocess` 接触/IK 修正。
- 现有 Unity 组件：
  - `PoseJsonGizmoViewer` 读取 `gemx_unity_pose_v2`，只使用 `schema_version`、
    `joints[].name`、`parent_index`、`reference_camera_position`、`posed_camera_position`，
    多余字段会被忽略。
  - `PoseApplier` 读取同协议的旋转字段，做 Humanoid 重定向。
  - 目前没有序列或 AnimationClip 相关代码。
- 现有 v2 JSON 缩进格式约 49 KB/帧，紧凑格式约 34 KB/帧。按 30 fps 归一后，
  3 段视频合计约 **2568 帧**，紧凑 JSON 合计约 **86 MB**。
- UnityMCP 服务已在 127.0.0.1:8080 监听，但当前 GEM-X 会话的工具列表中没有 UnityMCP
  工具（工具在会话启动时固定）。产出 JSON 不需要它；Unity 侧查看验证在
  `gem-x-unity` 的会话中完成。
- WSL 的 `ffmpeg` 由 `imageio-ffmpeg` 安装在 `gem-x` 环境内，不在系统 PATH；
  必须 `conda activate gem-x`，或在脚本中把解释器目录前置到 PATH。

## 四、方案选择

### 4.1 JSON 组织方式

| 方案 | 形式 | 取舍 |
| --- | --- | --- |
| A | 每帧一个文件 | 现有查看器零改动；约 2568 个 TextAsset，导入慢，后续合成需逐个读取 |
| B | 每视频一个序列文件 | 文件少、合成直接；查看器需要新增帧滑块 |
| C | 概览 + 每帧一个文件 | 兼顾概览与现有单帧查看器；需要维护概览 |

**已选 C**：`json/overview.json` + `json/<视频名>/frame_%06d.pose.json`。

### 4.2 转换与推理的位置

| 方案 | 取舍 |
| --- | --- |
| Unity 侧 C# 直接读 `.pt` | 需要 Python/SOMA 运行时，不现实 |
| 复用 `pose_image.py` 单图导出 | 接口只接受单图预测，不支持 Motion |
| 新增 GEM-X 导出脚本 + 一键包装 | 复用现有 Motion 推理，导出可重复执行；工作量适中 |

**已选新增脚本**。推理仍由现有 `gem-infer motion-video` 完成，新脚本负责调度、
JSON 导出和概览汇总；推理与 JSON 导出是两个独立步骤。

## 五、详细设计

### 5.1 命令入口

新增 `scripts/video_to_anim.py`，只做薄封装，核心逻辑放在 `gem/inference/`
（建议 `gem/inference/video_to_anim.py`），便于测试和以后复用。

```bash
# 默认流程：只生成 .pt（如缺产物）
python scripts/video_to_anim.py run \
  --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
  --device cuda

# 手动工具：把已有 .pt 转成 JSON + 概览，按需执行
python scripts/video_to_anim.py export \
  --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
  --device cuda

# 可只导出指定视频的 JSON，避免一次生成全部帧文件
python scripts/video_to_anim.py export --job <job> --videos 20261127-142155.mp4

# 可强制重跑推理
python scripts/video_to_anim.py run --job <job> --videos 20261127-142116.mp4 --force
```

`run` 的处理顺序（**不生成 JSON**）：

1. 解析 job 目录，收集顶层 `*.mp4`，按文件名排序。
2. 生成作业级配置 `motion/native77_batch1_static.yaml`：以
   `docs/configs/body_video_native77.yaml` 为基础，固定
   `pose.batch_size: 1`、`observations.batch_size: 1`、`camera.mode: static`，
   并把权重、统计文件路径写成 WSL 仓库的绝对路径（作业配置不在仓库内，
   原配置的相对路径会失效）。同一 job 的配置只需生成一次。
3. 检查 `motion/<stem>.pt` 是否存在且满足后处理要求；不满足或 `--force` 时调用
   Motion 推理：
   `gem-infer motion-video --task body --input <video> --config motion/native77_batch1_static.yaml
   --device cuda --postprocess --soma-assets assets/soma --output motion/<stem>.pt`。
4. 写 `motion/index.json`（视频、帧数、后处理状态、时长、文件大小）和
   `motion/性能环境记录.json`；显存由父进程用 `nvidia-smi` 每秒采样，字段标注为
   “采样峰值”（子进程无法读取 PyTorch 峰值分配）。

`export` 的处理顺序（**不重新推理**）：

1. 读取 `motion/` 下选中的 `.pt`；缺失的给出提示，不自动推理。
2. 若无后处理结果，按原样导出并标记 `postprocessed: false`；加 `--postprocess`
   才先执行几何接触/IK 修正（只需 SOMA 资产）。
3. 用 SOMA 运行时重建每帧关节变换，逐帧写 JSON。
4. 汇总所有已导出的视频，写 `json/overview.json`。

推理产物（`.pt`）放在 `job_*/motion/`，是主产物；`json/` 是手动导出的辅助数据。
两者都可重建，不提交到 Unity 仓库。

`--camera-mode` 只作为排障开关保留，默认 `static`；三段素材已确认相机在单个视频内固定。

### 5.2 目录约定

```text
Assets/VideoToAnim/job_261127/
  *.mp4
  motion/                       # 默认产物：run 生成
    native77_batch1_static.yaml
    <视频名>.pt                 # 原始+修正动作，含相机/世界 SOMA 参数
    index.json
    性能环境记录.json
  json/                         # 手动产物：export 生成，可整目录删除后重建
    overview.json
    <视频名>/
      frame_000000.pose.json
      frame_000001.pose.json
      ...
```

- 帧文件按 30 fps 采样（Motion 管线的输出帧率），编号从 0 开始，文件名补零到 6 位。
- 每帧 JSON 使用紧凑格式，降低体积；概览使用缩进格式，便于人工阅读。

体积参考（按现有 346 帧产物与 v2 样例实测推算）：

| 产物 | 帧率 | 帧数 | 单帧/速率 | 小计 |
| --- | --- | --- | --- | --- |
| `20261127-142116` JSON | 30 | 1283 | 约 34 KB | 约 43 MB |
| `20261127-142149` JSON | 30 | 899 | 约 34 KB | 约 30 MB |
| `20261127-142155` JSON | 30 | 386 | 约 34 KB | 约 13 MB |
| 全部 JSON | — | 2568 | — | 约 86 MB |
| `.pt` 原始 | — | 2568 | 约 9 KB/帧 | 约 22 MB |
| `.pt` 修正后 | — | 2568 | 约 12 KB/帧 | 约 31 MB |

`.pt` 与 JSON 都是可重建的生成物，已按设计加入 Unity 仓库忽略规则。

### 5.3 每帧 JSON

沿用 `gemx_unity_pose_v2`，保持现有查看器和 `PoseApplier` 可用。内容：

```json
{
  "schema_version": "gemx_unity_pose_v2",
  "source": {
    "video": "/mnt/g/.../20261127-142116.mp4",
    "video_size": [710, 990],
    "frame_index": 0,
    "frame_time": 0.0,
    "fps": 30,
    "model": "gem-motion-native77-...",
    "soma_version": "0.3.3",
    "reference_pose_version": "0.2.0",
    "geometry_profile": "motion_runtime"
  },
  "coordinates": {
    "unit": "meters", "x": "right", "y": "up", "z": "forward",
    "handedness": "left", "quaternion_order": "xyzw",
    "rotation_space": "camera", "position_origin": "camera"
  },
  "camera_translation": [ ... ],
  "joints": [
    {
      "name": "Hips",
      "parent_index": -1,
      "reference_world_rotation": [ ... ],
      "posed_world_rotation": [ ... ],
      "reference_camera_position": [ ... ],
      "posed_camera_position": [ ... ]
    }
  ]
}
```

- 77 个关节，顺序与 SOMA 公共骨架一致（Hips 在首位，省略虚拟 Root）。
- 位置使用相机空间、Y 向上；旋转使用相机空间四元数 `xyzw`。
- 每帧都包含旋转，避免以后补做 AnimationClip 时重跑约 45 分钟推理。
- 参考姿态使用每个视频第一帧的身份与骨长参数、零旋转计算一次，所有帧共用，
  避免逐帧参考变化导致重定向抖动。
- 坐标换基沿用 `gem/inference/pose_json.py` 的现有实现：
  参考姿态先做正立校正，再与预测姿态一起做相机 Y 向下到协议 Y 向上的换基。
- 逐帧校验：关节位置与 `MotionGeometry` 的 joints 一致、数值有限、
  旋转正交且行列式为 1。

### 5.4 概览 JSON 与运行索引

`export` 生成 `json/overview.json`，记录已导出的视频与环境：

`run` 另外生成 `motion/index.json`，记录每段视频的 `.pt`、帧数、后处理状态与耗时，
供 `export` 和后续 AnimationClip 阶段读取。

```json
{
  "format": "gemx_video_to_anim_job_v1",
  "job": "job_261127",
  "generated_at": "2026-11-27T14:30:00+08:00",
  "generator": {
    "tool": "scripts/video_to_anim.py",
    "gem_x_commit": "084028d",
    "python": "3.11.16",
    "torch": "2.10.0+cu128",
    "gpu": "NVIDIA GeForce RTX 3060",
    "device": "cuda",
    "postprocessed": true
  },
  "protocol": {
    "schema_version": "gemx_unity_pose_v2",
    "fps": 30,
    "coordinates": { ... },
    "joint_count": 77,
    "reference_policy": "first_frame_identity"
  },
  "videos": [
    {
      "file": "20261127-142116.mp4",
      "json_dir": "20261127-142116",
      "source_fps": 23.0,
      "source_frames": 984,
      "source_duration": 42.78,
      "output_frames": 1283,
      "output_fps": 30,
      "camera_mode": "static",
      "postprocessed": true,
      "inference_seconds": 0,
      "notes": ""
    }
  ],
  "totals": { "videos": 3, "frames": 2568, "json_bytes": 0 }
}
```

概览是 Unity 侧和文档的索引入口；以后合成 AnimationClip 时读取它定位每段视频的帧目录。

### 5.5 后处理与坐标

- `run` 默认推理时加 `--postprocess`，`.pt` 中保留 **修正后**（接触/IK）的 SOMA 参数；
  原始参数也保留在同一个 `.pt` 中。
- 接触/IK 只修改共享的 `body_pose` 和世界空间 `transl`，不修改相机空间的根位移。
  因此 JSON 中身体姿态是修正后的，相机空间根位移仍是原始值；世界参数全部保留在
  `.pt`，供以后做根位移或 AnimationClip 时使用。
- `export` 遇到没有后处理结果的 `.pt` 时，按原样导出，并在概览中标记
  `postprocessed: false`；传入 `--postprocess` 才会先执行修正。
- `run` 复用缓存前校验 `.pt` 的后处理状态，避免把原始缓存当成修正结果。
- 相机模式使用 `static`：素材已确认单个视频内相机固定；绿幕背景没有可用于
  `background` 模式的 SIFT 特征，该模式会直接报错。
- 视频统一归一化为 30 fps，源帧率与时长写入概览。

### 5.6 操作文档

新增 `G:\git_proj\gem-x-unity\docs\视频转动作序列.md`（中文）。文档放在 Unity 工程内，
因为后续转换通常从 Unity 工程里的 Claude Code 会话发起；该工程已配置 UnityMCP，
可以直接操作编辑器、检查场景和控制台。GEM-X 侧不重复放操作文档，本设计文档即可。

文档至少覆盖：

- 前置条件：WSL 发行版、Conda 环境、权重与 SOMA 资产、ffmpeg 来源。
- 目录约定与当前 job 示例。
- 默认流程：`run` 只生成 `.pt`；`motion/index.json` 与性能记录的用途。
- 手动导出：`export` 把 `.pt` 转成 JSON，可按视频筛选；不重新推理。
- JSON 协议与概览字段说明，以及 `.pt`/JSON 的体积参考。
- 在 Unity 工程中打开 Claude Code 的说明：本会话可直接调用 WSL 命令，
  并用 UnityMCP 让编辑器刷新资源、挂载 `PoseJsonGizmoViewer`、检查某帧姿态和控制台。
- Unity 中逐帧查看步骤：创建对象、挂 `PoseJsonGizmoViewer`、拖入某帧 JSON、打开 Gizmos。
- 限制：单人物、单段 ≤60 秒、只支持 body、30 fps 归一、相机坐标、
  单个视频内相机固定。
- 性能参考与常见问题（`ffmpeg` 找不到、显存不足、检测不到人、多人画面）。
- 后续 AnimationClip 合成的输入约定（读取 overview 与帧目录，使用现成重定向数学）。

### 5.7 代码同步与运行位置

Windows 仓库 `G:\git_proj\GEM-X` 与 WSL 仓库 `/home/hproof/git-proj/GEM-X` 是两份
独立副本：权重和 SOMA 资产只在 WSL 副本中（约 17 GB），Windows 副本没有 `weights/`。

因此开发在 Windows 仓库进行，运行前把本轮新增或修改的文件复制到 WSL 副本：

```bash
cp /mnt/g/git_proj/GEM-X/scripts/video_to_anim.py /home/hproof/git-proj/GEM-X/scripts/
cp /mnt/g/git_proj/GEM-X/gem/inference/video_to_anim.py /home/hproof/git-proj/GEM-X/gem/inference/
```

推理、导出、测试都在 WSL 副本执行。文档需要写明这一步，避免在 Windows 仓库直接运行时
找不到权重。若以后把两份副本合并或在 WSL 里直接编辑，可删除该步骤。

### 5.8 Unity 仓库忽略规则

在 `G:\git_proj\gem-x-unity\.gitignore` 增加：

```gitignore
# 视频转动作生成物（体积大，按需本地保留）
/Assets/VideoToAnim/*/json/
/Assets/VideoToAnim/*/json.meta
/Assets/VideoToAnim/*/motion/
/Assets/VideoToAnim/*/motion.meta
```

`json/` 与 `motion/` 都是可重建的生成物，不入库；视频本身维持现状。

### 5.9 验证

1. 用现有 2 秒原始 `outputs/smoke_motion.pt` 做导出冒烟测试（预期概览标记
   `postprocessed: false`），比对导出的关节位置与 `MotionGeometry` 的 joints。
2. 单元测试覆盖：参考姿态正立、四元数与位置有限、父子层次、帧数、概览汇总。
3. 完整跑 3 段视频生成 `.pt`，检查帧数（1283 / 899 / 386）、`index.json` 和性能记录。
4. 默认不生成全部 JSON；用 `export --videos 20261127-142155.mp4` 导出较短的一段做验证，
   检查文件数量、概览 totals 和若干帧内容；需要时再导出其余两段。
5. 抽查若干帧 JSON 能被 Unity `PoseJsonGizmoViewer` 加载，姿态与参考位置方向正确。
   Unity 侧验证在 `gem-x-unity` 的 Claude Code 会话中完成：该工程配置了 UnityMCP，
   可操作编辑器检查组件、场景和控制台；本 GEM-X 会话没有 UnityMCP 工具。

## 六、边界

### 目标

- `job_261127/motion/` 下为每段视频生成 `.pt`，并写 `index.json` 与性能记录。
- 提供 `export` 工具，按需把 `.pt` 转成概览 + 每帧 v2 JSON；默认不生成 JSON。
- 一条命令可重复执行，换 job 只需改 `--job`。
- 文档可让下一次转换不依赖本次会话。
- Unity 仓库忽略生成的 `json/` 与 `motion/`。

### 非目标

- 不生成 `.anim`、Timeline 或 AssetBundle。
- 不修改 Unity 场景、角色或现有组件。
- 不做多人物、手部独立模型、相机标定输入。
- 不导出世界空间 JSON（世界参数仍在 `.pt` 里）。
- 不在 `run` 中默认产出 JSON。

### 反目标

- 不为了省事省略旋转，导致以后必须重跑推理。
- 不把作业帧文件写成未压缩的大 JSON 造成体积翻倍。
- 不在 Unity 仓库里引入大体积二进制（`.pt` 应可忽略）。
- 不静默截断超过 60 秒的视频。

## 七、待构建者决定

- 导出模块的拆分粒度（单文件还是 `gem/inference/` 下多模块）。
- 概览的字段命名细节与时间格式。
- 作业配置的生成位置与命名（建议 `motion/native77_batch1_static.yaml`）。
- 单元测试的具体组织方式，沿用现有 `tests/inference/` 风格。
