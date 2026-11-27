# 视频转动作序列（`.pt` 优先）实现计划

日期：2026 年 11 月 27 日。
设计稿：`docs/superpowers/specs/2026-11-27-video-to-anim-json-design.md`。

## 目标

1. 为 `job_261127` 的 3 段视频生成 Motion 结果 `.pt`（默认产物）。
2. 提供一个手动工具，把 `.pt` 转成概览 + 每帧 v2 JSON（按需执行，不重新推理）。
3. 在 Unity 工程放可复用中文文档和生成物忽略规则。

## 交付物

GEM-X（Windows 仓库，开发源）：

- `gem/inference/video_to_anim.py`（新增，核心逻辑与 CLI）
- `scripts/video_to_anim.py`（新增，薄封装）
- `gem/motion/geometry.py`（修改：`iter_chunks` 可选返回关节变换）
- `tests/inference/test_video_to_anim.py`（新增）
- `tests/motion/test_geometry_transforms.py`（新增）

gem-x-unity：

- `.gitignore`（新增 4 条忽略规则）
- `docs/视频转动作序列.md`（新增，中文操作文档）

生成物（不入库）：

- `job_261127/motion/{native77_batch1_static.yaml, *.pt, index.json, 性能环境记录.json}`
- `job_261127/json/`（本轮只导出 `20261127-142155` 做验证）

## 约束

- 运行位置：WSL `aigc`，conda 环境 `gem-x`，仓库 `/home/hproof/git-proj/GEM-X`。
- 权重、SOMA 资产只在 WSL 仓库；Windows 仓库没有 `weights/`、`assets/soma/`。
- 单个视频 ≤60 秒；素材已确认单个视频内相机固定。
- 不修改 Unity 场景、角色、现有组件；不做 AnimationClip。
- 不在 `run` 中默认生成 JSON。

## 任务

### T1 关节变换导出能力（`gem/motion/geometry.py`）

- 给 `MotionGeometry.iter_chunks` 增加关键字参数 `include_transforms=False`。
- 为 `True` 时在 chunk 里增加 `transforms`，形状 `[B, C, 78, 4, 4]`；默认行为不变，
  不影响现有渲染调用。
- 测试 `tests/motion/test_geometry_transforms.py`：用桩 body_model 验证
  默认不含 `transforms`、开启后形状与数值正确、`_apply` 设备跟随不变。

验证：`pytest tests/motion/test_geometry_transforms.py` 通过。

### T2 帧文档转换纯函数（`gem/inference/video_to_anim.py`）

- `build_frame_document(transforms, reference_transforms, names, parents, metadata)`：
  - 去掉虚拟 Root，输出 77 个关节。
  - 位置：相机 Y 向下 → 协议 Y 向上；参考姿态先做正立校正。
  - 旋转：`basis @ R @ basis`，`scipy` 转 `xyzw` 四元数并归一化。
  - 写出 `schema_version/source/coordinates/camera_translation/joints`。
- `build_overview(entries, protocol, generator)`：概览与 totals。
- `select_motion_parameters(result, use_postprocess)`：选择 raw/修正参数，
  返回 `(parameters, postprocessed)`。
- 非法输入（关节数、非有限值、非正交旋转、父子循环）抛中文错误。
- 测试 `tests/inference/test_video_to_anim.py`：
  - 合成 78 个变换：77 个关节、四元数单位长度、头高于 Hips、位置有限。
  - 参考姿态正立、同一 Hips 原点。
  - 非法旋转/缺失关节/循环层次报错。
  - 概览 totals 与帧数一致。
  - `select_motion_parameters` 对 `postprocessing: true/false` 的选择正确。

验证：`pytest tests/inference/test_video_to_anim.py` 通过。

### T3 `.pt` → JSON 导出管线（`export`）

- 新增函数 `export_job(job, *, videos=None, device="cuda", postprocess=False, soma_assets=None, output_root=None)`。
- 读取 `motion/*.pt`，校验 `format == "gem_body_video_predictions_v1"`、`length`、
  `pred_soma_params_incam`。
- 无后处理且传 `--postprocess` 时调用 `postprocess_motion_result`（只做几何，
  不重新推理），结果只在内存中使用，不回写 `.pt`。
- 初始化 `MotionGeometry(lod="xlo", apply_correctives=False)`，逐 chunk 取 transforms。
- 参考姿态：取首帧 identity/scale + 零旋转/零位移，只算一次，所有帧共用。
- 每帧写 `json/<视频名>/frame_%06d.pose.json`，紧凑 JSON；写完写 `json/overview.json`。
- 校验每帧：位置与 `MotionGeometry` 的 `joints` 最大误差 ≤ 1e-4 米；否则报错。
- 缺失 `.pt` 不自动推理，列出缺失文件并返回非零退出码。
- `--videos` 支持文件名或 stem；`-o/--output-root` 供冒烟测试写入临时目录。

验证：对 2 秒 `outputs/smoke_motion.pt` 导出到临时目录，概览标记
`postprocessed: false`，关节位置与几何 joints 一致。

### T4 推理调度（`run`）

- 解析 job 目录顶层 `*.mp4`，按文件名排序。
- 生成 `motion/native77_batch1_static.yaml`：
  - 以 `docs/configs/body_video_native77.yaml` 为基准；
  - `pose.batch_size = 1`、`observations.batch_size = 1`、`camera.mode = "static"`；
  - checkpoint/stats 路径按配置文件位置解析后写成绝对路径；
  - 已存在时校验关键字段，不覆盖用户手改的配置（除非 `--force-config`）。
- 每段视频调用子进程：
  `sys.executable -m gem.inference motion-video --task body --input <video>
  --config <job>/motion/native77_batch1_static.yaml --device cuda --postprocess
  --soma-assets <repo>/assets/soma --output <job>/motion/<stem>.pt`
  - PATH 前置 `Path(sys.executable).parent`，保证 `ffmpeg` 可找到；
  - 设置 `OMP_NUM_THREADS/MKL_NUM_THREADS/OPENBLAS_NUM_THREADS=4`，
    `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`（沿用上次部署）；
  - stdout/stderr 实时转发到控制台，同时写 `motion/<stem>.log`。
- 已有 `.pt` 且 `postprocessing` 为真时跳过；`--force` 重跑。
- 推理期间 1 秒采样 `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`，
  记录最大值；不可用时写 `null`。
- 写 `motion/index.json`（视频、`.pt`、帧数、源帧率、后处理状态、耗时、采样显存、错误）
  和 `motion/性能环境记录.json`（复用 `collect_environment` 的行数据 + 本次耗时）。
- 单段失败时记录错误并继续下一段；全部结束有失败则退出码非零。

验证：`run --videos 20261127-142155.mp4` 能生成配置、`.pt`、索引和性能记录。

### T5 命令行入口（`scripts/video_to_anim.py`）

- 子命令 `run` / `export`：
  - `--job` 必填（WSL 可访问的路径）；
  - `--videos` 可重复或空格分隔；
  - `--device` 默认 `cuda`；`--soma-assets` 默认仓库 `assets/soma`；
  - `export` 额外支持 `--postprocess`、`-o/--output-root`；
  - `run` 额外支持 `--force`、`--force-config`、`--camera-mode`（排障用）。
- 中文帮助与错误提示，风格参考 `pose_image_cli.py`。
- 薄封装：把仓库根加入 `sys.path` 后调用 `gem.inference.video_to_anim.main()`。

### T6 Unity 仓库改动

- `.gitignore` 增加：
  ```gitignore
  /Assets/VideoToAnim/*/json/
  /Assets/VideoToAnim/*/json.meta
  /Assets/VideoToAnim/*/motion/
  /Assets/VideoToAnim/*/motion.meta
  ```
- 新增 `docs/视频转动作序列.md`，覆盖设计稿 5.6 的全部条目，命令写成
  `wsl -d aigc -- bash -lc '...'` 或先进入 WSL 的形式；包含 `.pt`/JSON 体积参考、
  静态相机说明、`export --videos` 用法、Unity 逐帧查看步骤、常见问题。

### T7 同步到 WSL 并跑单测

```bash
cp /mnt/g/git_proj/GEM-X/gem/inference/video_to_anim.py /home/hproof/git-proj/GEM-X/gem/inference/
cp /mnt/g/git_proj/GEM-X/gem/motion/geometry.py /home/hproof/git-proj/GEM-X/gem/motion/
cp /mnt/g/git_proj/GEM-X/scripts/video_to_anim.py /home/hproof/git-proj/GEM-X/scripts/
cp /mnt/g/git_proj/GEM-X/tests/inference/test_video_to_anim.py /home/hproof/git-proj/GEM-X/tests/inference/
cp /mnt/g/git_proj/GEM-X/tests/motion/test_geometry_transforms.py /home/hproof/git-proj/GEM-X/tests/motion/
```

- 运行新增测试和现有相邻测试：
  `pytest tests/inference/test_video_to_anim.py tests/motion/test_geometry_transforms.py tests/inference/test_motion.py`
- 冒烟导出：`python scripts/video_to_anim.py export --job ...` 需要一个 job 目录，
  可先对 `outputs/smoke_motion.pt` 用内部函数导出到 `/tmp/...`，
  或临时建一个 job 目录放入该 `.pt`。
- 验证：概览 `postprocessed: false`、60 帧、77 关节、位置与几何 joints 误差 ≤1e-4。

### T8 正式推理 `job_261127`

```bash
wsl -d aigc -- bash -lc '
source /home/hproof/miniconda3/etc/profile.d/conda.sh && conda activate gem-x &&
cd /home/hproof/git-proj/GEM-X &&
python scripts/video_to_anim.py run \
  --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
  --device cuda'
```

- 后台运行，预计 40–50 分钟（检测是瓶颈）；不要用短轮询等待。
- 验收：
  - 3 个 `.pt` 存在，帧数 1283 / 899 / 386，`postprocessing: true`；
  - `index.json` 与 `性能环境记录.json` 字段完整；
  - 日志无异常。

### T9 短段 JSON 验证

```bash
python scripts/video_to_anim.py export \
  --job /mnt/g/git_proj/gem-x-unity/Assets/VideoToAnim/job_261127 \
  --videos 20261127-142155.mp4 --device cuda
```

- 验收：`json/20261127-142155/` 下 386 个帧文件，`overview.json` totals 正确，
  总体积约 13 MB；抽查首/中/末帧 77 关节、数值有限。
- 其余两段默认不导出；用户需要时再跑 `export`。

### T10 Unity 侧查看（异地会话）

- 在 `G:\git_proj\gem-x-unity` 打开 Claude Code（该工程配置 UnityMCP），
  按文档挂 `PoseJsonGizmoViewer`，拖入几帧 JSON 检查姿态与参考方向。
- 记录截图或检查结论；发现问题只改导出工具或文档，不改 Unity 现有脚本。

## 验收标准

- [ ] 新增测试与相邻测试全部通过。
- [ ] 3 个 `.pt` 帧数正确且为修正后结果；索引、性能记录完整。
- [ ] `export` 对 `smoke_motion.pt` 与 `142155` 均成功，帧数、概览、体积符合预期。
- [ ] Unity 仓库 `.gitignore` 与中文文档就位。
- [ ] 未修改 Unity 场景、角色、现有组件；未生成 AnimationClip。
- [ ] Windows 与 WSL 仓库的新增文件一致（内容相同）。

## 风险与处理

| 风险 | 处理 |
| --- | --- |
| 全量推理约 45 分钟 | 后台执行，完成通知后再验收 |
| `static` 相机假设与实际不符 | 已确认单个视频内固定；保留 `--camera-mode` 排障 |
| 子进程失败或 OOM | batch=1 已在同机验证；保留日志，单段失败不影响其他段 |
| WSL 仓库漏同步 | T7 列明复制清单；运行前核对文件存在 |
| Unity 导入数百个 JSON 较慢 | 只导出需要查看的视频；验证后可直接删除 `json/` |
| `nvidia-smi` 不可用 | 显存字段写 null，不影响推理与导出 |
| 参考姿态与 Pose 模型不同源 | 使用 Motion 运行时自身的零姿态参考，保持源姿态自洽 |

## 实施顺序

T1 → T2 → T3 → T4 → T5 → T6 → T7（测试）→ T8（正式推理）→ T9（短段导出）→ T10（Unity 查看）。
T1–T7 在本次会话完成；T8 后台执行；T9 完成后交付；T10 需要 Unity 工程会话或用户操作。
