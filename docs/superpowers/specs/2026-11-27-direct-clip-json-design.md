# 推理后直接生成 Unity clip.json 设计

日期：2026 年 11 月 27 日。
关联：`2026-11-27-video-to-anim-json-design.md`、`2026-11-27-animation-clip-design.md`。
本文取代这两份设计中“`clip` 必须手动作为第二步”的部分，其余不变。

## 一、意图与动机

现在生成 Unity AnimationClip 要三步：`run` 出 `.pt` → 手动跑 `clip` 出 `clip.json`
→ Unity 烘焙。用户希望 WSL 侧产出时就把 Unity 要的 json 一并生成，Unity 拿到即用。

关键澄清：`.pt` 仍留在 WSL 的 `motion/` 下，不删除，只是不再需要手动转一次；
用户关心的是 **Unity 侧的 `clip/` 里有最新 json**。逐帧 `json/` 不再由 `run` 产出。

## 二、目标与非目标

目标：

- 一次 `run` 完成“推理（或复用已有 `.pt`）→ 写出 `clip/<视频名>.clip.json`”。
- 已有 `.pt` 但没有 `clip.json` 时，只转换、不重新推理。
- Unity 侧看到 `clip.json` 即为最新，不再需要过期检查。

非目标：

- 不删除、不迁移 `.pt`；不给 `run` 增加保留/清理开关。
- 不改推理 CLI（`gem.inference motion-video`）。
- 不产出逐帧查看用 `json/`；需要时仍手动跑 `export`。
- `clip` / `export` 子命令继续保留，用于旧 `.pt` 补转和查看。

反目标：

- 不因为生成 json 失败而丢掉已完成的推理结果。
- 不让 Unity 在 `clip.json` 缺失或不完整时静默生成半个 `.anim`。
- 不保留“允许过期数据”这类已经没有意义的开关。

## 三、方案

### 3.1 转换位置

| 方案 | 取舍 |
| --- | --- |
| **父进程编排（已选）** | 推理子进程照旧写 `.pt`，`run_job` 随后复用现有转换逻辑写 `clip.json`；改动集中、代码已验证 |
| 推理进程内直接写 json | 少一次落盘读回；但把 Unity 专用格式耦合进通用推理 CLI，测试与出错面更大 |

选父进程编排。`.pt` 本来就保留，所以不需要临时目录和清理逻辑。

### 3.2 复用方式

把 `export_clip_job` 中“单个 `.pt` → payload”的部分抽成纯函数（暂名
`build_clip_from_result`），`export_clip_job` 和 `run_job` 共用：

```text
load_result(.pt)
  → 可选后处理
  → select_world_parameters
  → MotionGeometry 逐帧 FK + convert_world_frame
  → build_clip_payload
```

`run_job` 只在确实需要转换时才构造 `MotionGeometry`（全部命中缓存时不加载 SOMA）。

### 3.3 缓存与跳过规则

对每段视频：

1. `clip.json` 存在、可解析、`format` 是当前 `CLIP_FORMAT`、且未传 `--force` → 全部跳过。
2. 否则：`.pt` 存在且已后处理 → 不推理，直接从 `.pt` 转换。
3. 否则：推理（现有子进程命令，含 `--postprocess`），成功后转换。
4. `--force`：重新推理并重新转换，覆盖 `clip.json`。

现有三份 `.pt` 走规则 2 完成迁移，不重新推理。

### 3.4 失败处理

- 推理失败：与现在一致，记录 `failed`，继续下一段。
- 转换失败：`.pt` 保留；该段记录 `clip_failed` 和错误信息，退出码非零。
  用户可直接重跑 `run` 重试转换，不会再推理。

### 3.5 数据与索引

- `clip.json` 的 `source` 只保留 `video`、`model`、`postprocessed`；
  删除 `pt_windows_path`、`pt_size`、`pt_mtime_ns`。
- `motion/index.json` 每段增加 `clip`（相对路径）、`clip_bytes`、`clip_status`。
- `motion/` 目录、文件名与 `性能环境记录.json` 保持不变。

### 3.6 Unity 侧

- 删除 `VideoToAnimClipBaker.IsSourceCurrent`、`Bake` 的 `allowStale` 参数、
  窗口里的“允许过期数据”开关及相关提示。
- `PoseClipSource` 删除 `pt_*` 字段；旧 `clip.json` 里的多余字段由
  `JsonUtility` 忽略，仍可正常解析。
- 其余烘焙逻辑不变。

## 四、留给构建者

- 抽取函数的具体名称与签名，以及是否顺带把 `export_clip_job` 的逐帧循环
  也拆小；以测试可读性为准。
- `run_job` 与 `export_clip_job` 共享的帧数一致性校验放置位置。
- 文档中“两步流程”的措辞与旧命令的标注方式。

## 五、验收标准

- [ ] 删除 `clip.json` 后重跑 `run`，只转换、不重新推理，且 `clip.json` 正确。
- [ ] 无 `.pt` 时 `run` 正常推理并直接产出 `clip.json`。
- [ ] `--force` 重新推理并覆盖 `clip.json`。
- [ ] 转换失败时 `.pt` 保留、状态可辨、退出码非零，重跑可恢复。
- [ ] 生成的 `clip.json` 不含 `pt_*` 字段；Unity 窗口不再出现过期开关。
- [ ] Unity 烘焙旧、新两种 `clip.json` 均正常。
- [ ] Python 相关测试与 ruff 通过；Unity EditMode 测试通过。
- [ ] `docs/视频转动作序列.md` 改成两步流程，并说明 `.pt` 仍留在 WSL。
