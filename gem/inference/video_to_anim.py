"""把视频批量转成 Motion 结果，并生成 Unity 使用的 clip.json。

``run`` 推理后直接写出 Unity 烘焙用的 ``clip.json``，``.pt`` 保留在本地；
逐帧查看用 JSON 由 ``export`` 手动导出。
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .pose_image_cli import ChineseParser

SCHEMA_VERSION = "gemx_unity_pose_v2"
MOTION_FORMAT = "gem_body_video_predictions_v1"
INDEX_FORMAT = "gemx_video_to_anim_index_v1"
OVERVIEW_FORMAT = "gemx_video_to_anim_job_v1"

COORDINATES = {
    "unit": "meters",
    "x": "right",
    "y": "up",
    "z": "forward",
    "handedness": "left",
    "quaternion_order": "xyzw",
    "rotation_space": "camera",
    "position_origin": "camera",
}

DEFAULT_FPS = 30.0
_JOINTS = 77
_SOURCE_JOINTS = 78
CLIP_FORMAT = "gemx_unity_anim_clip_v1"
UNITY_WORLD_BASIS = np.diag([1.0, 1.0, -1.0])
_CLIP_REFERENCE_JOINTS = ("Hips", "Head", "LeftLeg", "RightLeg")


def _repo_root():
    return Path(__file__).resolve().parents[2]


def _iso_now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _validate_transforms(value, count):
    """返回有限、正交且最后一行为齐次形式的世界变换。"""
    transforms = _as_numpy(value)
    if transforms.shape != (count, 4, 4):
        raise ValueError(f"关节变换数量必须为 {count}，实际为 {transforms.shape}")
    if not np.isfinite(transforms).all():
        raise ValueError("关节变换包含非有限数值")
    rotation = transforms[:, :3, :3]
    if not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=2e-4):
        raise ValueError("关节旋转必须是正交矩阵")
    if not np.allclose(np.linalg.det(rotation), 1.0, atol=2e-4):
        raise ValueError("关节旋转的行列式必须为一")
    if not np.allclose(transforms[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("关节变换最后一行的齐次形式无效")
    return transforms


def _check_hierarchy(names, parents):
    if len(names) != _JOINTS or len(parents) != _JOINTS:
        raise ValueError(f"骨架必须包含 {_JOINTS} 个关节")
    if names[0] != "Hips" or parents[0] != -1:
        raise ValueError("Hips 必须是唯一根节点")
    if len(set(names)) != len(names):
        raise ValueError("关节名称必须唯一")
    for index in range(1, _JOINTS):
        if not 0 <= parents[index] < _JOINTS or parents[index] == index:
            raise ValueError("父节点索引越界或自引用")
    for index in range(_JOINTS):
        visited = set()
        cursor = index
        while cursor != -1:
            if cursor in visited:
                raise ValueError("骨架父子关系存在循环")
            visited.add(cursor)
            cursor = parents[cursor]


def convert_frame(posed_transforms, reference_transforms):
    """把单帧 SOMA 变换转换为约定的相机坐标。

    输入均包含虚拟 Root（78 个），输出省略 Root。参考姿态先做正立校正，
    再与预测姿态一起从相机 Y 向下换基到协议 Y 向上。
    """
    posed = _validate_transforms(posed_transforms, _SOURCE_JOINTS)[1:]
    reference = _validate_transforms(reference_transforms, _SOURCE_JOINTS)[1:]
    upright = np.diag([1.0, -1.0, -1.0])
    basis = np.diag([1.0, -1.0, 1.0])
    source_root = posed[0, :3, 3].copy()
    reference_root = reference[0, :3, 3].copy()
    reference_rotation = np.einsum("ab,nbc->nac", upright, reference[:, :3, :3])
    reference_position = (reference[:, :3, 3] - reference_root) @ upright + source_root
    rotations, positions = [], []
    for rotation, position in (
        (reference_rotation, reference_position),
        (posed[:, :3, :3], posed[:, :3, 3]),
    ):
        values = basis @ rotation @ basis
        quaternion = Rotation.from_matrix(values).as_quat(canonical=True)
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
        rotations.append(quaternion)
        positions.append(position @ basis)
    return {
        "reference_world_rotation": rotations[0],
        "posed_world_rotation": rotations[1],
        "reference_camera_position": positions[0],
        "posed_camera_position": positions[1],
        "camera_translation": source_root @ basis,
    }


def build_frame_document(posed_transforms, reference_transforms, names, parents, source):
    """生成与 ``gemx_unity_pose_v2`` 兼容的单帧文档。"""
    names = [str(name) for name in names]
    parents = [int(parent) for parent in parents]
    _check_hierarchy(names, parents)
    converted = convert_frame(posed_transforms, reference_transforms)
    return {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "coordinates": COORDINATES,
        "camera_translation": converted["camera_translation"].tolist(),
        "joints": [
            {
                "name": name,
                "parent_index": parents[index],
                "reference_world_rotation": converted["reference_world_rotation"][index].tolist(),
                "posed_world_rotation": converted["posed_world_rotation"][index].tolist(),
                "reference_camera_position": converted["reference_camera_position"][
                    index
                ].tolist(),
                "posed_camera_position": converted["posed_camera_position"][index].tolist(),
            }
            for index, name in enumerate(names)
        ],
    }


def _rounded(values, digits=6):
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return [round(float(value), digits) for value in flat]


def convert_world_frame(posed_transforms, reference_transforms):
    """把世界空间 SOMA 变换转换为 Unity 左手、Y 向上的坐标。

    世界参数本身 Y 向上；换基只翻转 Z 轴，不做相机空间的正立校正。
    """
    posed = _validate_transforms(posed_transforms, _SOURCE_JOINTS)[1:]
    reference = _validate_transforms(reference_transforms, _SOURCE_JOINTS)[1:]
    basis = UNITY_WORLD_BASIS
    rotations = []
    for rotation in (reference[:, :3, :3], posed[:, :3, :3]):
        values = basis @ rotation @ basis
        quaternion = Rotation.from_matrix(values).as_quat(canonical=True)
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
        rotations.append(quaternion)
    return {
        "reference_world_rotation": rotations[0],
        "posed_world_rotation": rotations[1],
        "reference_world_position": reference[:, :3, 3] @ basis,
        "posed_world_position": posed[:, :3, 3] @ basis,
        "hips_world_position": posed[0, :3, 3] @ basis,
    }


def build_clip_payload(
    reference_rotation,
    posed_rotations,
    hips_positions,
    reference_positions,
    names,
    parents,
    fps,
    source,
):
    """生成 Unity 烘焙使用的 clip 数据；数组拍平以便 JsonUtility 解析。"""
    names = [str(name) for name in names]
    parents = [int(parent) for parent in parents]
    _check_hierarchy(names, parents)
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("帧率必须是有限正数")
    reference = np.asarray(reference_rotation, dtype=np.float64)
    posed = np.asarray(posed_rotations, dtype=np.float64)
    hips = np.asarray(hips_positions, dtype=np.float64)
    if reference.shape != (_JOINTS, 4):
        raise ValueError("参考旋转必须为 77×4")
    if posed.ndim != 3 or posed.shape[1:] != (_JOINTS, 4):
        raise ValueError("预测旋转必须为帧数×77×4")
    if hips.shape != (posed.shape[0], 3):
        raise ValueError("Hips 位置必须为帧数×3")
    for label, values in (("参考旋转", reference), ("预测旋转", posed), ("Hips 位置", hips)):
        if not np.isfinite(values).all():
            raise ValueError(f"{label}包含非有限数值")
    if not np.allclose(np.linalg.norm(reference, axis=1), 1.0, atol=2e-4):
        raise ValueError("参考旋转四元数未归一化")
    if not np.allclose(np.linalg.norm(posed, axis=2), 1.0, atol=2e-4):
        raise ValueError("预测旋转四元数未归一化")
    positions = {}
    for name in _CLIP_REFERENCE_JOINTS:
        value = reference_positions.get(name)
        if value is None:
            raise ValueError(f"缺少校准参考位置：{name}")
        value = np.asarray(value, dtype=np.float64).reshape(-1)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"校准参考位置无效：{name}")
        positions[name] = _rounded(value)
    return {
        "format": CLIP_FORMAT,
        "fps": round(fps, 6),
        "frame_count": int(posed.shape[0]),
        "joint_names": names,
        "parent_indices": parents,
        "reference_world_rotations": _rounded(reference),
        "posed_world_rotations": _rounded(posed),
        "hips_world_positions": _rounded(hips),
        "reference_positions": positions,
        "source": source,
    }


def select_world_parameters(result, *, require_postprocessed=False):
    """返回世界空间参数和后处理状态。"""
    processed = bool(result.get("postprocessing"))
    if require_postprocessed and not processed:
        raise ValueError("输入 .pt 没有后处理结果；请先执行接触/IK 修正")
    parameters = result.get("pred_soma_params_global")
    if not isinstance(parameters, dict) or "body_pose" not in parameters:
        raise ValueError("输入 .pt 缺少 pred_soma_params_global")
    return parameters, processed


def _clip_is_current(path):
    """clip.json 存在、可解析且格式为当前版本。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("format") == CLIP_FORMAT


def _clip_geometry(soma_assets, device):
    """构造转换 clip 所需的 SOMA 几何与关节拓扑。"""
    from gem.motion.geometry import MotionGeometry

    geometry = MotionGeometry(
        soma_assets, device=device, chunk_size=64, lod="xlo", apply_correctives=False
    )
    names, parents = joint_topology(geometry)
    indices = {name: index for index, name in enumerate(names)}
    for name in _CLIP_REFERENCE_JOINTS:
        if name not in indices:
            raise ValueError(f"骨架缺少校准关节：{name}")
    return geometry, names, parents, indices


def build_clip_from_result(result, geometry, names, parents, indices, *, label=""):
    """把单段 Motion 结果转换为 Unity 烘焙用的 clip payload。"""
    parameters, processed = select_world_parameters(result)
    meta = _result_source(result)
    reference = reference_transforms(geometry, parameters)
    reference_rotation = None
    reference_positions = None
    posed_frames = []
    hips_positions = []
    index = 0
    for _, chunk in geometry.iter_chunks(parameters, include_transforms=True):
        transforms = chunk["transforms"][0].numpy()
        joints = chunk["joints"][0].numpy()
        error = float(np.abs(transforms[:, 1:, :3, 3] - joints).max())
        if error > 1e-4:
            raise ValueError(f"{label}第 {index} 帧重建误差 {error:.6f} 米，超过 1e-4")
        for frame_transforms in transforms:
            converted = convert_world_frame(frame_transforms, reference)
            if reference_rotation is None:
                reference_rotation = converted["reference_world_rotation"]
                reference_positions = {
                    name: converted["reference_world_position"][indices[name]]
                    for name in _CLIP_REFERENCE_JOINTS
                }
            posed_frames.append(converted["posed_world_rotation"])
            hips_positions.append(converted["hips_world_position"])
            index += 1
    expected = int(np.asarray(_as_numpy(result["length"]).reshape(-1)[0]))
    if index != expected:
        raise ValueError(f"{label}导出 {index} 帧，与 .pt 的 {expected} 帧不一致")
    fps = float(result.get("sampling_fps") or DEFAULT_FPS)
    source = {
        "video": meta["path"],
        "model": meta["model"],
        "postprocessed": processed,
    }
    payload = build_clip_payload(
        reference_rotation,
        np.stack(posed_frames),
        np.stack(hips_positions),
        reference_positions,
        names,
        parents,
        fps,
        source,
    )
    return payload, processed


def export_clip_job(
    job,
    *,
    videos=None,
    device="cuda",
    postprocess=False,
    soma_assets=None,
    output_root=None,
):
    """把已有 .pt 转成 Unity 烘焙使用的 clip.json；不重新推理。"""
    if postprocess:
        from .postprocess import postprocess_motion_result

    job = Path(job)
    motion_dir = job / "motion"
    selected = discover_videos(job, videos)
    missing = [video.name for video in selected if not (motion_dir / f"{video.stem}.pt").is_file()]
    if missing:
        raise FileNotFoundError("缺少 Motion 产物：" + "、".join(missing))
    soma_assets = Path(soma_assets or (_repo_root() / "assets" / "soma"))
    if not soma_assets.is_dir():
        raise FileNotFoundError(f"SOMA 资产目录不存在：{soma_assets}")
    output_root = Path(output_root or (job / "clip"))
    output_root.mkdir(parents=True, exist_ok=True)

    geometry, names, parents, indices = _clip_geometry(soma_assets, device)

    entries = []
    for video in selected:
        pt_path = motion_dir / f"{video.stem}.pt"
        result = load_result(pt_path)
        if postprocess and not result.get("postprocessing"):
            result = postprocess_motion_result(
                result, soma_assets=str(soma_assets), device=device
            )
        payload, processed = build_clip_from_result(
            result, geometry, names, parents, indices, label=video.name
        )
        clip_path = output_root / f"{video.stem}.clip.json"
        size = _write_json(clip_path, payload, compact=True)
        entries.append(
            {
                "file": video.name,
                "clip": str(clip_path),
                "frames": payload["frame_count"],
                "fps": payload["fps"],
                "bytes": size,
                "postprocessed": processed,
            }
        )
    return entries


def merge_overview_entries(previous_entries, new_entries):
    """保留之前已导出的视频，用本次结果覆盖同名条目。"""
    merged = {
        entry["file"]: entry
        for entry in previous_entries
        if isinstance(entry, dict) and entry.get("file")
    }
    for entry in new_entries:
        merged[entry["file"]] = entry
    return [merged[name] for name in sorted(merged)]


def build_overview(job_name, entries, generator):
    """汇总已导出的视频，生成 job 级概览。"""
    return {
        "format": OVERVIEW_FORMAT,
        "job": job_name,
        "generated_at": _iso_now(),
        "generator": generator,
        "protocol": {
            "schema_version": SCHEMA_VERSION,
            "fps": DEFAULT_FPS,
            "coordinates": COORDINATES,
            "joint_count": _JOINTS,
            "reference_policy": "first_frame_identity",
        },
        "videos": entries,
        "totals": {
            "videos": len(entries),
            "frames": sum(int(entry["output_frames"]) for entry in entries),
            "json_bytes": sum(int(entry.get("json_bytes", 0)) for entry in entries),
        },
    }


def select_motion_parameters(result, *, require_postprocessed=False):
    """返回相机空间参数和后处理状态；必要时拒绝原始结果。"""
    processed = bool(result.get("postprocessing"))
    if require_postprocessed and not processed:
        raise ValueError("输入 .pt 没有后处理结果；请先执行接触/IK 修正")
    parameters = result.get("pred_soma_params_incam")
    if not isinstance(parameters, dict) or "body_pose" not in parameters:
        raise ValueError("输入 .pt 缺少 pred_soma_params_incam")
    return parameters, processed


def discover_videos(job, videos=None):
    """按文件名列出 job 目录顶层的视频；可只保留指定名称或 stem。"""
    job = Path(job)
    if not job.is_dir():
        raise ValueError(f"作业目录不存在：{job}")
    found = sorted(
        (path for path in job.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: path.name,
    )
    if not found:
        raise ValueError(f"作业目录中没有 mp4 视频：{job}")
    if not videos:
        return found
    selected, missing = [], []
    for requested in videos:
        matches = [path for path in found if path.name == requested or path.stem == requested]
        if matches:
            selected.extend(matches)
        else:
            missing.append(requested)
    if missing:
        raise ValueError("找不到指定视频：" + "、".join(missing))
    unique = {}
    for path in selected:
        unique[path.name] = path
    return [unique[name] for name in sorted(unique)]


def _resolve_config_paths(config, base_path):
    base = Path(base_path).resolve().parent
    for section, key in (
        ("pose", "checkpoint"),
        ("observations", "checkpoint"),
        ("detector", "checkpoint"),
        ("motion", "checkpoint"),
        ("motion", "stats"),
    ):
        value = config.get(section, {}).get(key)
        if value is None:
            continue
        path = Path(value)
        config[section][key] = str(path if path.is_absolute() else (base / path).resolve())
    return config


def build_job_config(base_config_path, output_path, *, camera_mode="static"):
    """生成 batch 1、指定相机模式、绝对权重路径的作业配置。"""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 运行环境已安装
        raise RuntimeError("生成作业配置需要 PyYAML") from exc
    base_config_path = Path(base_config_path)
    config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"基础配置不是 YAML 映射：{base_config_path}")
    config.setdefault("pose", {})["batch_size"] = 1
    config.setdefault("observations", {})["batch_size"] = 1
    config.setdefault("camera", {})["mode"] = camera_mode
    _resolve_config_paths(config, base_config_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return config


def _config_is_current(path, camera_mode):
    try:
        import yaml

        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ImportError, ValueError):
        return False
    return (
        config.get("pose", {}).get("batch_size") == 1
        and config.get("observations", {}).get("batch_size") == 1
        and config.get("camera", {}).get("mode") == camera_mode
    )


def ensure_job_config(job, repo_root, *, camera_mode="static", force=False):
    """确保作业配置存在且关键字段正确；不静默覆盖用户手改的配置。"""
    path = Path(job) / "motion" / "native77_batch1_static.yaml"
    if path.is_file() and not force:
        if not _config_is_current(path, camera_mode):
            raise ValueError(
                f"作业配置与预期不一致：{path}；确认后加 --force-config 重新生成"
            )
        return path
    base = Path(repo_root) / "docs" / "configs" / "body_video_native77.yaml"
    if not base.is_file():
        raise ValueError(f"缺少基础配置：{base}")
    build_job_config(base, path, camera_mode=camera_mode)
    return path


def joint_topology(geometry):
    """返回公共 77 关节的名称和父索引（省略虚拟 Root）。"""
    runtime = geometry.body_model.runtime
    names = [str(name) for name in runtime.public_joint_names]
    if len(names) != _SOURCE_JOINTS or names[1] != "Hips":
        raise ValueError("SOMA 公共骨架必须包含虚拟 Root 和 77 个预测关节")
    parents = runtime.public_joint_parent_ids[1:].cpu().numpy().copy() - 1
    parents[0] = -1
    _check_hierarchy(names[1:], parents)
    return names[1:], parents


def _first_feature(parameters, name):
    import torch

    value = parameters[name]
    if value.ndim == 2:
        selected = value
    else:
        selected = value[:, :1].reshape(value.shape[0], *value.shape[2:])
    return selected.to(dtype=torch.float32)


def reference_transforms(geometry, parameters):
    """用首帧身份/骨长和零旋转计算整段视频共用的参考姿态。"""
    import torch

    body_pose = _first_feature(parameters, "body_pose")
    global_orient = _first_feature(parameters, "global_orient")
    identity = _first_feature(parameters, "identity_coeffs")
    scale = _first_feature(parameters, "scale_params")
    values = {
        "body_pose": torch.zeros_like(body_pose, device=geometry.device),
        "global_orient": torch.zeros_like(global_orient, device=geometry.device),
        "identity_coeffs": identity.to(geometry.device),
        "scale_params": scale.to(geometry.device),
        "transl": torch.zeros((1, 3), dtype=torch.float32, device=geometry.device),
    }
    with torch.inference_mode():
        output = geometry.body_model(
            **values,
            pose2rot=True,
            apply_correctives=geometry.apply_correctives,
            repose_to_bind_pose=True,
        )
    transforms = output.get("transforms")
    if transforms is None:
        raise ValueError("SOMA 运行时没有返回关节变换")
    return transforms[0].detach().cpu().numpy()


def load_result(path):
    """读取并校验保存的 Motion 预测。"""
    import torch

    try:
        result = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"无法读取 {path}：{exc}") from exc
    if not isinstance(result, dict) or result.get("format") != MOTION_FORMAT:
        raise ValueError(f"{path} 不是 GEM-X Motion 预测")
    if "pred_soma_params_incam" not in result or "length" not in result:
        raise ValueError(f"{path} 缺少 Motion 参数或帧数")
    return result


def _job_camera_mode(job):
    path = Path(job) / "motion" / "native77_batch1_static.yaml"
    try:
        import yaml

        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ImportError, ValueError):
        return None
    return (config.get("camera") or {}).get("mode")


def _result_source(result):
    video = result.get("video") or {}
    source = video.get("source") or {}
    normalized = video.get("normalized") or {}
    fps = float(result.get("sampling_fps") or DEFAULT_FPS)
    width = int(normalized.get("width") or source.get("width") or 0)
    height = int(normalized.get("height") or source.get("height") or 0)
    checkpoint = ((result.get("release") or {}).get("motion") or {}).get("checkpoint")
    return {
        "path": source.get("path"),
        "fps": fps,
        "width": width,
        "height": height,
        "source_fps": float(source.get("fps") or fps),
        "source_frames": int(source.get("frame_count") or 0),
        "source_duration": float(source.get("duration") or 0.0),
        "model": Path(checkpoint).name if checkpoint else None,
        "camera_mode": (result.get("camera") or {}).get("mode"),
    }


def _frame_source(meta, index):
    return {
        "video": meta["path"],
        "video_size": [meta["width"], meta["height"]],
        "frame_index": index,
        "frame_time": index / meta["fps"],
        "fps": meta["fps"],
        "model": meta["model"],
        "soma_version": "0.3.3",
        "reference_pose_version": "0.2.0",
        "geometry_profile": "motion_runtime",
    }


def _write_json(path, payload, *, compact):
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _generator_info(device, postprocessed):
    info = {
        "tool": "scripts/video_to_anim.py",
        "python": platform.python_version(),
        "device": str(device),
        "postprocessed": bool(postprocessed),
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        ).stdout.strip()
        if commit:
            info["gem_x_commit"] = commit
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch

        info["torch"] = str(torch.__version__)
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(torch.device(device))
    except (ImportError, RuntimeError):
        pass
    return info


def export_job(
    job,
    *,
    videos=None,
    device="cuda",
    postprocess=False,
    soma_assets=None,
    output_root=None,
):
    """把已有 .pt 转成概览和逐帧 JSON；不重新推理。"""
    from gem.motion.geometry import MotionGeometry

    if postprocess:
        from .postprocess import postprocess_motion_result

    job = Path(job)
    motion_dir = job / "motion"
    selected = discover_videos(job, videos)
    missing = [video.name for video in selected if not (motion_dir / f"{video.stem}.pt").is_file()]
    if missing:
        raise FileNotFoundError("缺少 Motion 产物：" + "、".join(missing))
    soma_assets = Path(soma_assets or (_repo_root() / "assets" / "soma"))
    if not soma_assets.is_dir():
        raise FileNotFoundError(f"SOMA 资产目录不存在：{soma_assets}")
    output_root = Path(output_root or (job / "json"))
    output_root.mkdir(parents=True, exist_ok=True)

    geometry = MotionGeometry(
        soma_assets, device=device, chunk_size=64, lod="xlo", apply_correctives=False
    )
    names, parents = joint_topology(geometry)
    job_camera_mode = _job_camera_mode(job)
    entries = []
    processed_flags = []
    for video in selected:
        pt_path = motion_dir / f"{video.stem}.pt"
        result = load_result(pt_path)
        if postprocess and not result.get("postprocessing"):
            result = postprocess_motion_result(
                result, soma_assets=str(soma_assets), device=device
            )
        parameters, processed = select_motion_parameters(result)
        processed_flags.append(processed)
        meta = _result_source(result)
        meta["camera_mode"] = meta["camera_mode"] or job_camera_mode
        reference = reference_transforms(geometry, parameters)
        frame_dir = output_root / video.stem
        frame_dir.mkdir(parents=True, exist_ok=True)
        for stale in frame_dir.glob("frame_*.pose.json"):
            stale.unlink()
        json_bytes = 0
        index = 0
        for _, chunk in geometry.iter_chunks(parameters, include_transforms=True):
            transforms = chunk["transforms"][0].numpy()
            joints = chunk["joints"][0].numpy()
            error = float(np.abs(transforms[:, 1:, :3, 3] - joints).max())
            if error > 1e-4:
                raise ValueError(
                    f"{video.name} 第 {index} 帧重建误差 {error:.6f} 米，超过 1e-4"
                )
            for frame_transforms in transforms:
                document = build_frame_document(
                    frame_transforms,
                    reference,
                    names,
                    parents,
                    _frame_source(meta, index),
                )
                json_bytes += _write_json(
                    frame_dir / f"frame_{index:06d}.pose.json", document, compact=True
                )
                index += 1
        expected = int(np.asarray(_as_numpy(result["length"]).reshape(-1)[0]))
        if index != expected:
            raise ValueError(f"{video.name} 导出 {index} 帧，与 .pt 的 {expected} 帧不一致")
        entries.append(
            {
                "file": video.name,
                "json_dir": video.stem,
                "source_fps": meta["source_fps"],
                "source_frames": meta["source_frames"],
                "source_duration": meta["source_duration"],
                "output_frames": index,
                "output_fps": meta["fps"],
                "camera_mode": meta["camera_mode"],
                "postprocessed": processed,
                "json_bytes": json_bytes,
                "notes": "",
            }
        )

    overview_path = output_root / "overview.json"
    previous = []
    if overview_path.is_file():
        try:
            previous = json.loads(overview_path.read_text(encoding="utf-8")).get("videos", [])
        except (OSError, ValueError):
            previous = []
    entries = merge_overview_entries(previous, entries)
    overview = build_overview(
        job.name, entries, _generator_info(device, all(processed_flags))
    )
    _write_json(overview_path, overview, compact=False)
    return overview


def _sample_gpu_memory():
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = []
    for line in completed.stdout.splitlines():
        line = line.strip().split()[0] if line.strip() else ""
        if line.isdigit():
            values.append(int(line))
    return max(values) if values else None


def _run_with_logging(command, *, cwd, env, log_path, device):
    peak = None
    log_path = Path(log_path)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def relay():
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

        thread = threading.Thread(target=relay, daemon=True)
        thread.start()
        while process.poll() is None:
            sample = _sample_gpu_memory()
            if sample is not None:
                peak = sample if peak is None else max(peak, sample)
            time.sleep(1.0)
        thread.join()
    return process.returncode, peak


def _pt_metadata(path):
    result = load_result(path)
    source = _result_source(result)
    return {
        "frames": int(np.asarray(_as_numpy(result["length"]).reshape(-1)[0])),
        "fps": source["fps"],
        "postprocessed": bool(result.get("postprocessing")),
        "source_fps": source["source_fps"],
        "source_frames": source["source_frames"],
        "source_duration": source["source_duration"],
        "camera_mode": source["camera_mode"],
    }


def _inference_command(video, config, output, soma_assets, device):
    return [
        sys.executable,
        "-m",
        "gem.inference",
        "motion-video",
        "--task",
        "body",
        "--input",
        str(video),
        "--config",
        str(config),
        "--device",
        str(device),
        "--postprocess",
        "--soma-assets",
        str(soma_assets),
        "--output",
        str(output),
    ]


def run_job(
    job,
    *,
    videos=None,
    device="cuda",
    force=False,
    force_config=False,
    camera_mode="static",
    soma_assets=None,
):
    """为每段视频推理生成 .pt，并写出 Unity 使用的 clip.json。"""
    from .pose_environment import collect_environment

    job = Path(job)
    repo_root = _repo_root()
    selected = discover_videos(job, videos)
    motion_dir = job / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    config = ensure_job_config(
        job, repo_root, camera_mode=camera_mode, force=force_config
    )
    soma_assets = Path(soma_assets or (repo_root / "assets" / "soma"))
    if not soma_assets.is_dir():
        raise FileNotFoundError(f"SOMA 资产目录不存在：{soma_assets}")

    environment = dict(os.environ)
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get(
        "PATH", ""
    )
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[name] = "4"
    environment["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

    records = []
    failed = False
    clip_dir = job / "clip"
    clip_geometry = None
    for video in selected:
        pt_path = motion_dir / f"{video.stem}.pt"
        clip_path = clip_dir / f"{video.stem}.clip.json"
        log_path = motion_dir / f"{video.stem}.log"
        record = {
            "file": video.name,
            "pt": f"motion/{video.stem}.pt",
            "clip": f"clip/{video.stem}.clip.json",
        }
        started = time.perf_counter()

        metadata = None
        pt_ready = False
        if pt_path.is_file() and not force:
            try:
                metadata = _pt_metadata(pt_path)
            except ValueError:
                metadata = None
            pt_ready = bool(metadata and metadata["postprocessed"])

        if not force and _clip_is_current(clip_path):
            record["status"] = "cached"
            record["clip_status"] = "cached"
            record["clip_bytes"] = clip_path.stat().st_size
            record["inference_seconds"] = 0.0
            record["sampled_gpu_memory_mib"] = None
            if metadata is not None:
                record.update(metadata)
                record["camera_mode"] = camera_mode
            records.append(record)
            print(f"已存在 clip.json，跳过：{clip_path}", flush=True)
            continue

        needs_inference = not pt_ready
        if needs_inference:
            command = _inference_command(video, config, pt_path, soma_assets, device)
            code, peak = _run_with_logging(
                command, cwd=repo_root, env=environment, log_path=log_path, device=device
            )
            seconds = time.perf_counter() - started
            record["inference_seconds"] = round(seconds, 2)
            record["sampled_gpu_memory_mib"] = peak
            record["log"] = f"motion/{video.stem}.log"
            if code != 0:
                record["status"] = "failed"
                record["error"] = f"推理进程退出码 {code}，详见 {log_path}"
                failed = True
                records.append(record)
                print(record["error"], file=sys.stderr, flush=True)
                continue
            try:
                metadata = _pt_metadata(pt_path)
            except ValueError as exc:
                record["status"] = "failed"
                record["error"] = str(exc)
                failed = True
                records.append(record)
                print(record["error"], file=sys.stderr, flush=True)
                continue
        else:
            record["inference_seconds"] = 0.0
            record["sampled_gpu_memory_mib"] = None

        record.update(metadata)
        record["camera_mode"] = camera_mode

        try:
            if clip_geometry is None:
                clip_geometry = _clip_geometry(soma_assets, device)
            geometry, names, parents, indices = clip_geometry
            result = load_result(pt_path)
            payload, processed = build_clip_from_result(
                result, geometry, names, parents, indices, label=video.name
            )
            clip_dir.mkdir(parents=True, exist_ok=True)
            size = _write_json(clip_path, payload, compact=True)
        except (OSError, ValueError, KeyError) as exc:
            record["status"] = "failed"
            record["clip_status"] = "failed"
            record["error"] = f"生成 clip.json 失败：{exc}"
            failed = True
            records.append(record)
            print(record["error"], file=sys.stderr, flush=True)
            continue

        record["status"] = "generated" if needs_inference else "converted"
        record["clip_status"] = "generated"
        record["clip_bytes"] = size
        records.append(record)
        print(f"已生成 clip：{clip_path}", flush=True)

    index = {
        "format": INDEX_FORMAT,
        "job": job.name,
        "generated_at": _iso_now(),
        "config": "motion/native77_batch1_static.yaml",
        "videos": records,
    }
    _write_json(motion_dir / "index.json", index, compact=False)
    performance = {
        "生成时间": index["generated_at"],
        "作业": job.name,
        "运行环境": collect_environment(device, detector_device="cpu"),
        "视频": records,
    }
    _write_json(motion_dir / "性能环境记录.json", performance, compact=False)
    return 0 if not failed else 1


def build_parser():
    root = _repo_root()
    parser = ChineseParser(description="把视频批量转成 Motion 结果，并按需导出 Unity 姿态 JSON")
    commands = parser.add_subparsers(dest="command", required=True, title="子命令")
    run = commands.add_parser(
        "run", help="推理并生成 .pt 与 clip.json", description="推理并生成 .pt 与 clip.json"
    )
    export = commands.add_parser(
        "export", help="从 .pt 导出 JSON", description="从已有 .pt 导出概览和逐帧 JSON"
    )
    clip = commands.add_parser(
        "clip", help="从 .pt 导出 Unity Clip 数据", description="从已有 .pt 导出 Unity 烘焙用 clip.json"
    )
    for sub in (run, export, clip):
        sub.add_argument("--job", required=True, type=Path, help="包含 mp4 的作业目录")
        sub.add_argument("--videos", nargs="+", help="只处理指定视频（文件名或 stem）")
        sub.add_argument("--device", default="cuda", help="推理或几何设备")
        sub.add_argument(
            "--soma-assets",
            type=Path,
            default=root / "assets/soma",
            help="SOMA 资产目录",
        )
    run.add_argument("--force", action="store_true", help="忽略已有产物，重新推理并生成 clip.json")
    run.add_argument(
        "--force-config", action="store_true", help="重新生成作业配置"
    )
    run.add_argument(
        "--camera-mode",
        default="static",
        choices=("static", "background", "provided"),
        help="相机模式，默认 static",
    )
    export.add_argument(
        "--postprocess", action="store_true", help="导出前执行接触/IK 修正（不重新推理）"
    )
    export.add_argument(
        "-o", "--output-root", type=Path, help="JSON 输出根目录，默认 <job>/json"
    )
    clip.add_argument(
        "--postprocess", action="store_true", help="导出前执行接触/IK 修正（不重新推理）"
    )
    clip.add_argument(
        "-o", "--output-root", type=Path, help="clip 输出根目录，默认 <job>/clip"
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_job(
                args.job,
                videos=args.videos,
                device=args.device,
                force=args.force,
                force_config=args.force_config,
                camera_mode=args.camera_mode,
                soma_assets=args.soma_assets,
            )
        if args.command == "clip":
            entries = export_clip_job(
                args.job,
                videos=args.videos,
                device=args.device,
                postprocess=args.postprocess,
                soma_assets=args.soma_assets,
                output_root=args.output_root,
            )
            total = sum(entry["bytes"] for entry in entries)
            print(
                f"已生成 {len(entries)} 个 clip.json，共 {total / 1024**2:.1f} MiB。",
                flush=True,
            )
            return 0
        overview = export_job(
            args.job,
            videos=args.videos,
            device=args.device,
            postprocess=args.postprocess,
            soma_assets=args.soma_assets,
            output_root=args.output_root,
        )
        totals = overview["totals"]
        print(
            f"已导出 {totals['videos']} 段视频、{totals['frames']} 帧，"
            f"共 {totals['json_bytes'] / 1024**2:.1f} MiB。",
            flush=True,
        )
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        return 1
