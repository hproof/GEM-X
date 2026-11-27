import json

import numpy as np
import pytest

from gem.inference.video_to_anim import (
    _clip_is_current,
    build_clip_payload,
    build_frame_document,
    build_job_config,
    build_overview,
    convert_frame,
    convert_world_frame,
    discover_videos,
    merge_overview_entries,
    select_motion_parameters,
)

NAMES = ["Hips"] + [f"Joint{index}" for index in range(1, 77)]
PARENTS = [-1] + [index - 1 for index in range(1, 77)]


def _transforms(head_y, *, hip_y=0.0, depth=3.0, head_depth=3.0):
    transforms = np.tile(np.eye(4), (78, 1, 1))
    transforms[0, :3, 3] = [0.0, 0.0, depth]
    transforms[1, :3, 3] = [0.0, hip_y, depth]
    transforms[2, :3, 3] = [0.0, head_y, head_depth]
    return transforms


def test_convert_frame_places_reference_upright_and_preserves_hips():
    posed = _transforms(head_y=-1.0, hip_y=0.2)
    reference = _transforms(head_y=1.0, hip_y=0.0, head_depth=0.0)
    converted = convert_frame(posed, reference)

    assert converted["posed_camera_position"].shape == (77, 3)
    assert converted["reference_camera_position"].shape == (77, 3)
    # 协议 Y 向上：头在 Hips 上方。
    assert converted["posed_camera_position"][1, 1] > converted["posed_camera_position"][0, 1]
    assert converted["reference_camera_position"][1, 1] > 0
    assert np.allclose(converted["camera_translation"], [0.0, -0.2, 3.0])
    # 参考姿态在换基前做了正立校正，单位旋转会变成绕 X 轴 180 度（xyzw）。
    assert np.allclose(converted["reference_world_rotation"][0], [1.0, 0.0, 0.0, 0.0])


def test_frame_document_shape_and_quaternions():
    document = build_frame_document(
        _transforms(head_y=-1.0),
        _transforms(head_y=1.0, head_depth=0.0),
        NAMES,
        PARENTS,
        {"video": "a.mp4", "frame_index": 3, "frame_time": 0.1, "fps": 30},
    )
    assert document["schema_version"] == "gemx_unity_pose_v2"
    assert document["coordinates"]["y"] == "up"
    assert len(document["joints"]) == 77
    assert document["joints"][0]["name"] == "Hips"
    assert document["joints"][0]["parent_index"] == -1
    for joint in document["joints"]:
        quaternion = np.asarray(joint["posed_world_rotation"])
        assert quaternion.shape == (4,)
        assert np.isclose(np.linalg.norm(quaternion), 1.0)
        assert np.isfinite(joint["posed_camera_position"]).all()


def test_frame_document_rejects_invalid_rotation():
    posed = _transforms(head_y=-1.0)
    posed[2, :3, :3] *= 2.0
    with pytest.raises(ValueError, match="正交"):
        convert_frame(posed, _transforms(head_y=1.0, head_depth=0.0))


def test_frame_document_rejects_cycle():
    parents = list(PARENTS)
    parents[3] = 4
    with pytest.raises(ValueError, match="循环"):
        build_frame_document(
            _transforms(head_y=-1.0),
            _transforms(head_y=1.0, head_depth=0.0),
            NAMES,
            parents,
            {},
        )


def test_overview_totals():
    entries = [
        {"output_frames": 2, "json_bytes": 10},
        {"output_frames": 3, "json_bytes": 20},
    ]
    overview = build_overview("job_1", entries, {"tool": "test"})
    assert overview["format"] == "gemx_video_to_anim_job_v1"
    assert overview["totals"] == {"videos": 2, "frames": 5, "json_bytes": 30}
    assert overview["protocol"]["joint_count"] == 77


def test_convert_world_frame_flips_z_only():
    posed = _transforms(head_y=1.6, hip_y=1.0, depth=0.0, head_depth=-0.5)
    reference = _transforms(head_y=0.6, hip_y=0.0, depth=0.0, head_depth=0.0)
    converted = convert_world_frame(posed, reference)

    assert converted["posed_world_position"].shape == (77, 3)
    # Y 不变，Z 翻转。
    assert np.allclose(converted["posed_world_position"][0], [0.0, 1.0, 0.0])
    assert np.allclose(converted["posed_world_position"][1], [0.0, 1.6, 0.5])
    assert np.allclose(converted["reference_world_position"][1], [0.0, 0.6, 0.0])
    assert np.allclose(converted["hips_world_position"], [0.0, 1.0, 0.0])
    assert np.allclose(converted["posed_world_rotation"][0], [0.0, 0.0, 0.0, 1.0])


def test_build_clip_payload_shapes_and_source():
    identity = np.tile([0.0, 0.0, 0.0, 1.0], (77, 1))
    posed = np.tile(identity, (2, 1, 1))
    hips = np.array([[0.0, 1.0, 0.0], [0.0, 1.1, 0.2]])
    reference_positions = {
        name: np.array([0.0, 1.0 if name == "Hips" else 0.5, 0.0])
        for name in ("Hips", "Head", "LeftLeg", "RightLeg")
    }
    source = {"video": "a.mp4", "model": "motion.ckpt", "postprocessed": True}
    payload = build_clip_payload(
        identity, posed, hips, reference_positions, NAMES, PARENTS, 30.0, source
    )
    assert payload["format"] == "gemx_unity_anim_clip_v1"
    assert payload["frame_count"] == 2
    assert len(payload["reference_world_rotations"]) == 77 * 4
    assert len(payload["posed_world_rotations"]) == 2 * 77 * 4
    assert len(payload["hips_world_positions"]) == 6
    assert set(payload["reference_positions"]) == {"Hips", "Head", "LeftLeg", "RightLeg"}
    assert payload["source"] == source


def test_build_clip_payload_rejects_bad_quaternion():
    identity = np.tile([0.0, 0.0, 0.0, 1.0], (77, 1))
    posed = np.tile(identity, (1, 1, 1))
    posed[0, 0] *= 2.0
    hips = np.zeros((1, 3))
    positions = {name: np.zeros(3) for name in ("Hips", "Head", "LeftLeg", "RightLeg")}
    with pytest.raises(ValueError, match="归一化"):
        build_clip_payload(identity, posed, hips, positions, NAMES, PARENTS, 30.0, {})


def test_clip_is_current_checks_format(tmp_path):
    path = tmp_path / "a.clip.json"
    assert not _clip_is_current(path)

    path.write_text("not json", encoding="utf-8")
    assert not _clip_is_current(path)

    path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    assert not _clip_is_current(path)

    path.write_text(json.dumps({"format": "gemx_unity_anim_clip_v1"}), encoding="utf-8")
    assert _clip_is_current(path)


def test_merge_overview_entries_keeps_previous_and_overrides():
    previous = [{"file": "a.mp4", "output_frames": 1}, {"file": "b.mp4", "output_frames": 2}]
    new = [{"file": "b.mp4", "output_frames": 3}, {"file": "c.mp4", "output_frames": 4}]
    merged = merge_overview_entries(previous, new)
    assert [entry["file"] for entry in merged] == ["a.mp4", "b.mp4", "c.mp4"]
    assert [entry["output_frames"] for entry in merged] == [1, 3, 4]


def test_select_motion_parameters():
    parameters = {"body_pose": object()}
    raw = {"pred_soma_params_incam": parameters}
    selected, processed = select_motion_parameters(raw)
    assert selected is parameters
    assert processed is False
    with pytest.raises(ValueError, match="后处理"):
        select_motion_parameters(raw, require_postprocessed=True)

    processed_result = {"pred_soma_params_incam": parameters, "postprocessing": True}
    selected, processed = select_motion_parameters(processed_result)
    assert selected is parameters
    assert processed is True


def test_discover_videos_filters_and_reports_missing(tmp_path):
    for name in ("b.mp4", "a.mp4"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")

    assert [path.name for path in discover_videos(tmp_path)] == ["a.mp4", "b.mp4"]
    assert [path.name for path in discover_videos(tmp_path, ["b.mp4"])] == ["b.mp4"]
    assert [path.name for path in discover_videos(tmp_path, ["a"])] == ["a.mp4"]
    with pytest.raises(ValueError, match="找不到"):
        discover_videos(tmp_path, ["missing.mp4"])


def test_build_job_config_rewrites_paths_and_overrides(tmp_path):
    base = tmp_path / "docs" / "configs" / "base.yaml"
    base.parent.mkdir(parents=True)
    base.write_text(
        "\n".join(
            [
                "pose:",
                "  checkpoint: ../../weights/body.ckpt",
                "  batch_size: 4",
                "observations:",
                "  checkpoint: ../../weights/vitpose.pth",
                "  batch_size: 4",
                "detector:",
                "  checkpoint: ../../weights/yolox.onnx",
                "motion:",
                "  checkpoint: ../../weights/motion.ckpt",
                "  stats: ../../weights/stats.npz",
                "camera:",
                "  mode: background",
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "job" / "motion" / "native77.yaml"
    build_job_config(base, output)

    import yaml

    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert config["pose"]["batch_size"] == 1
    assert config["observations"]["batch_size"] == 1
    assert config["camera"]["mode"] == "static"
    for section, key in (
        ("pose", "checkpoint"),
        ("observations", "checkpoint"),
        ("detector", "checkpoint"),
        ("motion", "checkpoint"),
        ("motion", "stats"),
    ):
        assert config[section][key].startswith(str(tmp_path))
    assert json.dumps(config)  # 可序列化
