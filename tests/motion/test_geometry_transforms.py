import torch

from gem.motion.geometry import MotionGeometry


class _StubBody:
    def __call__(
        self,
        *,
        body_pose,
        global_orient,
        identity_coeffs,
        scale_params,
        transl,
        pose2rot,
        apply_correctives,
        repose_to_bind_pose,
    ):
        count = global_orient.shape[0]
        return {
            "vertices": torch.zeros(count, 2, 3),
            "joints": torch.zeros(count, 77, 3),
            "transforms": torch.zeros(count, 78, 4, 4),
        }


def _parameters(length=5):
    return {
        "body_pose": torch.zeros(1, length, 228),
        "global_orient": torch.zeros(1, length, 3),
        "transl": torch.zeros(1, length, 3),
        "identity_coeffs": torch.zeros(1, 128),
        "scale_params": torch.zeros(1, 57),
    }


def test_iter_chunks_default_omits_transforms():
    geometry = MotionGeometry(body_model=_StubBody(), chunk_size=2)
    chunks = [chunk for _, chunk in geometry.iter_chunks(_parameters())]
    assert all(set(chunk) == {"vertices", "joints"} for chunk in chunks)
    assert [chunk["joints"].shape for chunk in chunks] == [
        (1, 2, 77, 3),
        (1, 2, 77, 3),
        (1, 1, 77, 3),
    ]


def test_iter_chunks_can_return_transforms():
    geometry = MotionGeometry(body_model=_StubBody(), chunk_size=2)
    chunks = [chunk for _, chunk in geometry.iter_chunks(_parameters(), include_transforms=True)]
    assert all("transforms" in chunk for chunk in chunks)
    assert [chunk["transforms"].shape for chunk in chunks] == [
        (1, 2, 78, 4, 4),
        (1, 2, 78, 4, 4),
        (1, 1, 78, 4, 4),
    ]
    assert chunks[0]["transforms"].dtype == torch.float32
