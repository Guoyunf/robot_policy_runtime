"""Compact HDF5 episode format used by the collector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .tactile import TACTILE_FORCE_SHAPE


# Keep the semantic wrist feature name used by the policy server.
CAMERA_NAME = "cam_left_wrist"
STATE_DIMENSION = 7


@dataclass
class RecordedFrame:
    image: np.ndarray
    qpos: np.ndarray
    eef_pose: np.ndarray
    gripper_effort: float
    tactile: dict[str, np.ndarray] | None = None


def next_episode_index(task_dir: Path) -> int:
    """Return the next available ``episode_N`` index without touching files."""

    if not task_dir.exists():
        return 0
    indices = []
    for path in task_dir.glob("episode_*.hdf5"):
        try:
            indices.append(int(path.stem.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return max(indices, default=-1) + 1


def save_episode(
    episode_path: Path,
    frames: list[RecordedFrame],
    instruction: str,
    fps: int,
    tactile_sensor_map: dict[str, str] | None = None,
) -> None:
    """Save one self-contained, seven-dimensional robot episode."""

    if len(frames) < 2:
        raise ValueError("At least two frames are required to build next-state actions")

    images = np.stack([frame.image for frame in frames]).astype(np.uint8, copy=False)
    qpos = np.stack([frame.qpos for frame in frames]).astype(np.float32, copy=False)
    eef_pose = np.stack([frame.eef_pose for frame in frames]).astype(
        np.float32, copy=False
    )
    effort = np.zeros_like(qpos)
    effort[:, -1] = np.asarray(
        [frame.gripper_effort for frame in frames], dtype=np.float32
    )
    qvel = np.zeros_like(qpos)

    tactile_present = any(frame.tactile is not None for frame in frames)
    tactile_stacks: dict[str, np.ndarray] = {}
    if tactile_present:
        if not all(frame.tactile is not None for frame in frames):
            raise ValueError("Tactile data must be present for every recorded frame")
        for side in ("left", "right"):
            values = [frame.tactile[side] for frame in frames]
            stack = np.stack(values).astype(np.float32, copy=False)
            if stack.shape != (len(frames), *TACTILE_FORCE_SHAPE):
                raise ValueError(
                    f"Expected {side} tactile data shaped "
                    f"(T,{','.join(map(str, TACTILE_FORCE_SHAPE))}), got {stack.shape}"
                )
            tactile_stacks[side] = stack

    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected RGB images shaped (T,H,W,3), got {images.shape}")
    if qpos.shape != (len(frames), STATE_DIMENSION):
        raise ValueError(f"Expected qpos shaped (T,7), got {qpos.shape}")
    if eef_pose.shape != qpos.shape:
        raise ValueError(f"Expected eef_pose shaped {qpos.shape}, got {eef_pose.shape}")

    # The action at frame i is the next observed joint target. The final
    # action is kept for compatibility but conversion scripts exclude it.
    action = qpos.copy()
    action[:-1] = qpos[1:]

    episode_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(episode_path, "w") as root:
        root.attrs["hardware"] = "piper_realsense_wrist"
        root.attrs["state_dimensions"] = STATE_DIMENSION
        root.attrs["actual_camera"] = CAMERA_NAME
        root.attrs["fps"] = fps
        root.attrs["instruction"] = instruction
        root.attrs["action_semantics"] = "next observed qpos"
        root.attrs["tactile_present"] = tactile_present

        observations = root.create_group("observations")
        images_group = observations.create_group("images")
        image_dataset = images_group.create_dataset(
            CAMERA_NAME,
            data=images,
            dtype="uint8",
            chunks=(1, images.shape[1], images.shape[2], 3),
        )
        image_dataset.attrs["color_order"] = "RGB"
        observations.create_dataset("qpos", data=qpos)
        observations.create_dataset("qvel", data=qvel)
        observations.create_dataset("effort", data=effort)
        observations.create_dataset("eef_pose", data=eef_pose)
        if tactile_present:
            tactile_group = observations.create_group("tactile")
            for side, values in tactile_stacks.items():
                side_group = tactile_group.create_group(side)
                force_dataset = side_group.create_dataset(
                    "force",
                    data=values,
                    dtype="float32",
                    chunks=(1, *TACTILE_FORCE_SHAPE),
                )
                force_dataset.attrs["components"] = ["Fx", "Fy", "Fz"]
            tactile_group.attrs["force_shape"] = TACTILE_FORCE_SHAPE
            tactile_group.attrs["sensor_map"] = str(tactile_sensor_map or {})
        root.create_dataset("action", data=action)
