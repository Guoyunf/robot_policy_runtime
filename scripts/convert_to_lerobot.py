#!/usr/bin/env python3
"""Convert compact HDF5 episodes to LeRobot v2.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime.dataset import CAMERA_NAME, STATE_DIMENSION  # noqa: E402
from robot_runtime.executor import (  # noqa: E402
    eef_pose_to_policy_state,
    matrix_to_rotation_6d,
    rpy_to_matrix,
)
from robot_runtime.tactile import TACTILE_FORCE_SHAPE  # noqa: E402


JOINT_STATE_NAMES = [
    "joint_1_rad",
    "joint_2_rad",
    "joint_3_rad",
    "joint_4_rad",
    "joint_5_rad",
    "joint_6_rad",
    "gripper_position_m",
]
JOINT_DELTA_NAMES = [
    "delta_joint_1_rad",
    "delta_joint_2_rad",
    "delta_joint_3_rad",
    "delta_joint_4_rad",
    "delta_joint_5_rad",
    "delta_joint_6_rad",
    "delta_gripper_position_m",
]
EEF_STATE_NAMES = [
    "eef_x_m",
    "eef_y_m",
    "eef_z_m",
    "roll_rad",
    "pitch_rad",
    "yaw_rad",
    "gripper_position_m",
]
EEF_DELTA_NAMES = [
    "delta_x_m",
    "delta_y_m",
    "delta_z_m",
    "delta_roll_rad",
    "delta_pitch_rad",
    "delta_yaw_rad",
    "delta_gripper_position_m",
]
EEF6D_STATE_NAMES = [
    "eef_x_m",
    "eef_y_m",
    "eef_z_m",
    "rotation_col0_x",
    "rotation_col0_y",
    "rotation_col0_z",
    "rotation_col1_x",
    "rotation_col1_y",
    "rotation_col1_z",
    "gripper_position_m",
]
EEF6D_DELTA_NAMES = [
    "delta_x_m",
    "delta_y_m",
    "delta_z_m",
    "relative_rotation_col0_x",
    "relative_rotation_col0_y",
    "relative_rotation_col0_z",
    "relative_rotation_col1_x",
    "relative_rotation_col1_y",
    "relative_rotation_col1_z",
    "gripper_position_m",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert HDF5 episodes to LeRobot v2.1."
    )
    parser.add_argument("--input-dir", default="data")
    parser.add_argument("--task-name", default="demo")
    parser.add_argument("--output-dir", default="converted")
    parser.add_argument("--repo-id", default="robot_dataset")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=(
            "joint_abs",
            "joint_delta",
            "eef_abs",
            "eef_delta",
            "eef6d_abs",
            "eef6d_delta_gripper_abs",
        ),
        default=["joint_abs"],
    )
    parser.add_argument("--camera-name", default=CAMERA_NAME)
    parser.add_argument("--fps", type=int, help="Override source FPS")
    parser.add_argument("--instruction", default=None)
    parser.add_argument(
        "--use-videos",
        action="store_true",
        help="Encode camera frames as LeRobot videos instead of image features",
    )
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=0)
    parser.add_argument(
        "--include-tactile",
        action="store_true",
        help="Convert raw Xense force fields to observation.tactile.force_grid_dual",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing target variant before conversion",
    )
    return parser.parse_args()


def require_lerobot():
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot conversion dependencies are missing. Install "
            "requirements-lerobot.txt in this environment first."
        ) from exc
    return LeRobotDataset


def episode_sort_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem.rsplit("_", 1)[1]), path.name
    except (IndexError, ValueError):
        return sys.maxsize, path.name


def wrap_angle_delta(delta: np.ndarray) -> np.ndarray:
    result = np.asarray(delta, dtype=np.float32).copy()
    result[3:6] = (result[3:6] + np.pi) % (2 * np.pi) - np.pi
    return result


def representation_names(variant: str) -> tuple[list[str], list[str]]:
    if variant == "joint_abs":
        return JOINT_STATE_NAMES, JOINT_STATE_NAMES
    if variant == "joint_delta":
        return JOINT_STATE_NAMES, JOINT_DELTA_NAMES
    if variant == "eef_abs":
        return EEF_STATE_NAMES, EEF_STATE_NAMES
    if variant == "eef_delta":
        return EEF_STATE_NAMES, EEF_DELTA_NAMES
    if variant == "eef6d_abs":
        return EEF6D_STATE_NAMES, EEF6D_STATE_NAMES
    if variant == "eef6d_delta_gripper_abs":
        return EEF6D_STATE_NAMES, EEF6D_DELTA_NAMES
    raise ValueError(f"Unsupported representation: {variant}")


def representation_dimensions(variant: str) -> tuple[int, int]:
    if variant in {"joint_abs", "joint_delta", "eef_abs", "eef_delta"}:
        return STATE_DIMENSION, STATE_DIMENSION
    if variant in {"eef6d_abs", "eef6d_delta_gripper_abs"}:
        return 10, 10
    raise ValueError(f"Unsupported representation: {variant}")


def build_features(
    camera_name: str,
    image_shape: tuple[int, int, int],
    variant: str,
    use_videos: bool,
    fps: int,
    include_tactile: bool,
) -> dict:
    state_names, action_names = representation_names(variant)
    state_dimension, action_dimension = representation_dimensions(variant)
    image_feature = {
        "dtype": "video" if use_videos else "image",
        "shape": list(image_shape),
        "names": ["height", "width", "channel"],
    }
    if use_videos:
        image_feature["video_info"] = {
            "video.fps": float(fps),
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        }
    features = {
        f"observation.images.{camera_name}": image_feature,
        "observation.state": {
            "dtype": "float32",
            "shape": [state_dimension],
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [action_dimension],
            "names": action_names,
        },
    }
    if include_tactile:
        features["observation.tactile.force_grid_dual"] = {
            "dtype": "float32",
            "shape": [2, TACTILE_FORCE_SHAPE[0], TACTILE_FORCE_SHAPE[1]],
            "names": ["sensor", "height", "width"],
        }
    return features


def load_source_episode(
    path: Path,
    camera_name: str,
    variant: str,
    include_tactile: bool,
) -> tuple[list[dict], tuple[int, int, int], int, str, bool]:
    with h5py.File(path, "r") as root:
        image_key = f"observations/images/{camera_name}"
        if image_key not in root:
            available = list(root["observations/images"].keys())
            raise KeyError(
                f"{path} has no {image_key}; available cameras: {available}"
            )

        images = np.asarray(root[image_key])
        qpos = np.asarray(root["observations/qpos"], dtype=np.float32)
        eef_pose = np.asarray(root["observations/eef_pose"], dtype=np.float32)
        action = np.asarray(root["action"], dtype=np.float32)
        source_fps = int(root.attrs.get("fps", 30))
        instruction = str(root.attrs.get("instruction", "Example"))
        tactile_group = root.get("observations/tactile")
        has_tactile = tactile_group is not None
        tactile_grid = None
        if include_tactile:
            if not has_tactile:
                raise ValueError(
                    f"{path}: --include-tactile was requested but no observations/tactile exists"
                )
            try:
                left_force = np.asarray(tactile_group["left/force"], dtype=np.float32)
                right_force = np.asarray(tactile_group["right/force"], dtype=np.float32)
            except KeyError as exc:
                raise ValueError(
                    f"{path}: tactile data must contain left/force and right/force"
                ) from exc
            expected = (qpos.shape[0], *TACTILE_FORCE_SHAPE)
            if left_force.shape != expected or right_force.shape != expected:
                raise ValueError(
                    f"{path}: expected tactile fields {expected}, "
                    f"got {left_force.shape}/{right_force.shape}"
                )
            tactile_grid = np.stack(
                [
                    np.linalg.norm(left_force, axis=-1),
                    np.linalg.norm(right_force, axis=-1),
                ],
                axis=1,
            ).astype(np.float32, copy=False)

    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"{path}: expected RGB images shaped (T,H,W,3), got {images.shape}")
    if qpos.shape != eef_pose.shape or qpos.shape[1:] != (STATE_DIMENSION,):
        raise ValueError(
            f"{path}: expected qpos/eef_pose shaped (T,7), got {qpos.shape}/{eef_pose.shape}"
        )
    if action.shape != qpos.shape:
        raise ValueError(f"{path}: action shape {action.shape} does not match qpos {qpos.shape}")
    if not (images.shape[0] == qpos.shape[0] == action.shape[0]):
        raise ValueError(f"{path}: image/state/action frame counts do not match")
    if qpos.shape[0] < 2:
        raise ValueError(f"{path}: at least two frames are required")

    frames = []
    for index in range(qpos.shape[0] - 1):
        if variant in {"joint_abs", "joint_delta"}:
            state = qpos[index]
            next_value = action[index]
            target = next_value if variant == "joint_abs" else next_value - qpos[index]
        elif variant in {"eef_abs", "eef_delta"}:
            state = eef_pose[index]
            next_pose = eef_pose[index + 1]
            target = next_pose if variant == "eef_abs" else wrap_angle_delta(next_pose - state)
        else:
            state_pose = eef_pose[index]
            next_pose = eef_pose[index + 1]
            state = eef_pose_to_policy_state(state_pose)
            next_state = eef_pose_to_policy_state(next_pose)
            if variant == "eef6d_abs":
                target = next_state
            else:
                relative_rotation = rpy_to_matrix(state_pose[3:6]).T @ rpy_to_matrix(
                    next_pose[3:6]
                )
                target = np.concatenate(
                    (
                        next_pose[:3] - state_pose[:3],
                        matrix_to_rotation_6d(relative_rotation),
                        next_pose[6:7],
                    )
                ).astype(np.float32)

        frames.append(
            {
                "state": state.astype(np.float32, copy=True),
                "action": np.asarray(target, dtype=np.float32),
                "image": images[index],
            }
        )
        if tactile_grid is not None:
            frames[-1]["tactile"] = tactile_grid[index]
    return frames, tuple(images.shape[1:]), source_fps, instruction, has_tactile


def convert_variant(args: argparse.Namespace, variant: str, episode_paths: list[Path]) -> Path:
    LeRobotDataset = require_lerobot()
    target_name = args.repo_id if len(args.variants) == 1 else f"{args.repo_id}_{variant}"
    target_root = Path(args.output_dir).expanduser() / target_name
    if target_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Target exists: {target_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(target_root)

    all_frames = []
    image_shape = None
    source_fps = None
    source_instruction = None
    for path in episode_paths:
        (
            frames,
            current_shape,
            current_fps,
            current_instruction,
            current_has_tactile,
        ) = load_source_episode(
            path, args.camera_name, variant, args.include_tactile
        )
        if image_shape is None:
            image_shape = current_shape
            source_fps = current_fps
            source_instruction = current_instruction
        if current_shape != image_shape:
            raise ValueError(f"Mixed image shapes: {image_shape} and {current_shape} in {path}")
        if current_fps != source_fps and args.fps is None:
            raise ValueError(f"Mixed source FPS: {source_fps} and {current_fps} in {path}")
        all_frames.append((path, frames))

    fps = args.fps or source_fps or 30
    instruction = args.instruction or source_instruction or "Example"
    features = build_features(
        args.camera_name,
        image_shape,
        variant,
        args.use_videos,
        fps,
        args.include_tactile,
    )
    dataset = LeRobotDataset.create(
        repo_id=target_name,
        root=target_root,
        fps=fps,
        robot_type="piper",
        features=features,
        use_videos=args.use_videos,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
    )

    total_frames = 0
    for episode_index, (path, frames) in enumerate(all_frames):
        for frame_index, frame in enumerate(frames):
            output_frame = {
                f"observation.images.{args.camera_name}": frame["image"],
                "observation.state": frame["state"],
                "action": frame["action"],
            }
            if args.include_tactile:
                output_frame["observation.tactile.force_grid_dual"] = frame["tactile"]
            dataset.add_frame(
                output_frame,
                task=instruction,
                timestamp=frame_index / fps,
            )
        dataset.save_episode()
        total_frames += len(frames)
        print(f"converted {path.name}: {len(frames)} frames")

    metadata = {
        "source": "robot_policy_runtime HDF5",
        "variant": variant,
        "state_dimension": representation_dimensions(variant)[0],
        "action_dimension": representation_dimensions(variant)[1],
        "camera_name": args.camera_name,
        "source_episodes": [path.name for path, _ in all_frames],
        "source_frame_count_after_next_frame_trim": total_frames,
        "instruction": instruction,
        "fps": fps,
        "use_videos": args.use_videos,
        "include_tactile": args.include_tactile,
        "tactile_representation": "force magnitude, left/right, raw scale"
        if args.include_tactile
        else None,
    }
    metadata_path = target_root / "meta" / "representation.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved LeRobot dataset: {target_root}")
    return target_root


def main(args: argparse.Namespace) -> None:
    source_dir = Path(args.input_dir).expanduser() / args.task_name
    episode_paths = sorted(source_dir.glob("episode_*.hdf5"), key=episode_sort_key)
    if not episode_paths:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {source_dir}")
    if args.image_writer_processes < 0 or args.image_writer_threads < 0:
        raise ValueError("image writer counts cannot be negative")

    print(f"found {len(episode_paths)} episodes in {source_dir}")
    for variant in dict.fromkeys(args.variants):
        convert_variant(args, variant, episode_paths)


if __name__ == "__main__":
    main(parse_args())
