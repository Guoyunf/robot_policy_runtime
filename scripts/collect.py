#!/usr/bin/env python3
"""Collect one timed robot episode into an ignored data directory."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime import ColorCamera, PiperStateReader  # noqa: E402
from robot_runtime.dataset import (  # noqa: E402
    RecordedFrame,
    next_episode_index,
    save_episode,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect one timed episode from one Piper arm and one camera."
    )
    parser.add_argument("--dataset-dir", default="data")
    parser.add_argument("--task-name", default="demo")
    parser.add_argument("--episode-idx", type=int, default=-1)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--serial", help="Optional camera serial number")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--instruction", default="Example")
    parser.add_argument(
        "--tactile",
        action="store_true",
        help="Record paired Xense raw force fields with each frame",
    )
    parser.add_argument("--left-tactile-sensor-id", default="OG001219")
    parser.add_argument("--right-tactile-sensor-id", default="OG001218")
    parser.add_argument(
        "--tactile-infer-mode",
        choices=("normal", "small", "fast"),
        default="fast",
    )
    parser.add_argument(
        "--allow-tactile-cpu",
        action="store_true",
        help="Allow Xense CPU inference; GPU is required by default",
    )
    parser.add_argument("--tactile-warmup-frames", type=int, default=15)
    parser.add_argument(
        "--skip-tactile-calibration",
        action="store_true",
        help="Do not recalibrate Xense at the start of collection",
    )
    parser.add_argument(
        "--wait-enter",
        action="store_true",
        help="Wait for ENTER immediately before opening the recording loop",
    )
    return parser.parse_args()


def collect(args: argparse.Namespace) -> Path:
    if args.duration <= 0 or args.fps <= 0:
        raise ValueError("duration and fps must be positive")

    task_dir = Path(args.dataset_dir).expanduser() / args.task_name
    episode_idx = (
        next_episode_index(task_dir) if args.episode_idx < 0 else args.episode_idx
    )
    episode_path = task_dir / f"episode_{episode_idx}.hdf5"
    frame_count = max(2, round(args.duration * args.fps))

    if args.wait_enter:
        input("Press ENTER to start recording...")

    if args.tactile and args.tactile_warmup_frames < 0:
        raise ValueError("tactile-warmup-frames cannot be negative")

    frames: list[RecordedFrame] = []
    period = 1.0 / args.fps
    next_tick = time.perf_counter()
    start = next_tick
    slow_frames = 0

    print(f"Recording {frame_count} frames to {episode_path}")
    tactile_sensor_map = {
        "left": args.left_tactile_sensor_id,
        "right": args.right_tactile_sensor_id,
    }
    with ExitStack() as resources:
        robot = resources.enter_context(PiperStateReader(args.can))
        camera = resources.enter_context(
            ColorCamera(
                width=args.width,
                height=args.height,
                fps=args.camera_fps,
                serial=args.serial,
            )
        )
        tactile_sensors = None
        if args.tactile:
            from robot_runtime.tactile import XenseTactileSensors

            tactile_sensors = resources.enter_context(
                XenseTactileSensors(
                    sensor_map=tactile_sensor_map,
                    infer_mode=args.tactile_infer_mode,
                    require_gpu=not args.allow_tactile_cpu,
                )
            )
            print(f"Xense GPU inference: {tactile_sensors.infer_engines_using_gpu}")
            tactile_sensors.warmup(args.tactile_warmup_frames)
            if not args.skip_tactile_calibration:
                input("Place both tactile sensors unloaded, then press ENTER to calibrate...")
                tactile_sensors.calibrate()

        for index in range(frame_count):
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(next_tick - now)
            frame_start = time.perf_counter()

            tactile_future = (
                tactile_sensors.start_force_read()
                if tactile_sensors is not None
                else None
            )
            image = camera.read_rgb()
            state = robot.read()
            tactile = (
                tactile_sensors.finish_force_read(tactile_future)
                if tactile_sensors is not None
                else None
            )
            frames.append(
                RecordedFrame(
                    image=image,
                    qpos=state.qpos.copy(),
                    eef_pose=state.eef_pose.copy(),
                    gripper_effort=state.gripper_effort,
                    tactile=tactile,
                )
            )

            next_tick += period
            if time.perf_counter() - frame_start > period:
                slow_frames += 1
            if (index + 1) % args.fps == 0 or index + 1 == frame_count:
                elapsed = time.perf_counter() - start
                print(
                    f"  frames={index + 1}/{frame_count}, "
                    f"avg_fps={(index + 1) / max(elapsed, 1e-6):.2f}"
                )

    save_episode(
        episode_path,
        frames,
        args.instruction,
        args.fps,
        tactile_sensor_map=tactile_sensor_map if args.tactile else None,
    )
    print(f"Saved: {episode_path}")
    print(
        f"slow_frames={slow_frames}; tactile={args.tactile}; "
        "no other files were written"
    )
    return episode_path


if __name__ == "__main__":
    collect(parse_args())
