#!/usr/bin/env python3
"""Read observations and query OpenPI without robot commands."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime import ColorCamera, PiperStateReader  # noqa: E402
from robot_runtime.executor import eef_pose_to_policy_state  # noqa: E402
from robot_runtime.policy import OpenPIClient  # noqa: E402
from robot_runtime.tactile import force_grid_dual  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture observations and optionally query OpenPI."
    )
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--serial")
    parser.add_argument("--can", default="can0")
    parser.add_argument(
        "--state-mode",
        choices=("joint7", "eef7", "eef6d"),
        default="joint7",
        help="Policy state representation: Piper 7D joint/EEF or 10D EEF-6D",
    )
    parser.add_argument("--instruction", default="Example")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-timeout", type=float, default=5.0)
    parser.add_argument("--image-key", default="cam_left_wrist")
    parser.add_argument("--tactile", action="store_true")
    parser.add_argument("--left-tactile-sensor-id", default="OG001219")
    parser.add_argument("--right-tactile-sensor-id", default="OG001218")
    parser.add_argument(
        "--tactile-infer-mode", choices=("normal", "small", "fast"), default="fast"
    )
    parser.add_argument("--allow-tactile-cpu", action="store_true")
    parser.add_argument("--tactile-warmup-frames", type=int, default=15)
    parser.add_argument("--skip-tactile-calibration", action="store_true")
    parser.add_argument("--tactile-scale", type=float, default=None)
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Send each observation to the OpenPI websocket policy server",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    if args.frames <= 0 or args.fps <= 0:
        raise ValueError("frames and fps must be positive")
    if args.tactile and args.tactile_warmup_frames < 0:
        raise ValueError("tactile-warmup-frames cannot be negative")
    if args.tactile_scale is not None and args.tactile_scale <= 0:
        raise ValueError("tactile-scale must be positive")

    policy = (
        OpenPIClient(
            args.host,
            args.port,
            connect_timeout=args.server_timeout,
            image_key=args.image_key,
        )
        if args.predict
        else None
    )
    tactile_sensor_map = {
        "left": args.left_tactile_sensor_id,
        "right": args.right_tactile_sensor_id,
    }
    period = 1.0 / args.fps
    next_tick = time.perf_counter()
    action_shape = None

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
            tactile_sensors.warmup(args.tactile_warmup_frames)
            if not args.skip_tactile_calibration:
                input("Place both tactile sensors unloaded, then press ENTER to calibrate...")
                tactile_sensors.calibrate()

        for index in range(args.frames):
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(next_tick - now)

            tactile_future = (
                tactile_sensors.start_force_read()
                if tactile_sensors is not None
                else None
            )
            rgb = camera.read_rgb()
            state = robot.read()
            tactile = None
            if tactile_sensors is not None:
                tactile = force_grid_dual(
                    tactile_sensors.finish_force_read(tactile_future),
                    args.tactile_scale,
                )
            if args.state_mode == "joint7":
                vector = state.qpos
            elif args.state_mode == "eef7":
                vector = state.eef_pose
            else:
                vector = eef_pose_to_policy_state(state.eef_pose)
            print(
                f"frame={index + 1}/{args.frames} "
                f"image={rgb.shape} state={vector.shape} "
                f"tactile={None if tactile is None else tactile.shape}"
            )

            if policy is not None:
                actions = policy.predict_action(
                    rgb, vector, args.instruction, tactile=tactile
                )
                action_shape = actions.shape
                print(
                    f"  predicted_actions={actions.shape} "
                    f"first={np.asarray(actions).reshape(-1)[:7].tolist()}"
                )

            next_tick += period

    print("No action was sent to the robot and no files were written.")
    if action_shape is not None:
        print(f"last_action_shape={action_shape}")


if __name__ == "__main__":
    run(parse_args())
