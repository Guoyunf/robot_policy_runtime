#!/usr/bin/env python3
"""Smoke-test a policy backend without sending robot commands.

By default this uses a synthetic image and a valid zero-motion state, so it
can test a server without touching hardware.  ``--live`` switches to read-only
camera and Piper feedback.  Neither mode publishes an arm action.
"""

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
from robot_runtime.policy import create_policy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test a policy backend without executing robot actions."
    )
    parser.add_argument(
        "--policy-backend", choices=("openpi", "smolvla"), default="openpi"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-timeout", type=float, default=5.0)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--image-key", default="cam_left_wrist")
    parser.add_argument(
        "--model-path",
        help="Local checkpoint path or Hugging Face repo ID for SmolVLA",
    )
    parser.add_argument("--model-revision", help="Optional checkpoint revision")
    parser.add_argument("--device", help="SmolVLA torch device")
    parser.add_argument("--instruction", default="model smoke test")
    parser.add_argument(
        "--state-mode",
        choices=("joint7", "eef7", "eef6d"),
        default="eef6d",
        help="Input state representation expected by the model",
    )
    parser.add_argument(
        "--expected-action-dim",
        type=int,
        default=0,
        help="Optional expected action width, e.g. 7 or 10",
    )
    parser.add_argument(
        "--tactile",
        action="store_true",
        help="Send a zero force_grid_dual field to test tactile feature transport",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use read-only Piper/camera feedback instead of synthetic inputs",
    )
    parser.add_argument("--can", default="can0")
    parser.add_argument("--serial")
    parser.add_argument("--camera-fps", type=int, default=30)
    return parser.parse_args()


def synthetic_state(state_mode: str) -> np.ndarray:
    if state_mode == "joint7":
        return np.zeros(7, dtype=np.float32)
    if state_mode == "eef7":
        return np.zeros(7, dtype=np.float32)
    # XYZ + identity rotation-6D + gripper.
    return np.array(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32
    )


def run(args: argparse.Namespace) -> None:
    if args.frames <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("frames, width, and height must be positive")
    if args.expected_action_dim < 0:
        raise ValueError("expected-action-dim cannot be negative")

    policy = create_policy(
        args.policy_backend,
        host=args.host,
        port=args.port,
        connect_timeout=args.server_timeout,
        image_key=args.image_key,
        model_path=args.model_path,
        model_revision=args.model_revision,
        device=args.device,
    )
    state_dim = 10 if args.state_mode == "eef6d" else 7
    if policy.spec.state_dim is not None and policy.spec.state_dim != state_dim:
        raise ValueError(
            f"State mode {args.state_mode} supplies {state_dim}D state, "
            f"but {args.policy_backend} declares {policy.spec.state_dim}D"
        )
    if (
        args.expected_action_dim
        and policy.spec.action_dim is not None
        and policy.spec.action_dim != args.expected_action_dim
    ):
        raise ValueError(
            f"Expected {args.expected_action_dim}D actions, but "
            f"{args.policy_backend} declares {policy.spec.action_dim}D"
        )
    if args.tactile and not policy.spec.supports_tactile:
        raise ValueError(
            f"Policy backend {args.policy_backend} does not support --tactile"
        )
    tactile = np.zeros((2, 35, 20), dtype=np.float32) if args.tactile else None

    with ExitStack() as resources:
        robot = None
        camera = None
        if args.live:
            robot = resources.enter_context(PiperStateReader(args.can))
            camera = resources.enter_context(
                ColorCamera(
                    width=args.width,
                    height=args.height,
                    fps=args.camera_fps,
                    serial=args.serial,
                )
            )

        for index in range(args.frames):
            if args.live:
                image = camera.read_rgb()
                feedback = robot.read()
                if args.state_mode == "joint7":
                    state = feedback.qpos
                elif args.state_mode == "eef7":
                    state = feedback.eef_pose
                else:
                    state = eef_pose_to_policy_state(feedback.eef_pose)
            else:
                image = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                state = synthetic_state(args.state_mode)

            started = time.perf_counter()
            actions = policy.predict_action(
                image,
                state,
                args.instruction,
                tactile=tactile,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if (
                args.expected_action_dim
                and actions.shape[1] != args.expected_action_dim
            ):
                raise ValueError(
                    f"Expected action width {args.expected_action_dim}, got {actions.shape}"
                )
            print(
                f"test={index + 1}/{args.frames} "
                f"backend={args.policy_backend} "
                f"image={image.shape} state={state.shape} "
                f"tactile={None if tactile is None else tactile.shape} "
                f"actions={actions.shape} latency_ms={elapsed_ms:.1f} "
                f"finite={bool(np.isfinite(actions).all())}"
            )
            print(
                f"  action_range=[{float(actions.min()):.6g}, "
                f"{float(actions.max()):.6g}]"
            )

    print("Model test passed; no robot action was sent and no files were written.")


if __name__ == "__main__":
    run(parse_args())
