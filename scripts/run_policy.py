#!/usr/bin/env python3
"""Run a live policy backend with optional tactile input and robot execution.

The default is read/predict-only.  Physical commands require both
``--execute-robot`` and ``--confirm-execution``.  Press ``q`` or Escape in an
interactive terminal to request the SDK emergency stop.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import select
import sys
import termios
import time
import tty

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime import ColorCamera, PiperStateReader  # noqa: E402
from robot_runtime.executor import (  # noqa: E402
    ACTION_MODES,
    PiperActionExecutor,
    build_eef_target,
    build_eef6d_target,
    build_joint_target,
    eef_pose_to_policy_state,
)
from robot_runtime.policy import create_policy  # noqa: E402
from robot_runtime.tactile import force_grid_dual  # noqa: E402


class KeyboardStop:
    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self._old_settings = None

    def __enter__(self) -> "KeyboardStop":
        if self.enabled:
            self._old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)

    def pressed(self) -> str | None:
        if not self.enabled or not select.select([sys.stdin], [], [], 0)[0]:
            return None
        return sys.stdin.read(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one-camera policy inference with optional Piper execution."
    )
    parser.add_argument(
        "--max-steps", type=int, default=1, help="Policy chunks; default is one"
    )
    parser.add_argument("--action-chunk-steps", type=int, default=1)
    parser.add_argument("--control-rate", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--serial")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--instruction", default="Example")
    parser.add_argument(
        "--policy-backend",
        choices=("openpi", "smolvla"),
        default="openpi",
        help="Policy adapter; defaults to the existing OpenPI websocket path",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-timeout", type=float, default=5.0)
    parser.add_argument("--image-key", default="cam_left_wrist")
    parser.add_argument(
        "--model-path",
        help="Local checkpoint path or Hugging Face repo ID for SmolVLA",
    )
    parser.add_argument("--model-revision", help="Optional checkpoint revision")
    parser.add_argument(
        "--device",
        help="SmolVLA torch device; defaults to CUDA when available, otherwise CPU",
    )
    parser.add_argument("--tactile", action="store_true")
    parser.add_argument("--left-tactile-sensor-id", default="OG001219")
    parser.add_argument("--right-tactile-sensor-id", default="OG001218")
    parser.add_argument(
        "--tactile-infer-mode", choices=("normal", "small", "fast"), default="fast"
    )
    parser.add_argument("--allow-tactile-cpu", action="store_true")
    parser.add_argument("--tactile-warmup-frames", type=int, default=15)
    parser.add_argument("--skip-tactile-calibration", action="store_true")
    parser.add_argument(
        "--tactile-scale",
        type=float,
        default=None,
        help="Optional positive scale for clip(force_magnitude/scale, 0, 5); default is raw magnitude",
    )
    parser.add_argument("--action-mode", choices=ACTION_MODES, default="joint_abs")
    parser.add_argument("--max-joint-delta", type=float, default=0.10)
    parser.add_argument("--max-translation-delta", type=float, default=0.015)
    parser.add_argument("--max-rotation-delta", type=float, default=0.20)
    parser.add_argument("--gripper-min", type=float, default=0.0)
    parser.add_argument("--gripper-max", type=float, default=0.08)
    parser.add_argument("--speed-percent", type=int, default=10)
    parser.add_argument("--gripper-effort", type=int, default=1000)
    parser.add_argument("--enable-timeout", type=float, default=5.0)
    parser.add_argument("--feedback-timeout", type=float, default=2.0)
    parser.add_argument("--send-gap", type=float, default=0.004)
    parser.add_argument("--gripper-open-delay", type=float, default=0.0)
    parser.add_argument(
        "--execute-robot",
        action="store_true",
        help="Enable physical Piper commands; omitted means dry-run",
    )
    parser.add_argument(
        "--confirm-execution",
        action="store_true",
        help="Required together with --execute-robot",
    )
    parser.add_argument(
        "--emergency-stop-on-exit",
        action="store_true",
        help="Also latch the SDK emergency stop after a normal max-steps exit",
    )
    return parser.parse_args()


def _target_from_action(args, state, action):
    if args.action_mode.startswith("eef6d"):
        return build_eef6d_target(
            state.eef_pose,
            action,
            args.action_mode,
            max_translation_delta=args.max_translation_delta,
            max_rotation_delta=args.max_rotation_delta,
            gripper_min=args.gripper_min,
            gripper_max=args.gripper_max,
        )
    if args.action_mode.startswith("joint"):
        return build_joint_target(
            state.qpos,
            action,
            args.action_mode,
            max_joint_delta=args.max_joint_delta,
            gripper_min=args.gripper_min,
            gripper_max=args.gripper_max,
        )
    return build_eef_target(
        state.eef_pose,
        action,
        args.action_mode,
        max_translation_delta=args.max_translation_delta,
        max_rotation_delta=args.max_rotation_delta,
        gripper_min=args.gripper_min,
        gripper_max=args.gripper_max,
    )


def _policy_state(args, state) -> np.ndarray:
    if args.action_mode.startswith("eef6d"):
        return eef_pose_to_policy_state(state.eef_pose)
    return state.qpos if args.action_mode.startswith("joint") else state.eef_pose


def _validate_policy_compatibility(args, policy) -> None:
    expected_dim = 10 if args.action_mode.startswith("eef6d") else 7
    if policy.spec.action_dim is not None and policy.spec.action_dim != expected_dim:
        raise ValueError(
            f"Action mode {args.action_mode} requires {expected_dim}D actions, "
            f"but {args.policy_backend} declares {policy.spec.action_dim}D"
        )
    if policy.spec.state_dim is not None and policy.spec.state_dim != expected_dim:
        raise ValueError(
            f"Action mode {args.action_mode} supplies {expected_dim}D state, "
            f"but {args.policy_backend} declares {policy.spec.state_dim}D"
        )
    if args.tactile and not policy.spec.supports_tactile:
        raise ValueError(
            f"Policy backend {args.policy_backend} does not support --tactile"
        )


def run(args: argparse.Namespace) -> None:
    if args.max_steps <= 0 or args.action_chunk_steps <= 0:
        raise ValueError("max-steps and action-chunk-steps must be positive")
    if args.control_rate <= 0:
        raise ValueError("control-rate must be positive")
    if args.tactile and args.tactile_warmup_frames < 0:
        raise ValueError("tactile-warmup-frames cannot be negative")
    if args.tactile_scale is not None and args.tactile_scale <= 0:
        raise ValueError("tactile-scale must be positive")
    if args.execute_robot != args.confirm_execution:
        raise ValueError(
            "Physical execution requires both --execute-robot and --confirm-execution"
        )

    replay_mode = "joint" if args.action_mode.startswith("joint") else "eef"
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
    _validate_policy_compatibility(args, policy)
    tactile_sensor_map = {
        "left": args.left_tactile_sensor_id,
        "right": args.right_tactile_sensor_id,
    }
    stop_emergency = bool(args.emergency_stop_on_exit)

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
                input(
                    "Place both tactile sensors unloaded, then press ENTER to calibrate..."
                )
                tactile_sensors.calibrate()

        executor = PiperActionExecutor(
            reader=robot,
            enabled=args.execute_robot,
            replay_mode=replay_mode,
            speed_percent=args.speed_percent,
            gripper_effort=args.gripper_effort,
            send_gap=args.send_gap,
            gripper_open_delay=args.gripper_open_delay,
            enable_timeout=args.enable_timeout,
            feedback_timeout=args.feedback_timeout,
        )
        print(
            f"policy backend={args.policy_backend}; image={args.image_key}; "
            f"tactile={args.tactile}; "
            f"execution={'ENABLED' if args.execute_robot else 'dry-run'}"
        )
        if args.execute_robot:
            print(
                "Safety: keep the physical E-stop reachable and watch the arm continuously."
            )

        try:
            with KeyboardStop() as keyboard:
                for chunk_index in range(args.max_steps):
                    tactile_future = (
                        tactile_sensors.start_force_read()
                        if tactile_sensors is not None
                        else None
                    )
                    rgb = camera.read_rgb()
                    state = robot.read()
                    tactile = None
                    if tactile_sensors is not None:
                        raw_tactile = tactile_sensors.finish_force_read(tactile_future)
                        tactile = force_grid_dual(raw_tactile, args.tactile_scale)
                    policy_state = _policy_state(args, state)
                    actions = policy.predict_action(
                        rgb,
                        policy_state,
                        args.instruction,
                        tactile=tactile,
                    )
                    expected_action_dim = (
                        10 if args.action_mode.startswith("eef6d") else 7
                    )
                    if actions.shape[1] != expected_action_dim:
                        raise ValueError(
                            f"Action mode {args.action_mode} requires {expected_action_dim}D "
                            f"actions, policy returned {actions.shape}"
                        )
                    print(
                        f"chunk={chunk_index + 1}/{args.max_steps} "
                        f"image={rgb.shape} actions={actions.shape} "
                        f"tactile={None if tactile is None else tactile.shape}"
                    )

                    period = 1.0 / args.control_rate
                    for action in actions[: args.action_chunk_steps]:
                        key = keyboard.pressed()
                        if key in {"q", "Q", "\x1b"}:
                            stop_emergency = True
                            raise KeyboardInterrupt
                        current = robot.read()
                        target = _target_from_action(args, current, action)
                        if replay_mode == "joint":
                            executor.publish_joint(target)
                        else:
                            executor.publish_eef(target)
                        print(f"  target={target.tolist()} sent={args.execute_robot}")
                        time.sleep(period)
        except KeyboardInterrupt:
            stop_emergency = True
            print("Stopped by keyboard.")
        except BaseException:
            stop_emergency = True
            raise
        finally:
            executor.stop(emergency=stop_emergency)

    print("Policy run finished; no files were written.")


if __name__ == "__main__":
    run(parse_args())
