#!/usr/bin/env python3
"""Read one camera frame and one Piper state without writing any files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime import ColorCamera, PiperStateReader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test one Piper arm and one RealSense camera."
    )
    parser.add_argument("--can", default="can0", help="CAN interface, default: can0")
    parser.add_argument("--serial", help="Optional RealSense serial number")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with PiperStateReader(args.can) as robot:
        with ColorCamera(
            width=args.width,
            height=args.height,
            fps=args.fps,
            serial=args.serial,
        ) as camera:
            image = camera.read_rgb()
            state = robot.read()

            print("Piper: OK")
            print(f"  CAN: {args.can}")
            print(f"  qpos shape: {state.qpos.shape}")
            print(f"  qpos: {state.qpos.tolist()}")
            print(f"  eef_pose: {state.eef_pose.tolist()}")
            print(f"  gripper_effort: {state.gripper_effort:.4f}")
            print("RealSense: OK")
            print(f"  device: {camera.device_name}")
            print(f"  serial: {camera.device_serial}")
            print(f"  RGB shape: {image.shape}, dtype: {image.dtype}")
            print("No files were written.")


if __name__ == "__main__":
    main()
