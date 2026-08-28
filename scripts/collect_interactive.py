#!/usr/bin/env python3
"""Interactive Piper RGB/state/tactile episode collector.

Controls follow the interactive collector in ``piper-aio``:

* Enter: start the next episode
* c: calibrate tactile sensors while idle and unloaded
* Space: stop the current episode
* s: save a stopped episode
* q: discard a stopped episode
* Ctrl+C: exit
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import select
from pathlib import Path
import sys
import termios
import time
import tty

import h5py


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robot_runtime import ColorCamera, PiperStateReader  # noqa: E402
from robot_runtime.dataset import (  # noqa: E402
    RecordedFrame,
    next_episode_index,
    save_episode,
)


STOP_KEY = " "
CALIBRATE_KEYS = {"c", "C"}


class KeyboardHandler:
    def __init__(self) -> None:
        self.old_settings = None

    def setup(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("Interactive collection requires a terminal TTY")
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    def cleanup(self) -> None:
        if self.old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
            self.old_settings = None

    def get_key(self) -> str | None:
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def wait_for_key(self, valid_keys: set[str]) -> str:
        while True:
            if select.select([sys.stdin], [], [], 0.1)[0]:
                key = sys.stdin.read(1)
                if key in valid_keys:
                    return key


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive single-arm Piper RGB/state/tactile collector."
    )
    parser.add_argument("--dataset-dir", default="data")
    parser.add_argument("--task-name", default="pickup_tool")
    parser.add_argument("--episode-idx", type=int, default=-1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--serial")
    parser.add_argument("--can", default="can0")
    parser.add_argument(
        "--instruction",
        default="Pick up the tool and place it in the target area.",
    )
    parser.add_argument("--collect-label", default="teleop")
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="Optional auto-stop duration per episode; 0 means unlimited",
    )
    parser.add_argument("--tactile", action="store_true")
    parser.add_argument("--left-tactile-sensor-id", default="OG001219")
    parser.add_argument("--right-tactile-sensor-id", default="OG001218")
    parser.add_argument(
        "--tactile-infer-mode",
        choices=("normal", "small", "fast"),
        default="fast",
    )
    parser.add_argument("--allow-tactile-cpu", action="store_true")
    parser.add_argument("--tactile-warmup-frames", type=int, default=15)
    parser.add_argument("--skip-tactile-calibration", action="store_true")
    args = parser.parse_args(argv)
    if args.fps <= 0 or args.width <= 0 or args.height <= 0 or args.camera_fps <= 0:
        parser.error("fps, camera-fps, width, and height must be positive")
    if args.max_duration < 0:
        parser.error("max-duration cannot be negative")
    if args.tactile_warmup_frames < 0:
        parser.error("tactile-warmup-frames cannot be negative")
    if args.episode_idx < -1:
        parser.error("episode-idx must be -1 or non-negative")
    return args


def capture_frame(robot, camera, tactile_sensors) -> RecordedFrame:
    tactile_future = (
        tactile_sensors.start_force_read() if tactile_sensors is not None else None
    )
    image = camera.read_rgb()
    state = robot.read()
    tactile = (
        tactile_sensors.finish_force_read(tactile_future)
        if tactile_sensors is not None
        else None
    )
    return RecordedFrame(
        image=image,
        qpos=state.qpos.copy(),
        eef_pose=state.eef_pose.copy(),
        gripper_effort=state.gripper_effort,
        tactile=tactile,
    )


def calibrate_tactile(keyboard: KeyboardHandler, tactile_sensors) -> None:
    print(
        "Remove all contact from both tactile sensors, then press 'c' to calibrate...",
        end="",
        flush=True,
    )
    keyboard.wait_for_key(CALIBRATE_KEYS)
    print()
    tactile_sensors.calibrate()


def record_episode(args, keyboard, robot, camera, tactile_sensors):
    frames: list[RecordedFrame] = []
    period = 1.0 / args.fps
    next_tick = time.perf_counter()
    started = next_tick
    last_printed_second = -1
    slow_frames = 0

    print("\n=== Recording started ===")
    print("Press SPACE to stop, then 's' to save or 'q' to discard.\n")

    while True:
        if keyboard.get_key() == STOP_KEY:
            print(
                "Recording stopped. Press 's' to SAVE or 'q' to DISCARD: ",
                end="",
                flush=True,
            )
            choice = keyboard.wait_for_key({"s", "S", "q", "Q"}).lower()
            print(choice)
            return frames, choice, slow_frames

        if args.max_duration > 0 and time.perf_counter() - started >= args.max_duration:
            print(
                "Max duration reached. Press 's' to SAVE or 'q' to DISCARD: ",
                end="",
                flush=True,
            )
            choice = keyboard.wait_for_key({"s", "S", "q", "Q"}).lower()
            print(choice)
            return frames, choice, slow_frames

        now = time.perf_counter()
        if now < next_tick:
            time.sleep(next_tick - now)
        frame_start = time.perf_counter()
        frames.append(capture_frame(robot, camera, tactile_sensors))

        elapsed = time.perf_counter() - started
        printed_second = int(elapsed)
        if printed_second != last_printed_second and printed_second > 0:
            print(
                f"frames={len(frames)}, avg_fps={len(frames) / max(elapsed, 1e-6):.2f}",
                flush=True,
            )
            last_printed_second = printed_second

        next_tick += period
        if time.perf_counter() - frame_start > period:
            slow_frames += 1


def save_interactive_episode(args, path: Path, frames: list[RecordedFrame]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing episode: {path}")
    tactile_sensor_map = (
        {
            "left": args.left_tactile_sensor_id,
            "right": args.right_tactile_sensor_id,
        }
        if args.tactile
        else None
    )
    save_episode(
        path,
        frames,
        args.instruction,
        args.fps,
        tactile_sensor_map=tactile_sensor_map,
    )
    with h5py.File(path, "a") as root:
        root.attrs["collection_type"] = "interactive_teleop"
        root.attrs["collect_label"] = args.collect_label


def main(args: argparse.Namespace) -> None:
    task_dir = Path(args.dataset_dir).expanduser() / args.task_name
    episode_index = (
        next_episode_index(task_dir) if args.episode_idx < 0 else args.episode_idx
    )
    keyboard = KeyboardHandler()
    keyboard.setup()

    tactile_sensor_map = {
        "left": args.left_tactile_sensor_id,
        "right": args.right_tactile_sensor_id,
    }
    try:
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

            print("\n=== Interactive data collection started ===")
            print("Enter: start episode")
            print("c: calibrate tactile sensors while idle and unloaded")
            print("Space: stop; s: save; q: discard; Ctrl+C: exit")
            if tactile_sensors is not None:
                print(f"Xense GPU inference: {tactile_sensors.infer_engines_using_gpu}")
                if args.tactile_warmup_frames > 0:
                    print(f"Warming up Xense for {args.tactile_warmup_frames} frames...")
                    tactile_sensors.warmup(args.tactile_warmup_frames)
                if not args.skip_tactile_calibration:
                    calibrate_tactile(keyboard, tactile_sensors)

            while True:
                print(f"\n>>> Episode {episode_index} ready <<<")
                print("Press ENTER to start, or 'c' to recalibrate tactile sensors...", end="", flush=True)
                key = keyboard.wait_for_key({"\n", "\r", "c", "C"})
                print()
                if key in CALIBRATE_KEYS:
                    if tactile_sensors is None:
                        print("Tactile collection is disabled; press ENTER to start.")
                    else:
                        calibrate_tactile(keyboard, tactile_sensors)
                    continue

                frames, choice, slow_frames = record_episode(
                    args, keyboard, robot, camera, tactile_sensors
                )
                print(f"frames={len(frames)}")
                if choice != "s":
                    print(f"Episode discarded; {len(frames)} frame(s) thrown away.")
                    continue
                if len(frames) < 2:
                    print("Need at least 2 frames; episode was not saved.")
                    continue

                path = task_dir / f"episode_{episode_index}.hdf5"
                save_interactive_episode(args, path, frames)
                print(
                    f"Episode {episode_index} saved: {path} "
                    f"({len(frames)} frames, slow_frames={slow_frames})"
                )
                episode_index += 1
    except KeyboardInterrupt:
        print("\nExiting data collection...")
    finally:
        keyboard.cleanup()
        print("Data collection ended.")


if __name__ == "__main__":
    main(parse_args())
