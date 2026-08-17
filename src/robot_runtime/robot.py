"""Small, read-only Piper feedback adapter for one CAN-connected arm."""

from __future__ import annotations

from dataclasses import dataclass
import shutil
import subprocess
import time

import numpy as np
from piper_sdk import C_PiperInterface_V2


@dataclass(frozen=True)
class PiperState:
    """Latest robot feedback in SI-style units.

    ``qpos`` and ``eef_pose`` are seven-dimensional. The first six values are
    joint radians or XYZ metres plus RPY radians; the seventh is the gripper
    opening in metres.
    """

    qpos: np.ndarray
    eef_pose: np.ndarray
    gripper_effort: float


class PiperStateReader:
    """Connect to one Piper arm and expose feedback without commanding motion."""

    STARTUP_FEEDBACK_TIMEOUT_S = 3.0
    MAX_FEEDBACK_AGE_S = 1.0

    def __init__(self, can_name: str = "can0") -> None:
        self.can_name = can_name
        self._check_can_ready(can_name)
        self.piper = C_PiperInterface_V2(can_name=can_name)
        self.piper.ConnectPort(can_init=False, piper_init=False, start_thread=True)
        try:
            self._wait_for_feedback()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "PiperStateReader":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        piper = getattr(self, "piper", None)
        if piper is not None:
            piper.DisconnectPort()
            self.piper = None

    @staticmethod
    def _check_can_ready(can_name: str) -> None:
        if shutil.which("ip") is None:
            raise RuntimeError(
                "The `ip` command is required. Install iproute2 before starting."
            )
        result = subprocess.run(
            ["ip", "-details", "link", "show", can_name],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"CAN interface {can_name!r} was not found. "
                "Run scripts/setup_can.sh or pass the correct interface name."
            )
        output = result.stdout
        if (
            "state DOWN" in output
            or "can state STOPPED" in output
            or "can state BUS-OFF" in output
        ):
            raise RuntimeError(
                f"CAN interface {can_name!r} is not active. Run:\n"
                f"  sudo scripts/setup_can.sh {can_name} 1000000"
            )

    def _feedback_timestamps(self) -> tuple[float, float]:
        if self.piper is None:
            raise RuntimeError("Piper connection is closed")
        return (
            float(self.piper.GetArmJointMsgs().time_stamp),
            float(self.piper.GetArmEndPoseMsgs().time_stamp),
        )

    def _wait_for_feedback(self) -> None:
        deadline = time.monotonic() + self.STARTUP_FEEDBACK_TIMEOUT_S
        while time.monotonic() < deadline:
            joint_timestamp, pose_timestamp = self._feedback_timestamps()
            if joint_timestamp > 0.0 and pose_timestamp > 0.0:
                return
            time.sleep(0.02)
        raise RuntimeError(
            f"No Piper feedback arrived on {self.can_name!r} within "
            f"{self.STARTUP_FEEDBACK_TIMEOUT_S:.1f}s. Check arm power, E-stop, "
            "CAN wiring, bitrate, and RX packets."
        )

    def _check_feedback_fresh(self) -> None:
        now = time.time()
        joint_timestamp, pose_timestamp = self._feedback_timestamps()
        stale = []
        if joint_timestamp <= 0.0 or now - joint_timestamp > self.MAX_FEEDBACK_AGE_S:
            stale.append("joint")
        if pose_timestamp <= 0.0 or now - pose_timestamp > self.MAX_FEEDBACK_AGE_S:
            stale.append("pose")
        if stale:
            raise RuntimeError(
                f"Piper feedback is stale on {self.can_name!r}: {', '.join(stale)}"
            )

    def read(self) -> PiperState:
        """Return one feedback sample; never sends a robot command."""

        if self.piper is None:
            raise RuntimeError("Piper connection is closed")
        self._check_feedback_fresh()

        joints = self.piper.GetArmJointMsgs().joint_state
        joint_values = np.array(
            [
                joints.joint_1,
                joints.joint_2,
                joints.joint_3,
                joints.joint_4,
                joints.joint_5,
                joints.joint_6,
            ],
            dtype=np.float32,
        )
        joint_values = np.deg2rad(joint_values * 0.001)

        gripper = self.piper.GetArmGripperMsgs().gripper_state
        gripper_position = float(gripper.grippers_angle) / 1_000_000.0
        gripper_effort = float(gripper.grippers_effort) / 1_000.0

        end_pose = self.piper.GetArmEndPoseMsgs().end_pose
        position = np.array(
            [end_pose.X_axis, end_pose.Y_axis, end_pose.Z_axis], dtype=np.float32
        ) / 1_000_000.0
        rotation = np.deg2rad(
            np.array(
                [end_pose.RX_axis, end_pose.RY_axis, end_pose.RZ_axis],
                dtype=np.float32,
            )
            * 0.001
        )

        qpos = np.concatenate(
            [joint_values, np.array([gripper_position], dtype=np.float32)]
        )
        eef_pose = np.concatenate(
            [position, rotation, np.array([gripper_position], dtype=np.float32)]
        )
        return PiperState(
            qpos=qpos.astype(np.float32, copy=False),
            eef_pose=eef_pose.astype(np.float32, copy=False),
            gripper_effort=gripper_effort,
        )
