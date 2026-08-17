"""Safety-limited Piper action conversion and command publishing."""

from __future__ import annotations

import time

import numpy as np


ACTION_MODES = (
    "joint_abs",
    "joint_delta",
    "joint_delta_gripper_abs",
    "eef_abs",
    "eef_delta",
    "eef_delta_gripper_abs",
    "eef6d_abs",
    "eef6d_delta",
    "eef6d_delta_gripper_abs",
)


def _validate_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape != (7,) or not np.all(np.isfinite(action)):
        raise ValueError(f"Policy action must be a finite 7-vector, got {action.shape}")
    return action


def _validate_eef6d_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape != (10,) or not np.all(np.isfinite(action)):
        raise ValueError(
            f"EEF-6D policy action must be a finite 10-vector, got {action.shape}"
        )
    return action


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Convert Piper roll/pitch/yaw radians to an XYZ Euler rotation matrix."""

    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)[:3]
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(-matrix[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-7:
        roll = np.arctan2(matrix[2, 1], matrix[2, 2])
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    else:
        roll = 0.0
        yaw = np.arctan2(-matrix[0, 1], matrix[1, 1])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.concatenate((matrix[:, 0], matrix[:, 1])).astype(np.float32)


def rotation_6d_to_matrix(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if value.shape != (6,):
        raise ValueError(f"Rotation-6D input must have shape (6,), got {value.shape}")
    first = value[:3]
    second = value[3:]
    first_norm = np.linalg.norm(first)
    if first_norm < 1e-8:
        raise ValueError("Rotation-6D first column is near zero")
    first = first / first_norm
    second = second - np.dot(first, second) * first
    second_norm = np.linalg.norm(second)
    if second_norm < 1e-8:
        raise ValueError("Rotation-6D columns are nearly collinear")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=1)


def eef_pose_to_policy_state(eef_pose: np.ndarray) -> np.ndarray:
    """Convert Piper's 7D XYZ/RPY/gripper feedback to the 10D EEF-6D state."""

    eef_pose = _validate_action(eef_pose)
    return np.concatenate(
        (
            eef_pose[:3],
            matrix_to_rotation_6d(rpy_to_matrix(eef_pose[3:6])),
            eef_pose[6:7],
        )
    ).astype(np.float32)


def _rotation_angle(matrix: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)))


def _limit_relative_rotation(matrix: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    angle = _rotation_angle(matrix)
    if angle <= max_angle or angle < 1e-9:
        return matrix, angle
    skew = matrix - matrix.T
    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        values, vectors = np.linalg.eigh((matrix + np.eye(3)) / 2.0)
        axis = vectors[:, np.argmax(values)]
    else:
        axis /= norm
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    limited = np.eye(3) + np.sin(max_angle) * cross + (1.0 - np.cos(max_angle)) * (cross @ cross)
    return limited, angle


def _limit_vector(delta: np.ndarray, maximum: float) -> np.ndarray:
    norm = float(np.linalg.norm(delta))
    if norm <= maximum:
        return delta
    return delta * (maximum / norm)


def _limited_target(
    current: np.ndarray,
    action: np.ndarray,
    delta_mode: bool,
    max_delta: np.ndarray,
    gripper_delta: bool,
    gripper_min: float,
    gripper_max: float,
) -> np.ndarray:
    current = _validate_action(current)
    action = _validate_action(action)
    if delta_mode:
        target = current.copy()
        target[:6] = current[:6] + np.clip(action[:6], -max_delta, max_delta)
        target[6] = current[6] + action[6] if gripper_delta else action[6]
    else:
        target = current.copy()
        target[:6] = current[:6] + np.clip(
            action[:6] - current[:6], -max_delta, max_delta
        )
        target[6] = action[6]
    target[6] = np.clip(target[6], gripper_min, gripper_max)
    return target.astype(np.float32, copy=False)


def build_joint_target(
    current_qpos: np.ndarray,
    action: np.ndarray,
    action_mode: str,
    max_joint_delta: float = 0.10,
    gripper_min: float = 0.0,
    gripper_max: float = 0.08,
) -> np.ndarray:
    """Build one bounded joint target from an absolute or delta action."""

    if action_mode not in {"joint_abs", "joint_delta", "joint_delta_gripper_abs"}:
        raise ValueError(f"Not a joint action mode: {action_mode}")
    if max_joint_delta <= 0:
        raise ValueError("max_joint_delta must be positive")
    return _limited_target(
        current_qpos,
        action,
        delta_mode=action_mode != "joint_abs",
        max_delta=np.full(6, max_joint_delta, dtype=np.float32),
        gripper_delta=action_mode == "joint_delta",
        gripper_min=gripper_min,
        gripper_max=gripper_max,
    )


def build_eef_target(
    current_eef_pose: np.ndarray,
    action: np.ndarray,
    action_mode: str,
    max_translation_delta: float = 0.015,
    max_rotation_delta: float = 0.20,
    gripper_min: float = 0.0,
    gripper_max: float = 0.08,
) -> np.ndarray:
    """Build one bounded XYZ/RPY/gripper target in SI-style units."""

    if action_mode not in {"eef_abs", "eef_delta", "eef_delta_gripper_abs"}:
        raise ValueError(f"Not an EEF action mode: {action_mode}")
    if max_translation_delta <= 0 or max_rotation_delta <= 0:
        raise ValueError("EEF delta limits must be positive")
    max_delta = np.array(
        [
            max_translation_delta,
            max_translation_delta,
            max_translation_delta,
            max_rotation_delta,
            max_rotation_delta,
            max_rotation_delta,
        ],
        dtype=np.float32,
    )
    target = _limited_target(
        current_eef_pose,
        action,
        delta_mode=action_mode != "eef_abs",
        max_delta=max_delta,
        gripper_delta=action_mode == "eef_delta",
        gripper_min=gripper_min,
        gripper_max=gripper_max,
    )
    target[3:6] = (target[3:6] + np.pi) % (2 * np.pi) - np.pi
    return target


def build_eef6d_target(
    current_eef_pose: np.ndarray,
    action: np.ndarray,
    action_mode: str,
    max_translation_delta: float = 0.015,
    max_rotation_delta: float = 0.20,
    gripper_min: float = 0.0,
    gripper_max: float = 0.08,
) -> np.ndarray:
    """Decode a current UMI/EEF-6D action into a bounded Piper 7D target."""

    if action_mode not in {
        "eef6d_abs",
        "eef6d_delta",
        "eef6d_delta_gripper_abs",
    }:
        raise ValueError(f"Not an EEF-6D action mode: {action_mode}")
    if max_translation_delta <= 0 or max_rotation_delta <= 0:
        raise ValueError("EEF-6D delta limits must be positive")

    current = _validate_action(current_eef_pose).astype(np.float64)
    action = _validate_eef6d_action(action).astype(np.float64)
    current_rotation = rpy_to_matrix(current[3:6])
    action_rotation = rotation_6d_to_matrix(action[3:9])
    is_delta = action_mode != "eef6d_abs"
    raw_position = current[:3] + action[:3] if is_delta else action[:3]
    raw_rotation = current_rotation @ action_rotation if is_delta else action_rotation
    if action_mode == "eef6d_delta":
        raw_gripper = current[6] + action[9]
    else:
        raw_gripper = action[9]

    translation_delta = _limit_vector(
        raw_position - current[:3], max_translation_delta
    )
    relative_rotation = current_rotation.T @ raw_rotation
    limited_rotation, _ = _limit_relative_rotation(
        relative_rotation, max_rotation_delta
    )
    target = current.copy()
    target[:3] += translation_delta
    target[3:6] = matrix_to_rpy(current_rotation @ limited_rotation)
    target[6] = np.clip(raw_gripper, gripper_min, gripper_max)
    return target.astype(np.float32)


def _to_sdk_joint_units(joint_action: np.ndarray) -> tuple[list[int], int]:
    factor = 1000.0 * 180.0 / np.pi
    joints = [int(round(float(value) * factor)) for value in joint_action[:6]]
    gripper = int(round(abs(float(joint_action[6])) * 1_000_000.0))
    return joints, gripper


def _to_sdk_eef_units(eef_action: np.ndarray) -> tuple[list[int], int]:
    factor = 1000.0 * 180.0 / np.pi
    pose = [
        int(round(float(eef_action[0]) * 1000.0) * 1000),
        int(round(float(eef_action[1]) * 1000.0) * 1000),
        int(round(float(eef_action[2]) * 1000.0) * 1000),
        int(round(float(eef_action[3]) * factor)),
        int(round(float(eef_action[4]) * factor)),
        int(round(float(eef_action[5]) * factor)),
    ]
    gripper = int(round(abs(float(eef_action[6])) * 1_000_000.0))
    return pose, gripper


class PiperActionExecutor:
    """Publish bounded targets to an already-open ``PiperStateReader``.

    Construction with ``enabled=False`` is a no-op dry-run.  The caller must
    pass ``enabled=True`` explicitly before any SDK command is sent.
    """

    def __init__(
        self,
        reader,
        enabled: bool,
        replay_mode: str,
        speed_percent: int = 10,
        gripper_effort: int = 1000,
        send_gap: float = 0.004,
        mode_refresh_interval: int = 30,
        gripper_refresh_interval: int = 30,
        gripper_epsilon: int = 1000,
        gripper_open_delay: float = 0.0,
        enable_timeout: float = 5.0,
        feedback_timeout: float = 2.0,
    ):
        if replay_mode not in {"joint", "eef"}:
            raise ValueError("replay_mode must be joint or eef")
        if not 1 <= speed_percent <= 100:
            raise ValueError("speed_percent must be between 1 and 100")
        self.reader = reader
        self.enabled = bool(enabled)
        self.replay_mode = replay_mode
        self.speed_percent = speed_percent
        self.gripper_effort = gripper_effort
        self.send_gap = max(0.0, send_gap)
        self.mode_refresh_interval = mode_refresh_interval
        self.gripper_refresh_interval = gripper_refresh_interval
        self.gripper_epsilon = max(0, gripper_epsilon)
        self.gripper_open_delay = max(0.0, gripper_open_delay)
        self.frame_index = 0
        self.last_gripper: int | None = None
        self.piper = getattr(reader, "piper", None) if self.enabled else None
        if self.enabled:
            if self.piper is None:
                raise RuntimeError("An open PiperStateReader is required for execution")
            self._wait_for_feedback(feedback_timeout)
            self._enable_piper(enable_timeout)
            self._set_mode()

    def _wait_for_feedback(self, timeout: float) -> None:
        if timeout <= 0:
            return
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if self.piper.GetCanFps() > 0:
                return
            time.sleep(0.05)
        raise RuntimeError("Piper CAN is up but no feedback frames were received")

    def _enable_piper(self, timeout: float) -> None:
        deadline = time.perf_counter() + max(0.0, timeout)
        while time.perf_counter() < deadline:
            if self.piper.EnablePiper():
                print("Piper enabled for policy execution.")
                return
            time.sleep(0.02)
        raise RuntimeError("Piper did not enable before --enable-timeout")

    def _set_mode(self) -> None:
        if self.replay_mode == "joint":
            self.piper.MotionCtrl_2(0x01, 0x01, self.speed_percent, 0x00)
        else:
            self.piper.MotionCtrl_1(0x00, 0x00, 0x00)
            if self.send_gap:
                time.sleep(self.send_gap)
            self.piper.MotionCtrl_2(0x01, 0x00, self.speed_percent, 0x00)
        if self.send_gap:
            time.sleep(self.send_gap)

    def _send_gripper(self, gripper: int) -> None:
        should_send = self.last_gripper is None or abs(gripper - self.last_gripper) > self.gripper_epsilon
        if self.gripper_refresh_interval > 0 and self.frame_index % self.gripper_refresh_interval == 0:
            should_send = True
        if not should_send:
            return
        if (
            self.gripper_open_delay > 0
            and self.last_gripper is not None
            and gripper > self.last_gripper + self.gripper_epsilon
        ):
            time.sleep(self.gripper_open_delay)
        self.piper.GripperCtrl(gripper, self.gripper_effort, 0x01, 0x00)
        self.last_gripper = gripper

    def publish_joint(self, target: np.ndarray) -> None:
        if not self.enabled:
            return
        joints, gripper = _to_sdk_joint_units(_validate_action(target))
        if self.frame_index == 0 or (
            self.mode_refresh_interval > 0
            and self.frame_index % self.mode_refresh_interval == 0
        ):
            self._set_mode()
        self.piper.JointCtrl(*joints)
        if self.send_gap:
            time.sleep(self.send_gap)
        self._send_gripper(gripper)
        if self.send_gap:
            time.sleep(self.send_gap)
        self.frame_index += 1

    def publish_eef(self, target: np.ndarray) -> None:
        if not self.enabled:
            return
        pose, gripper = _to_sdk_eef_units(_validate_action(target))
        if self.frame_index == 0 or (
            self.mode_refresh_interval > 0
            and self.frame_index % self.mode_refresh_interval == 0
        ):
            self._set_mode()
        self.piper.EndPoseCtrl(*pose)
        if self.send_gap:
            time.sleep(self.send_gap)
        self._send_gripper(gripper)
        if self.send_gap:
            time.sleep(self.send_gap)
        self.frame_index += 1

    def stop(self, emergency: bool = False) -> None:
        """Stop publishing; optionally latch the SDK emergency stop."""

        if not self.enabled or self.piper is None:
            return
        if emergency and hasattr(self.piper, "EmergencyStop"):
            self.piper.EmergencyStop(0x01)
            print("Piper emergency stop requested; reset/recover it manually before reuse.")
        elif hasattr(self.piper, "MotionCtrl_1"):
            self.piper.MotionCtrl_1(0x00, 0x00, 0x00)
