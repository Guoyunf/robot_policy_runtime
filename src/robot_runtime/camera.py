"""Small RealSense color-camera adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyrealsense2 as rs


class ColorCamera:
    """Read RGB frames from one RealSense color stream.

    The class intentionally does not save images, start ROS nodes, or expose
    depth/IMU streams. Those features can be added later without changing the
    robot interface.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial: str | None = None,
        settle_frames: int = 15,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.serial = serial
        self.settle_frames = settle_frames
        self._pipeline = rs.pipeline()
        self._config = rs.config()
        if serial:
            self._config.enable_device(serial)
        self._config.enable_stream(
            rs.stream.color, width, height, rs.format.rgb8, fps
        )
        self._profile: Any | None = None

    def __enter__(self) -> "ColorCamera":
        self._profile = self._pipeline.start(self._config)
        try:
            for _ in range(self.settle_frames):
                self._pipeline.wait_for_frames(1000)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._profile is not None:
            self._pipeline.stop()
            self._profile = None

    @property
    def device_serial(self) -> str:
        if self._profile is None:
            raise RuntimeError("Camera is not running")
        device = self._profile.get_device()
        return device.get_info(rs.camera_info.serial_number)

    @property
    def device_name(self) -> str:
        if self._profile is None:
            raise RuntimeError("Camera is not running")
        device = self._profile.get_device()
        return device.get_info(rs.camera_info.name)

    def read_rgb(self, timeout_ms: int = 1000) -> np.ndarray:
        if self._profile is None:
            raise RuntimeError("Camera is not running")
        frames = self._pipeline.wait_for_frames(timeout_ms)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("RealSense did not return a color frame")
        image = np.asanyarray(color_frame.get_data())
        expected_shape = (self.height, self.width, 3)
        if image.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected color frame shape: {image.shape}; "
                f"expected {expected_shape}"
            )
        return np.array(image, copy=True)
