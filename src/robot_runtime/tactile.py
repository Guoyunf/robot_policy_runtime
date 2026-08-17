"""Optional paired Xense tactile reader.

Each Xense sensor returns a force-vector field shaped ``(35, 20, 3)``.
The HDF5 collector stores this raw field.  OpenPI/LeRobot consumers normally
use its per-point magnitude, stacked as ``(2, 35, 20)`` in left/right order.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib.util
from pathlib import Path

import numpy as np


TACTILE_FORCE_SHAPE = (35, 20, 3)
DEFAULT_TACTILE_SENSOR_MAP = {"left": "OG001219", "right": "OG001218"}
_NVIDIA_LIBRARY_HANDLES: list[object] = []


def _preload_cudnn9() -> None:
    """Load Xense's cuDNN 9 dependencies globally when GPU mode is used."""

    if _NVIDIA_LIBRARY_HANDLES:
        return
    spec = importlib.util.find_spec("nvidia.cudnn")
    locations = list(spec.submodule_search_locations or []) if spec else []
    if not locations:
        raise RuntimeError(
            "Xense GPU inference requires cuDNN 9. Install requirements-tactile.txt "
            "or pass --allow-tactile-cpu."
        )
    library_dir = Path(locations[0]) / "lib"
    libraries = sorted(
        {path.resolve() for path in library_dir.glob("libcudnn*.so.9")},
        key=lambda path: (path.name != "libcudnn.so.9", path.name),
    )
    if not libraries:
        raise RuntimeError(f"No cuDNN 9 library found in {library_dir}")

    remaining = list(libraries)
    while remaining:
        failed = []
        for library in remaining:
            try:
                _NVIDIA_LIBRARY_HANDLES.append(
                    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
                )
            except OSError:
                failed.append(library)
        if len(failed) == len(remaining):
            raise RuntimeError("Could not preload Xense cuDNN 9 libraries")
        remaining = failed


def _load_sensor_class(require_gpu: bool):
    if require_gpu:
        _preload_cudnn9()
    try:
        from xensesdk import Sensor
    except ImportError as exc:
        raise RuntimeError(
            "Xense SDK is unavailable; install requirements-tactile.txt."
        ) from exc
    return Sensor


class _XenseSensor:
    def __init__(self, sensor_id: str, infer_mode: str, require_gpu: bool):
        self.sensor_id = int(sensor_id) if str(sensor_id).isdecimal() else str(sensor_id)
        self.infer_mode = infer_mode
        self.require_gpu = require_gpu
        self.sensor_class = _load_sensor_class(require_gpu)
        self.sensor = None

    def __enter__(self) -> "_XenseSensor":
        try:
            self.sensor = self.sensor_class.create(
                self.sensor_id, infer_mode=self.infer_mode
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize Xense sensor {self.sensor_id!r}. "
                "Check that its /dev/video node is present and not occupied by "
                "XenseGUI or another camera process."
            ) from exc
        if not self.sensor:
            raise RuntimeError(f"Failed to open Xense sensor {self.sensor_id!r}")
        if self.require_gpu and not self.using_gpu:
            self.sensor.release()
            self.sensor = None
            raise RuntimeError(
                f"Xense sensor {self.sensor_id!r} fell back to CPU inference"
            )
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.sensor is not None:
            self.sensor.release()
            self.sensor = None

    @property
    def using_gpu(self) -> bool:
        return bool(self.sensor.infer_engine_using_gpu)

    def calibrate(self) -> None:
        self.sensor.calibrateSensor()

    def read_force(self) -> np.ndarray:
        force = self.sensor.selectSensorInfo(self.sensor_class.OutputType.Force)
        if force is None:
            raise RuntimeError(f"Xense sensor {self.sensor_id!r} returned no force data")
        force = np.asarray(force, dtype=np.float32)
        if force.shape != TACTILE_FORCE_SHAPE:
            raise RuntimeError(
                f"Xense force shape {force.shape}; expected {TACTILE_FORCE_SHAPE}"
            )
        return force.copy()


class XenseTactileSensors:
    """Context-managed left/right Xense pair with concurrent reads."""

    def __init__(
        self,
        sensor_map: dict[str, str] | None = None,
        infer_mode: str = "fast",
        require_gpu: bool = True,
    ):
        self.sensor_map = dict(sensor_map or DEFAULT_TACTILE_SENSOR_MAP)
        self.infer_mode = infer_mode
        self.require_gpu = require_gpu
        self._sensors: dict[str, _XenseSensor] = {}
        self._executor: ThreadPoolExecutor | None = None

    def __enter__(self) -> "XenseTactileSensors":
        if set(self.sensor_map) != {"left", "right"}:
            raise ValueError("Tactile sensor map must contain left and right")
        if len(set(map(str, self.sensor_map.values()))) != 2:
            raise ValueError("Left and right Xense sensor IDs must differ")

        Sensor = _load_sensor_class(self.require_gpu)
        detected = Sensor.scanSerialNumber() or {}
        detected_ids = {str(value) for value in detected}
        missing = sorted(
            set(map(str, self.sensor_map.values())) - detected_ids
        )
        if missing:
            raise RuntimeError(
                f"Xense sensors not detected: {missing}; close XenseGUI if it is open"
            )

        try:
            for side, sensor_id in self.sensor_map.items():
                sensor = _XenseSensor(sensor_id, self.infer_mode, self.require_gpu)
                self._sensors[side] = sensor.__enter__()
            self._executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="xense-force"
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for sensor in self._sensors.values():
            sensor.__exit__(exc_type, exc, traceback)
        self._sensors = {}

    @property
    def infer_engines_using_gpu(self) -> dict[str, bool]:
        return {side: sensor.using_gpu for side, sensor in self._sensors.items()}

    def calibrate(self) -> None:
        for side, sensor in self._sensors.items():
            sensor.calibrate()
            print(f"Calibrated {side} Xense sensor ({self.sensor_map[side]}).")

    def start_force_read(self):
        if self._executor is None:
            raise RuntimeError("Xense tactile sensors are not open")
        return {
            side: self._executor.submit(sensor.read_force)
            for side, sensor in self._sensors.items()
        }

    @staticmethod
    def finish_force_read(futures) -> dict[str, np.ndarray]:
        return {side: future.result() for side, future in futures.items()}

    def read_force(self) -> dict[str, np.ndarray]:
        return self.finish_force_read(self.start_force_read())

    def warmup(self, frame_count: int) -> None:
        for _ in range(max(0, frame_count)):
            self.read_force()


def force_grid_dual(
    tactile: dict[str, np.ndarray], scale: float | None = None
) -> np.ndarray:
    """Convert raw left/right force vectors to a policy input grid.

    With no scale this returns raw force magnitude, matching the converter's
    LeRobot feature.  A positive scale applies the common ``clip(force/scale,
    0, 5)`` normalization used by compact tactile policies.
    """

    try:
        left = np.asarray(tactile["left"], dtype=np.float32)
        right = np.asarray(tactile["right"], dtype=np.float32)
    except KeyError as exc:
        raise ValueError("Tactile input must contain left and right force fields") from exc
    if left.shape != TACTILE_FORCE_SHAPE or right.shape != TACTILE_FORCE_SHAPE:
        raise ValueError(
            f"Expected left/right tactile shape {TACTILE_FORCE_SHAPE}, "
            f"got {left.shape}/{right.shape}"
        )
    grid = np.stack(
        [np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)], axis=0
    ).astype(np.float32, copy=False)
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Tactile scale must be a positive finite number")
        grid = np.clip(grid / float(scale), 0.0, 5.0)
    return grid
