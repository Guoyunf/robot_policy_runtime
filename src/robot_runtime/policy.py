"""OpenPI websocket adapter for one camera image and optional tactile input."""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import numpy as np


def build_observation_payload(
    rgb: np.ndarray,
    state: np.ndarray,
    instruction: str,
    image_key: str = "cam_left_wrist",
    tactile: np.ndarray | None = None,
) -> dict:
    """Build an observation without synthetic camera inputs."""

    rgb = np.asarray(rgb)
    if rgb.ndim not in (3, 4) or rgb.shape[-1] != 3:
        raise ValueError(f"Expected HWC or THWC RGB input, got {rgb.shape}")
    if not image_key:
        raise ValueError("image_key cannot be empty")
    return {
        "image": rgb,
        "image_key": image_key,
        "instruction": instruction,
        "state": np.asarray(state, dtype=np.float32),
        "tactile": None if tactile is None else np.asarray(tactile, dtype=np.float32),
    }


class OpenPIClient:
    """Thin adapter around ``openpi_client.websocket_client_policy``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        connect_timeout: float = 5.0,
        image_key: str = "cam_left_wrist",
    ) -> None:
        try:
            from openpi_client import image_tools, websocket_client_policy
        except ImportError as exc:
            raise RuntimeError(
                "OpenPI inference requires openpi-client. Install it from the "
                "OpenPI checkout; see README.md."
            ) from exc

        self._image_tools = image_tools
        self._websocket_client_policy = websocket_client_policy
        self._host = host
        self._port = port
        self._connect_timeout = connect_timeout
        self._image_key = image_key
        self._client = None

    def _ensure_connected(self) -> None:
        if self._client is not None:
            return

        parsed = urlparse(self._host if "://" in self._host else f"//{self._host}")
        hostname = parsed.hostname or self._host
        port = parsed.port or self._port
        try:
            with socket.create_connection(
                (hostname, port), timeout=self._connect_timeout
            ):
                pass
        except OSError as exc:
            raise RuntimeError(
                f"OpenPI policy server is not reachable at {hostname}:{port} "
                f"within {self._connect_timeout:.1f}s"
            ) from exc

        self._client = self._websocket_client_policy.WebsocketClientPolicy(
            self._host, self._port
        )

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = self._image_tools.convert_to_uint8(np.asarray(image))
        if image.ndim not in (3, 4) or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC or THWC RGB input, got {image.shape}")
        return image.transpose(2, 0, 1) if image.ndim == 3 else image.transpose(0, 3, 1, 2)

    def _build_observation(self, payload: dict) -> dict:
        actual_image = self._prepare_image(payload["image"])
        image_key = payload.get("image_key", self._image_key)

        observation = {
            "state": np.asarray(payload["state"], dtype=np.float32),
            "images": {image_key: actual_image},
            "prompt": payload["instruction"],
        }
        if payload.get("tactile") is not None:
            tactile = np.asarray(payload["tactile"], dtype=np.float32)
            if tactile.shape != (2, 35, 20):
                raise ValueError(
                    f"Expected tactile force_grid_dual shape (2,35,20), got {tactile.shape}"
                )
            observation["tactile"] = {"force_grid_dual": tactile}
        return observation

    def predict_action(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        tactile: np.ndarray | None = None,
    ) -> np.ndarray:
        self._ensure_connected()
        payload = build_observation_payload(
            rgb,
            state,
            instruction,
            image_key=self._image_key,
            tactile=tactile,
        )
        response = self._client.infer(self._build_observation(payload))
        if "actions" not in response:
            raise RuntimeError(f"OpenPI response has no 'actions' field: {response}")
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2 or actions.shape[1] <= 0:
            raise ValueError(f"Expected policy actions shaped (N,D), got {actions.shape}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("Policy returned NaN or infinite action values")
        return actions
