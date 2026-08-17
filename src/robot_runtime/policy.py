"""Thin policy adapters with a common action-chunk interface."""

from __future__ import annotations

from dataclasses import dataclass
import socket
from typing import Protocol
from urllib.parse import urlparse

import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    """Policy dimensions and capabilities known without running inference."""

    action_dim: int | None = None
    state_dim: int | None = None
    action_mode: str | None = None
    state_mode: str | None = None
    actions_denormalized: bool = True
    supports_tactile: bool = False


class PolicyBackend(Protocol):
    """Minimal interface used by the robot runtime."""

    @property
    def spec(self) -> PolicySpec: ...

    def predict_action(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        tactile: np.ndarray | None = None,
    ) -> np.ndarray: ...


def validate_action_chunk(
    actions: np.ndarray, expected_dim: int | None = None
) -> np.ndarray:
    """Return finite float32 actions shaped ``(H,D)``."""

    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[0] <= 0 or actions.shape[1] <= 0:
        raise ValueError(f"Expected policy actions shaped (H,D), got {actions.shape}")
    if expected_dim is not None and actions.shape[1] != expected_dim:
        raise ValueError(
            f"Expected {expected_dim}D policy actions, got {actions.shape}"
        )
    if not np.all(np.isfinite(actions)):
        raise ValueError("Policy returned NaN or infinite action values")
    return actions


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

    @property
    def spec(self) -> PolicySpec:
        # The OpenPI websocket protocol does not expose representation metadata.
        return PolicySpec(supports_tactile=True)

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
        return (
            image.transpose(2, 0, 1) if image.ndim == 3 else image.transpose(0, 3, 1, 2)
        )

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
        return validate_action_chunk(response["actions"])


class SmolVLAAdapter:
    """LeRobot SmolVLA adapter for a single RGB camera.

    Newer LeRobot checkpoints carry separate pre/post-processors.  The older
    LeRobot revision already used by this repository keeps normalization inside
    ``select_action``.  Both paths return denormalized action chunks here.
    """

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        revision: str | None = None,
        image_key: str = "cam_left_wrist",
    ) -> None:
        if not model_path:
            raise ValueError("SmolVLA requires a model path or Hugging Face repo ID")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "SmolVLA inference requires LeRobot with its smolvla extra. "
                "Install requirements-smolvla.txt in the inference environment."
            ) from exc

        self._torch = torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        make_pre_post_processors = None
        try:
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        except ImportError:
            try:
                from lerobot.common.policies.smolvla.modeling_smolvla import (
                    SmolVLAPolicy,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "Installed LeRobot does not provide the SmolVLA policy API. "
                    "Install requirements-smolvla.txt in the inference environment."
                ) from exc
            self._legacy = True
        else:
            self._legacy = False

        # Importing the concrete policy above registers its config subclass.
        try:
            from lerobot.configs import PreTrainedConfig
        except ImportError:
            try:
                from lerobot.configs.policies import PreTrainedConfig
            except ImportError as exc:
                raise RuntimeError(
                    "Installed LeRobot does not provide policy configuration APIs"
                ) from exc
        config_kwargs = {}
        if revision is not None:
            config_kwargs["revision"] = revision
        config = PreTrainedConfig.from_pretrained(model_path, **config_kwargs)
        config.device = self._device
        load_kwargs = {"config": config, **config_kwargs}
        self._policy = SmolVLAPolicy.from_pretrained(model_path, **load_kwargs)
        self._policy.to(self._device).eval()

        if self._legacy:
            self._preprocessor = None
            self._postprocessor = None
        else:
            processor_kwargs = {
                "preprocessor_overrides": {
                    "device_processor": {"device": self._device}
                },
                "postprocessor_overrides": {"device_processor": {"device": "cpu"}},
            }
            if revision is not None:
                processor_kwargs["pretrained_revision"] = revision
            self._preprocessor, self._postprocessor = make_pre_post_processors(
                self._policy.config,
                pretrained_path=model_path,
                **processor_kwargs,
            )

        config = self._policy.config
        self._image_key = self._resolve_image_key(config, image_key)
        state_feature = getattr(config, "robot_state_feature", None)
        action_feature = getattr(config, "action_feature", None)
        if state_feature is None or action_feature is None:
            raise ValueError(
                "SmolVLA checkpoint must declare observation.state and action features"
            )
        state_dim = int(state_feature.shape[0])
        action_dim = int(action_feature.shape[0])
        self._spec = PolicySpec(
            state_dim=state_dim,
            action_dim=action_dim,
            actions_denormalized=True,
            supports_tactile=False,
        )

    @staticmethod
    def _resolve_image_key(config, requested: str) -> str:
        image_features = dict(config.image_features)
        if len(image_features) != 1:
            raise ValueError(
                "The SmolVLA checkpoint must declare exactly one camera for this "
                f"runtime, got {sorted(image_features)}"
            )
        if requested in image_features:
            return requested
        qualified = f"observation.images.{requested}"
        if qualified in image_features:
            return qualified
        return next(iter(image_features))

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def _image_tensor(self, rgb: np.ndarray):
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB input, got {image.shape}")
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32, copy=False)
            if not np.all(np.isfinite(image)):
                raise ValueError("SmolVLA image contains NaN or infinite values")
            minimum = float(image.min())
            maximum = float(image.max())
            if minimum < 0.0 or maximum > 1.0:
                if minimum >= 0.0 and maximum <= 255.0:
                    image = image / 255.0
                else:
                    raise ValueError(
                        "SmolVLA float RGB input must be in [0,1] or [0,255]"
                    )
        chw = np.ascontiguousarray(image.transpose(2, 0, 1))
        return self._torch.from_numpy(chw)

    def _observation(self, rgb, state, instruction: str, batched: bool) -> dict:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (self._spec.state_dim,):
            raise ValueError(
                f"SmolVLA checkpoint expects {self._spec.state_dim}D state, "
                f"got {state.shape}"
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("SmolVLA state contains NaN or infinite values")
        image_tensor = self._image_tensor(rgb)
        state_tensor = self._torch.from_numpy(np.ascontiguousarray(state))
        if batched:
            image_tensor = image_tensor.unsqueeze(0).to(self._device)
            state_tensor = state_tensor.unsqueeze(0).to(self._device)
            instruction = [instruction]
        return {
            self._image_key: image_tensor,
            "observation.state": state_tensor,
            "task": instruction,
        }

    def _predict_current(self, rgb, state, instruction: str) -> np.ndarray:
        observation = self._observation(rgb, state, instruction, batched=False)
        batch = self._preprocessor(observation)
        with self._torch.inference_mode():
            chunk = self._policy.predict_action_chunk(batch)
        if chunk.ndim != 3 or chunk.shape[0] != 1:
            raise ValueError(
                f"SmolVLA predict_action_chunk must return (1,H,D), got {tuple(chunk.shape)}"
            )
        horizon = min(int(self._policy.config.n_action_steps), chunk.shape[1])
        if horizon <= 0:
            raise ValueError("SmolVLA checkpoint declares an empty action horizon")
        action_steps = []
        for index in range(horizon):
            action_steps.append(self._postprocessor(chunk[:, index, :]))
        actions = self._torch.stack(action_steps, dim=1).squeeze(0)
        return actions.detach().cpu().numpy()

    def _predict_legacy(self, rgb, state, instruction: str) -> np.ndarray:
        self._policy.reset()
        horizon = int(self._policy.config.n_action_steps)
        action_steps = []
        with self._torch.inference_mode():
            for _ in range(horizon):
                observation = self._observation(rgb, state, instruction, batched=True)
                action_steps.append(self._policy.select_action(observation))
        actions = self._torch.stack(action_steps, dim=1).squeeze(0)
        return actions.detach().cpu().numpy()

    def predict_action(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        instruction: str,
        tactile: np.ndarray | None = None,
    ) -> np.ndarray:
        if tactile is not None:
            raise ValueError(
                "This SmolVLA adapter does not support a separate tactile feature"
            )
        actions = (
            self._predict_legacy(rgb, state, instruction)
            if self._legacy
            else self._predict_current(rgb, state, instruction)
        )
        return validate_action_chunk(actions, expected_dim=self._spec.action_dim)


def create_policy(
    backend: str = "openpi",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    connect_timeout: float = 5.0,
    image_key: str = "cam_left_wrist",
    model_path: str | None = None,
    model_revision: str | None = None,
    device: str | None = None,
) -> PolicyBackend:
    """Create one of the small, explicitly supported policy adapters."""

    if backend == "openpi":
        return OpenPIClient(
            host=host,
            port=port,
            connect_timeout=connect_timeout,
            image_key=image_key,
        )
    if backend == "smolvla":
        if model_path is None:
            raise ValueError("--model-path is required for the SmolVLA backend")
        return SmolVLAAdapter(
            model_path=model_path,
            device=device,
            revision=model_revision,
            image_key=image_key,
        )
    raise ValueError(f"Unknown policy backend: {backend!r}")
