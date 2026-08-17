from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

sys.modules.setdefault("pyrealsense2", types.ModuleType("pyrealsense2"))
fake_piper_sdk = types.ModuleType("piper_sdk")
fake_piper_sdk.C_PiperInterface_V2 = object
sys.modules.setdefault("piper_sdk", fake_piper_sdk)

from robot_runtime.policy import (  # noqa: E402
    OpenPIClient,
    SmolVLAAdapter,
    create_policy,
    validate_action_chunk,
)


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    @property
    def ndim(self):
        return self.value.ndim

    @property
    def shape(self):
        return self.value.shape

    def __getitem__(self, item):
        return FakeTensor(self.value[item])

    def unsqueeze(self, axis):
        return FakeTensor(np.expand_dims(self.value, axis))

    def squeeze(self, axis=None):
        return FakeTensor(np.squeeze(self.value, axis=axis))

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return self.value


class FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.cuda = types.SimpleNamespace(is_available=lambda: False)

    @staticmethod
    def from_numpy(value):
        return FakeTensor(value)

    @staticmethod
    def stack(values, dim=0):
        return FakeTensor(np.stack([value.value for value in values], axis=dim))

    @staticmethod
    def inference_mode():
        return nullcontext()


class PolicyTests(unittest.TestCase):
    def test_validate_action_chunk_normalizes_shape_and_rejects_nonfinite(self):
        result = validate_action_chunk(np.arange(7, dtype=np.float32), expected_dim=7)
        self.assertEqual(result.shape, (1, 7))
        self.assertEqual(result.dtype, np.float32)
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            validate_action_chunk([[0.0, np.nan]])
        with self.assertRaisesRegex(ValueError, "Expected 7D"):
            validate_action_chunk(np.zeros((2, 10)), expected_dim=7)

    def test_openpi_payload_and_output_remain_backward_compatible(self):
        image_tools = types.SimpleNamespace(
            convert_to_uint8=lambda image: np.asarray(image, dtype=np.uint8)
        )
        websocket_module = types.SimpleNamespace(WebsocketClientPolicy=object)
        openpi_module = types.ModuleType("openpi_client")
        openpi_module.image_tools = image_tools
        openpi_module.websocket_client_policy = websocket_module

        with mock.patch.dict(sys.modules, {"openpi_client": openpi_module}):
            client = OpenPIClient(image_key="cam_left_wrist")
        captured = {}

        class FakeClient:
            def infer(self, observation):
                captured.update(observation)
                return {"actions": np.zeros((2, 7), dtype=np.float32)}

        client._client = FakeClient()
        actions = client.predict_action(
            np.zeros((8, 6, 3), dtype=np.uint8),
            np.zeros(7, dtype=np.float32),
            "pick",
        )
        self.assertEqual(actions.shape, (2, 7))
        self.assertEqual(captured["images"]["cam_left_wrist"].shape, (3, 8, 6))
        self.assertEqual(captured["prompt"], "pick")
        self.assertEqual(captured["state"].dtype, np.float32)

    def test_factory_defaults_to_openpi(self):
        openpi_module = types.ModuleType("openpi_client")
        openpi_module.image_tools = types.SimpleNamespace()
        openpi_module.websocket_client_policy = types.SimpleNamespace()
        with mock.patch.dict(sys.modules, {"openpi_client": openpi_module}):
            policy = create_policy()
        self.assertIsInstance(policy, OpenPIClient)
        with self.assertRaisesRegex(ValueError, "Unknown policy backend"):
            create_policy("unknown")
        with self.assertRaisesRegex(ValueError, "model-path is required"):
            create_policy("smolvla")

    def test_smolvla_rejects_multicamera_checkpoint(self):
        config = types.SimpleNamespace(
            image_features={
                "observation.images.front": object(),
                "observation.images.wrist": object(),
            }
        )
        with self.assertRaisesRegex(ValueError, "exactly one camera"):
            SmolVLAAdapter._resolve_image_key(config, "front")

    def test_current_smolvla_processor_pipeline_returns_denormalized_chunk(self):
        fake_torch = FakeTorch()

        class Feature:
            def __init__(self, size):
                self.shape = (size,)

        class Config:
            image_features = {"observation.images.cam_left_wrist": object()}
            robot_state_feature = Feature(7)
            action_feature = Feature(7)
            n_action_steps = 2

        class FakePolicy:
            config = Config()

            @classmethod
            def from_pretrained(cls, model_path, **kwargs):
                return cls()

            def to(self, device):
                return self

            def eval(self):
                return self

            def predict_action_chunk(self, batch):
                self.last_batch = batch
                return FakeTensor(np.ones((1, 2, 7), dtype=np.float32))

        class FakePreTrainedConfig:
            @staticmethod
            def from_pretrained(model_path, **kwargs):
                return Config()

        postprocess_calls = []

        def make_processors(config, pretrained_path, **kwargs):
            def preprocess(observation):
                return observation

            def postprocess(action):
                postprocess_calls.append(action.shape)
                return FakeTensor(action.value + 2.0)

            return preprocess, postprocess

        modules = {
            "torch": fake_torch,
            "lerobot": types.ModuleType("lerobot"),
            "lerobot.configs": types.ModuleType("lerobot.configs"),
            "lerobot.policies": types.ModuleType("lerobot.policies"),
            "lerobot.policies.factory": types.ModuleType("lerobot.policies.factory"),
            "lerobot.policies.smolvla": types.ModuleType("lerobot.policies.smolvla"),
            "lerobot.policies.smolvla.modeling_smolvla": types.ModuleType(
                "lerobot.policies.smolvla.modeling_smolvla"
            ),
        }
        modules["lerobot.configs"].PreTrainedConfig = FakePreTrainedConfig
        modules["lerobot.policies.factory"].make_pre_post_processors = make_processors
        modules["lerobot.policies.smolvla.modeling_smolvla"].SmolVLAPolicy = FakePolicy

        with mock.patch.dict(sys.modules, modules):
            adapter = SmolVLAAdapter("checkpoint", device="cpu")
            actions = adapter.predict_action(
                np.zeros((8, 6, 3), dtype=np.uint8),
                np.zeros(7, dtype=np.float32),
                "pick",
            )
        self.assertEqual(actions.shape, (2, 7))
        np.testing.assert_array_equal(actions, np.full((2, 7), 3.0))
        self.assertEqual(postprocess_calls, [(1, 7), (1, 7)])
        self.assertTrue(adapter.spec.actions_denormalized)
        with self.assertRaisesRegex(ValueError, "does not support"):
            adapter.predict_action(
                np.zeros((8, 6, 3), dtype=np.uint8),
                np.zeros(7, dtype=np.float32),
                "pick",
                tactile=np.zeros((2, 35, 20), dtype=np.float32),
            )

    def test_legacy_smolvla_queue_is_returned_as_one_chunk(self):
        fake_torch = FakeTorch()

        class Feature:
            shape = (7,)

        class Config:
            image_features = {"observation.images.cam_left_wrist": object()}
            robot_state_feature = Feature()
            action_feature = Feature()
            n_action_steps = 3
            device = "cpu"

        class FakePreTrainedConfig:
            @staticmethod
            def from_pretrained(model_path, **kwargs):
                return Config()

        class FakePolicy:
            def __init__(self, config):
                self.config = config
                self.index = 0

            @classmethod
            def from_pretrained(cls, model_path, config, **kwargs):
                return cls(config)

            def to(self, device):
                return self

            def eval(self):
                return self

            def reset(self):
                self.index = 0

            def select_action(self, observation):
                self.index += 1
                return FakeTensor(np.full((1, 7), self.index, dtype=np.float32))

        modules = {
            "torch": fake_torch,
            "lerobot": types.ModuleType("lerobot"),
            "lerobot.configs": types.ModuleType("lerobot.configs"),
            "lerobot.common": types.ModuleType("lerobot.common"),
            "lerobot.common.policies": types.ModuleType("lerobot.common.policies"),
            "lerobot.common.policies.smolvla": types.ModuleType(
                "lerobot.common.policies.smolvla"
            ),
            "lerobot.common.policies.smolvla.modeling_smolvla": types.ModuleType(
                "lerobot.common.policies.smolvla.modeling_smolvla"
            ),
        }
        modules["lerobot.configs"].PreTrainedConfig = FakePreTrainedConfig
        modules[
            "lerobot.common.policies.smolvla.modeling_smolvla"
        ].SmolVLAPolicy = FakePolicy

        with mock.patch.dict(sys.modules, modules):
            adapter = SmolVLAAdapter("checkpoint", device="cpu")
            actions = adapter.predict_action(
                np.zeros((8, 6, 3), dtype=np.uint8),
                np.zeros(7, dtype=np.float32),
                "pick",
            )
        self.assertEqual(actions.shape, (3, 7))
        np.testing.assert_array_equal(actions[:, 0], [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
