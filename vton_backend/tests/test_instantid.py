"""Tests for `InstantIDModel` and `InstantIDWrapper`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from vton_backend.config.settings import ModelConfig
from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import ModelLoadError, WrapperError
from vton_backend.models.instantid_model import (
    InstantIDHandle,
    InstantIDModel,
    InstantIDRawInput,
    RawInstantIDOutput,
)
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager, ResolvedDevice
from vton_backend.wrappers.insightface_wrapper import FaceDetection
from vton_backend.wrappers.instantid_wrapper import InstantIDInput, InstantIDWrapper

pytest.importorskip("cv2")
pytest.importorskip("PIL")


def _make_model(extra_params: dict) -> InstantIDModel:
    config = ModelConfig(
        name="instantid",
        checkpoint_filename="instantid_ip_adapter.bin",
        device="cpu",
        extra_params=extra_params,
    )
    device_manager = MagicMock(spec=DeviceManager)
    return InstantIDModel(
        model_config=config,
        device_manager=device_manager,
        checkpoint_manager=MagicMock(),
        dependency_checker=DependencyChecker(),
    )


def _fake_checkpoint_info(tmp_path: Path) -> CheckpointInfo:
    checkpoint_path = tmp_path / "instantid_ip_adapter.bin"
    checkpoint_path.write_bytes(b"\x00" * 16)
    return CheckpointInfo(
        model_name="instantid", path=checkpoint_path, size_bytes=16, sha256=None
    )


def _cpu_device() -> ResolvedDevice:
    return ResolvedDevice(
        device_type=DeviceType.CPU,
        device_index=-1,
        device_string="cpu",
        fallback_applied=False,
    )


def _face_landmarks() -> np.ndarray:
    return np.array(
        [[30.0, 40.0], [70.0, 40.0], [50.0, 60.0], [35.0, 80.0], [65.0, 80.0]],
        dtype=np.float32,
    )


class TestInstantIDModelMetadata:
    def test_metadata_fields(self) -> None:
        model = _make_model({})
        metadata = model.metadata
        assert metadata.name == "instantid"
        assert metadata.task == "face_identity"
        assert "identity" in metadata.tags

    def test_required_dependencies_include_core_libraries(self) -> None:
        model = _make_model({})
        names = {dep.import_name for dep in model.required_dependencies}
        assert {"torch", "diffusers", "transformers", "cv2", "PIL"}.issubset(names)


class TestInstantIDModelLoadValidation:
    def test_missing_sdxl_base_model_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model({"sdxl_base_model": ""})
        with pytest.raises(ModelLoadError, match="sdxl_base_model"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())

    def test_missing_controlnet_repo_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model(
            {
                "sdxl_base_model": "stabilityai/stable-diffusion-xl-base-1.0",
                "controlnet_repo": "",
            }
        )
        with pytest.raises(ModelLoadError, match="controlnet_repo"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())


class TestDrawFaceKeypointsImage:
    def test_output_matches_requested_canvas_size(self) -> None:
        model = _make_model({})
        image = model._draw_face_keypoints_image(
            _face_landmarks(), source_size=(100, 120), output_size=(256, 256)
        )
        assert image.size == (256, 256)
        assert image.mode == "RGB"

    def test_output_is_non_empty(self) -> None:
        model = _make_model({})
        image = model._draw_face_keypoints_image(
            _face_landmarks(), source_size=(100, 120), output_size=(256, 256)
        )
        pixels = np.array(image)
        assert pixels.sum() > 0  # keypoints/lines were actually drawn


class TestInstantIDModelPredict:
    def test_predict_impl_assembles_output_from_pipeline_result(self) -> None:
        torch = pytest.importorskip("torch")
        from PIL import Image

        model = _make_model(
            {"num_inference_steps": 5, "guidance_scale": 4.0, "default_seed": 7}
        )

        fake_image = Image.fromarray(
            np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB"
        )
        fake_result = MagicMock()
        fake_result.images = [fake_image]

        fake_pipeline = MagicMock(return_value=fake_result)
        fake_pipeline.set_ip_adapter_scale = MagicMock()

        handle = InstantIDHandle(
            pipeline=fake_pipeline, device_string="cpu", torch_dtype=torch.float32
        )
        raw_input = InstantIDRawInput(
            face_embedding=np.random.rand(512).astype(np.float32),
            face_landmarks_5=_face_landmarks(),
            source_image_size=(100, 120),
            prompt="a person wearing a red jacket",
            output_width=64,
            output_height=64,
        )

        output = model._predict_impl(handle, raw_input)

        assert isinstance(output, RawInstantIDOutput)
        assert output.image.shape == (64, 64, 3)
        assert output.seed_used == 7
        fake_pipeline.assert_called_once()
        call_kwargs = fake_pipeline.call_args.kwargs
        assert call_kwargs["num_inference_steps"] == 5
        assert call_kwargs["guidance_scale"] == 4.0


class TestInstantIDWrapper:
    def _face(self, with_embedding: bool = True) -> FaceDetection:
        return FaceDetection(
            bbox_xyxy=(10.0, 10.0, 90.0, 110.0),
            score=0.98,
            landmarks_5=_face_landmarks().tolist(),
            embedding=[0.1] * 512 if with_embedding else [],
        )

    def test_preprocess_builds_raw_input(self) -> None:
        wrapper = InstantIDWrapper(model=MagicMock())
        domain_input = InstantIDInput(
            face=self._face(),
            source_image_size=(100, 120),
            prompt="a person, studio lighting",
            options={"seed": 123, "output_width": 512, "output_height": 512},
        )
        raw = wrapper.preprocess(domain_input)
        assert raw.prompt == "a person, studio lighting"
        assert raw.seed == 123
        assert raw.output_width == 512
        assert raw.face_embedding.shape == (512,)

    def test_preprocess_rejects_empty_embedding(self) -> None:
        wrapper = InstantIDWrapper(model=MagicMock())
        domain_input = InstantIDInput(
            face=self._face(with_embedding=False),
            source_image_size=(100, 120),
            prompt="a person",
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_empty_prompt(self) -> None:
        wrapper = InstantIDWrapper(model=MagicMock())
        domain_input = InstantIDInput(
            face=self._face(), source_image_size=(100, 120), prompt="   "
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_postprocess_wraps_raw_output(self) -> None:
        wrapper = InstantIDWrapper(model=MagicMock())
        raw_output = RawInstantIDOutput(
            image=np.zeros((128, 96, 3), dtype=np.uint8), seed_used=99
        )
        result = wrapper.postprocess(raw_output)
        assert result.width == 96
        assert result.height == 128
        assert result.seed_used == 99
        assert result.to_dict()["seed_used"] == 99
