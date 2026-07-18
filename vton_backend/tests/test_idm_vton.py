"""Tests for `IDMVTONModel` and `IDMVTONWrapper`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from vton_backend.config.settings import ModelConfig
from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import ModelLoadError, WrapperError
from vton_backend.models.idm_vton import (
    IDMVTONHandle,
    IDMVTONModel,
    IDMVTONRawInput,
    RawIDMVTONOutput,
)
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager, ResolvedDevice
from vton_backend.wrappers.idm_vton_wrapper import IDMVTONInput, IDMVTONWrapper

pytest.importorskip("cv2")
pytest.importorskip("PIL")


def _make_model(extra_params: dict) -> IDMVTONModel:
    config = ModelConfig(
        name="idm_vton",
        checkpoint_filename="idm_vton_ip_adapter.safetensors",
        device="cpu",
        extra_params=extra_params,
    )
    device_manager = MagicMock(spec=DeviceManager)
    return IDMVTONModel(
        model_config=config,
        device_manager=device_manager,
        checkpoint_manager=MagicMock(),
        dependency_checker=DependencyChecker(),
    )


def _fake_checkpoint_info(tmp_path: Path) -> CheckpointInfo:
    checkpoint_path = tmp_path / "idm_vton_ip_adapter.safetensors"
    checkpoint_path.write_bytes(b"\x00" * 16)
    return CheckpointInfo(
        model_name="idm_vton", path=checkpoint_path, size_bytes=16, sha256=None
    )


def _cpu_device() -> ResolvedDevice:
    return ResolvedDevice(
        device_type=DeviceType.CPU,
        device_index=-1,
        device_string="cpu",
        fallback_applied=False,
    )


def _person_image() -> np.ndarray:
    return np.random.randint(0, 255, size=(120, 100, 3), dtype=np.uint8)


def _person_mask() -> np.ndarray:
    mask = np.zeros((120, 100), dtype=np.uint8)
    mask[30:90, 20:80] = 255
    return mask


def _garment_image() -> np.ndarray:
    return np.random.randint(0, 255, size=(96, 96, 3), dtype=np.uint8)


class TestIDMVTONModelMetadata:
    def test_metadata_fields(self) -> None:
        model = _make_model({})
        metadata = model.metadata
        assert metadata.name == "idm_vton"
        assert metadata.task == "virtual_try_on"
        assert "try-on" in metadata.tags

    def test_required_dependencies_include_core_libraries(self) -> None:
        model = _make_model({})
        names = {dep.import_name for dep in model.required_dependencies}
        assert {"torch", "diffusers", "transformers", "cv2", "PIL"}.issubset(names)


class TestIDMVTONModelLoadValidation:
    def test_missing_base_model_repo_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model({"base_model_repo": ""})
        with pytest.raises(ModelLoadError, match="base_model_repo"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())

    def test_unsupported_scheduler_type_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model({"scheduler_type": "not-a-real-scheduler"})
        with pytest.raises(ModelLoadError, match="scheduler_type"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())


class TestBuildScheduler:
    @pytest.mark.parametrize(
        "scheduler_type",
        ["ddim", "dpm_solver_multistep", "euler", "pndm"],
    )
    def test_every_supported_scheduler_type_builds(self, scheduler_type: str) -> None:
        pytest.importorskip("diffusers")
        from diffusers import DDIMScheduler

        base_config = DDIMScheduler().config
        scheduler = IDMVTONModel._build_scheduler(scheduler_type, base_config)
        assert scheduler is not None


class TestIDMVTONModelPredict:
    def test_predict_impl_assembles_output_from_pipeline_result(self) -> None:
        torch = pytest.importorskip("torch")
        from PIL import Image

        model = _make_model(
            {"num_inference_steps": 5, "guidance_scale": 3.0, "default_seed": 11}
        )

        fake_image = Image.fromarray(
            np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB"
        )
        fake_result = MagicMock()
        fake_result.images = [fake_image]

        fake_pipeline = MagicMock(return_value=fake_result)
        fake_pipeline.set_ip_adapter_scale = MagicMock()

        handle = IDMVTONHandle(
            pipeline=fake_pipeline, device_string="cpu", torch_dtype=torch.float32
        )
        raw_input = IDMVTONRawInput(
            person_image=_person_image(),
            person_mask=_person_mask(),
            garment_image=_garment_image(),
            garment_description="a red cotton t-shirt",
            output_width=64,
            output_height=64,
        )

        output = model._predict_impl(handle, raw_input)

        assert isinstance(output, RawIDMVTONOutput)
        assert output.image.shape == (64, 64, 3)
        assert output.seed_used == 11
        fake_pipeline.assert_called_once()
        call_kwargs = fake_pipeline.call_args.kwargs
        assert call_kwargs["num_inference_steps"] == 5
        assert call_kwargs["guidance_scale"] == 3.0
        assert call_kwargs["prompt"] == "a red cotton t-shirt"
        assert call_kwargs["mask_image"].size == (64, 64)

    def test_explicit_ip_adapter_scale_overrides_pipeline(self) -> None:
        torch = pytest.importorskip("torch")
        from PIL import Image

        model = _make_model({})
        fake_result = MagicMock()
        fake_result.images = [
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), mode="RGB")
        ]
        fake_pipeline = MagicMock(return_value=fake_result)
        fake_pipeline.set_ip_adapter_scale = MagicMock()
        handle = IDMVTONHandle(
            pipeline=fake_pipeline, device_string="cpu", torch_dtype=torch.float32
        )
        raw_input = IDMVTONRawInput(
            person_image=_person_image(),
            person_mask=_person_mask(),
            garment_image=_garment_image(),
            garment_description="a blue jacket",
            ip_adapter_scale=0.5,
            output_width=32,
            output_height=32,
        )

        model._predict_impl(handle, raw_input)

        fake_pipeline.set_ip_adapter_scale.assert_any_call(0.5)


class TestIDMVTONWrapper:
    def test_preprocess_builds_raw_input(self) -> None:
        wrapper = IDMVTONWrapper(model=MagicMock())
        domain_input = IDMVTONInput(
            person_image=_person_image(),
            person_mask=_person_mask(),
            garment_image=_garment_image(),
            garment_description="a white blouse",
            options={"seed": 7, "output_width": 256, "output_height": 320},
        )
        raw = wrapper.preprocess(domain_input)
        assert raw.garment_description == "a white blouse"
        assert raw.seed == 7
        assert raw.output_width == 256
        assert raw.person_image.shape == _person_image().shape

    def test_preprocess_rejects_empty_description(self) -> None:
        wrapper = IDMVTONWrapper(model=MagicMock())
        domain_input = IDMVTONInput(
            person_image=_person_image(),
            person_mask=_person_mask(),
            garment_image=_garment_image(),
            garment_description="   ",
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_empty_mask(self) -> None:
        wrapper = IDMVTONWrapper(model=MagicMock())
        domain_input = IDMVTONInput(
            person_image=_person_image(),
            person_mask=np.zeros((120, 100), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a red dress",
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_malformed_person_image(self) -> None:
        wrapper = IDMVTONWrapper(model=MagicMock())
        domain_input = IDMVTONInput(
            person_image=np.zeros((10, 10), dtype=np.uint8),  # missing channel dim
            person_mask=_person_mask(),
            garment_image=_garment_image(),
            garment_description="a red dress",
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_postprocess_wraps_raw_output(self) -> None:
        wrapper = IDMVTONWrapper(model=MagicMock())
        raw_output = RawIDMVTONOutput(
            image=np.zeros((128, 96, 3), dtype=np.uint8), seed_used=55
        )
        result = wrapper.postprocess(raw_output)
        assert result.width == 96
        assert result.height == 128
        assert result.seed_used == 55
        assert result.to_dict()["seed_used"] == 55
