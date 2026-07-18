"""Tests for `SAM2Model` and `SAM2Wrapper`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from vton_backend.config.settings import ModelConfig
from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import ModelLoadError, WrapperError
from vton_backend.models.sam2 import RawSAM2Output, SAM2Handle, SAM2Model, SAM2RawInput
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager, ResolvedDevice
from vton_backend.wrappers.sam2_wrapper import SAM2Input, SAM2Wrapper


def _make_model(extra_params: dict) -> SAM2Model:
    config = ModelConfig(
        name="sam2",
        checkpoint_filename="sam2_hiera_large.pt",
        device="cpu",
        extra_params=extra_params,
    )
    device_manager = MagicMock(spec=DeviceManager)
    return SAM2Model(
        model_config=config,
        device_manager=device_manager,
        checkpoint_manager=MagicMock(),
        dependency_checker=DependencyChecker(),
    )


def _fake_checkpoint_info(tmp_path: Path) -> CheckpointInfo:
    checkpoint_path = tmp_path / "sam2_hiera_large.pt"
    checkpoint_path.write_bytes(b"\x00" * 16)
    return CheckpointInfo(
        model_name="sam2", path=checkpoint_path, size_bytes=16, sha256=None
    )


def _cpu_device() -> ResolvedDevice:
    return ResolvedDevice(
        device_type=DeviceType.CPU,
        device_index=-1,
        device_string="cpu",
        fallback_applied=False,
    )


def _image() -> np.ndarray:
    return np.random.randint(0, 255, size=(128, 96, 3), dtype=np.uint8)


class TestSAM2ModelMetadata:
    def test_metadata_fields(self) -> None:
        model = _make_model({})
        metadata = model.metadata
        assert metadata.name == "sam2"
        assert metadata.task == "segmentation"
        assert "sam2" in metadata.tags

    def test_required_dependencies_include_core_libraries(self) -> None:
        model = _make_model({})
        names = {dep.import_name for dep in model.required_dependencies}
        assert {"torch", "sam2", "cv2", "numpy"}.issubset(names)


class TestSAM2ModelLoadValidation:
    def test_missing_model_cfg_raises_model_load_error(self, tmp_path: Path) -> None:
        model = _make_model({"model_cfg": ""})
        with pytest.raises(ModelLoadError, match="model_cfg"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())


class TestSAM2ModelPredict:
    def test_predict_impl_picks_highest_scoring_mask(self) -> None:
        torch = pytest.importorskip("torch")

        model = _make_model({"multimask_output": True})
        fake_predictor = MagicMock()
        fake_predictor.set_image = MagicMock()
        masks = np.stack(
            [
                np.zeros((64, 64), dtype=bool),
                np.ones((64, 64), dtype=bool),
                np.zeros((64, 64), dtype=bool),
            ]
        )
        scores = np.array([0.2, 0.9, 0.5], dtype=np.float32)
        fake_predictor.predict = MagicMock(return_value=(masks, scores, None))

        handle = SAM2Handle(
            predictor=fake_predictor,
            base_model=MagicMock(),
            device_string="cpu",
            enable_fp16_autocast=False,
            enable_cpu_offload=False,
        )
        raw_input = SAM2RawInput(
            image=_image(), prompt_box=(10.0, 10.0, 50.0, 50.0), multimask_output=True
        )

        output = model._predict_impl(handle, raw_input)

        assert isinstance(output, RawSAM2Output)
        assert output.score == pytest.approx(0.9)
        assert output.mask.shape == (64, 64)
        assert np.all(output.mask == 255)  # the argmax (index 1) mask was all-True
        fake_predictor.predict.assert_called_once()

    def test_predict_impl_cpu_offload_moves_model_to_device_and_back(self) -> None:
        torch = pytest.importorskip("torch")

        model = _make_model({})
        fake_predictor = MagicMock()
        masks = np.ones((1, 32, 32), dtype=bool)
        scores = np.array([0.75], dtype=np.float32)
        fake_predictor.predict = MagicMock(return_value=(masks, scores, None))
        fake_base_model = MagicMock()

        handle = SAM2Handle(
            predictor=fake_predictor,
            base_model=fake_base_model,
            device_string="cpu",
            enable_fp16_autocast=False,
            enable_cpu_offload=True,
        )
        raw_input = SAM2RawInput(image=_image(), prompt_box=(0.0, 0.0, 30.0, 30.0))

        model._predict_impl(handle, raw_input)

        fake_base_model.to.assert_any_call("cpu")


class TestSAM2Wrapper:
    def test_preprocess_builds_raw_input_with_box(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(image=_image(), prompt_box=(1.0, 2.0, 3.0, 4.0))
        raw = wrapper.preprocess(domain_input)
        assert raw.prompt_box == (1.0, 2.0, 3.0, 4.0)
        assert raw.image.shape == _image().shape

    def test_preprocess_builds_raw_input_with_points(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(
            image=_image(),
            prompt_points=[(10.0, 20.0)],
            prompt_point_labels=[1],
        )
        raw = wrapper.preprocess(domain_input)
        assert raw.prompt_points == [(10.0, 20.0)]
        assert raw.prompt_point_labels == [1]

    def test_preprocess_rejects_missing_prompt(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(image=_image())
        with pytest.raises(WrapperError, match="prompt_box"):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_points_without_labels(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(image=_image(), prompt_points=[(1.0, 2.0)])
        with pytest.raises(WrapperError, match="prompt_point_labels"):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_mismatched_points_and_labels(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(
            image=_image(),
            prompt_points=[(1.0, 2.0), (3.0, 4.0)],
            prompt_point_labels=[1],
        )
        with pytest.raises(WrapperError, match="same length"):
            wrapper.preprocess(domain_input)

    def test_preprocess_rejects_malformed_image(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        domain_input = SAM2Input(
            image=np.zeros((10, 10), dtype=np.uint8), prompt_box=(0.0, 0.0, 5.0, 5.0)
        )
        with pytest.raises(WrapperError):
            wrapper.preprocess(domain_input)

    def test_postprocess_wraps_raw_output(self) -> None:
        wrapper = SAM2Wrapper(model=MagicMock())
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:5, 2:5] = 255
        raw_output = RawSAM2Output(mask=mask, score=0.87)
        result = wrapper.postprocess(raw_output)
        assert result.score == pytest.approx(0.87)
        assert result.coverage_ratio == pytest.approx(9 / 100)
