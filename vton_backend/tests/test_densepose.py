"""Tests for `DensePoseModel` and `DensePoseWrapper`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from vton_backend.config.settings import ModelConfig
from vton_backend.core.constants import DeviceType
from vton_backend.core.exceptions import ModelLoadError, WrapperError
from vton_backend.models.densepose_model import (
    DensePoseModel,
    RawDensePoseInstance,
    RawDensePoseOutput,
)
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager, ResolvedDevice
from vton_backend.wrappers.densepose_wrapper import DensePoseInput, DensePoseWrapper


def _make_model(extra_params: dict) -> DensePoseModel:
    config = ModelConfig(
        name="densepose",
        checkpoint_filename="densepose_r50_fpn.pkl",
        device="cpu",
        extra_params=extra_params,
    )
    device_manager = MagicMock(spec=DeviceManager)
    return DensePoseModel(
        model_config=config,
        device_manager=device_manager,
        checkpoint_manager=MagicMock(),
        dependency_checker=DependencyChecker(),
    )


def _fake_checkpoint_info(tmp_path: Path) -> CheckpointInfo:
    checkpoint_path = tmp_path / "densepose_r50_fpn.pkl"
    checkpoint_path.write_bytes(b"\x00" * 16)
    return CheckpointInfo(
        model_name="densepose", path=checkpoint_path, size_bytes=16, sha256=None
    )


def _cpu_device() -> ResolvedDevice:
    return ResolvedDevice(
        device_type=DeviceType.CPU,
        device_index=-1,
        device_string="cpu",
        fallback_applied=False,
    )


class _FakeTensor:
    """Minimal stand-in for a torch.Tensor, exposing only the subset of the
    API `DensePoseModel._extract_iuv` relies on, so IUV-extraction logic can
    be unit tested without a torch/detectron2 installation.
    """

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def squeeze(self, axis: int) -> "_FakeTensor":
        return _FakeTensor(np.squeeze(self._array, axis=axis))

    def to(self, device: str) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class TestDensePoseModelMetadata:
    def test_metadata_fields(self) -> None:
        model = _make_model({})
        metadata = model.metadata
        assert metadata.name == "densepose"
        assert metadata.task == "dense_pose_estimation"
        assert "iuv" in metadata.tags

    def test_required_dependencies_include_core_libraries(self) -> None:
        model = _make_model({})
        names = {dep.import_name for dep in model.required_dependencies}
        assert {"torch", "detectron2", "densepose", "cv2"}.issubset(names)


class TestDensePoseModelLoadValidation:
    def test_missing_config_yaml_path_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model({})
        with pytest.raises(ModelLoadError, match="config_yaml_path"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())

    def test_nonexistent_config_yaml_path_raises_model_load_error(
        self, tmp_path: Path
    ) -> None:
        model = _make_model(
            {"config_yaml_path": str(tmp_path / "does_not_exist.yaml")}
        )
        with pytest.raises(ModelLoadError, match="not found"):
            model._load_impl(_fake_checkpoint_info(tmp_path), _cpu_device())


class TestExtractIUV:
    def test_extract_iuv_returns_expected_shapes(self) -> None:
        model = _make_model({})
        labels_array = np.random.randint(0, 25, size=(1, 40, 30), dtype=np.int64)
        uv_array = np.random.rand(2, 40, 30).astype(np.float32)

        chart_result = MagicMock()
        chart_result.labels = _FakeTensor(labels_array)
        chart_result.uv = _FakeTensor(uv_array)

        densepose_outputs = [chart_result]
        labels, uv = model._extract_iuv(densepose_outputs, 0)

        assert labels.shape == (40, 30)
        assert labels.dtype == np.uint8
        assert uv.shape == (2, 40, 30)
        assert uv.dtype == np.float32


class TestDensePoseWrapper:
    def test_preprocess_converts_rgb_to_bgr(self) -> None:
        wrapper = DensePoseWrapper(model=MagicMock())
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        image[:, :, 0] = 255  # pure red in RGB

        raw = wrapper.preprocess(DensePoseInput(image=image, color_format="RGB"))
        assert raw[0, 0, 2] == 255  # red channel now at BGR index 2
        assert raw[0, 0, 0] == 0

    def test_preprocess_rejects_wrong_shape(self) -> None:
        wrapper = DensePoseWrapper(model=MagicMock())
        with pytest.raises(WrapperError):
            wrapper.preprocess(
                DensePoseInput(image=np.zeros((10, 10), dtype=np.uint8))
            )

    def test_postprocess_builds_domain_result(self) -> None:
        wrapper = DensePoseWrapper(model=MagicMock())
        instance = RawDensePoseInstance(
            bbox_xyxy=np.array([5.0, 5.0, 25.0, 45.0], dtype=np.float32),
            score=0.91,
            labels=np.ones((40, 20), dtype=np.uint8) * 3,
            uv=np.random.rand(2, 40, 20).astype(np.float32),
        )
        raw_output = RawDensePoseOutput(
            image_height=100, image_width=100, instances=[instance]
        )

        result = wrapper.postprocess(raw_output)

        assert result.instance_count == 1
        assert result.primary_instance is not None
        assert result.primary_instance.score == pytest.approx(0.91)

    def test_full_image_iuv_composites_within_bbox(self) -> None:
        wrapper = DensePoseWrapper(model=MagicMock())
        instance = RawDensePoseInstance(
            bbox_xyxy=np.array([10.0, 10.0, 30.0, 50.0], dtype=np.float32),
            score=0.8,
            labels=np.full((40, 20), 7, dtype=np.uint8),
            uv=np.full((2, 40, 20), 0.5, dtype=np.float32),
        )
        raw_output = RawDensePoseOutput(
            image_height=100, image_width=100, instances=[instance]
        )
        result = wrapper.postprocess(raw_output)

        iuv = result.full_image_iuv()
        assert iuv is not None
        assert iuv.shape == (100, 100, 3)
        assert iuv[20, 20, 0] == 7  # inside the bbox
        assert iuv[0, 0, 0] == 0  # outside the bbox, untouched

    def test_full_image_iuv_returns_none_when_no_instances(self) -> None:
        wrapper = DensePoseWrapper(model=MagicMock())
        raw_output = RawDensePoseOutput(image_height=50, image_width=50, instances=[])
        result = wrapper.postprocess(raw_output)
        assert result.full_image_iuv() is None
