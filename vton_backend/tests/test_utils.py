from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from vton_backend.config.settings import ModelConfig, ValidationSettings
from vton_backend.core.exceptions import (
    CheckpointIntegrityError,
    CheckpointNotFoundError,
    FileValidationError,
    ImageValidationError,
    NoGPUAvailableError,
)
from vton_backend.utils.checkpoint_manager import CheckpointManager
from vton_backend.utils.device_manager import DeviceManager
from vton_backend.utils.file_validator import FileValidationRules, FileValidator
from vton_backend.utils.gpu_detector import GPUDetectionResult, GPUDetector
from vton_backend.utils.image_validator import ImageValidator
from vton_backend.utils.path_manager import PathManager


# --------------------------------------------------------------------------
# PathManager
# --------------------------------------------------------------------------
def test_path_manager_ensures_directories(path_manager: PathManager) -> None:
    assert path_manager.checkpoints_dir.exists()
    assert path_manager.logs_dir.exists()
    assert path_manager.outputs_dir.exists()


def test_path_manager_checkpoint_path_for(path_manager: PathManager) -> None:
    result = path_manager.checkpoint_path_for("model.onnx")
    assert result == path_manager.checkpoints_dir / "model.onnx"


def test_path_manager_is_within_base_dir(path_manager: PathManager) -> None:
    inside = path_manager.base_dir / "foo.txt"
    outside = path_manager.base_dir.parent / "outside.txt"
    assert path_manager.is_within_base_dir(inside) is True
    assert path_manager.is_within_base_dir(outside) is False


# --------------------------------------------------------------------------
# FileValidator
# --------------------------------------------------------------------------
def test_file_validator_rejects_disallowed_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "malware.exe"
    bad_file.write_bytes(b"not really malware")
    validator = FileValidator()
    rules = FileValidationRules(
        allowed_extensions=frozenset({".png"}), max_size_bytes=1024
    )

    with pytest.raises(FileValidationError):
        validator.validate(bad_file, rules)


def test_file_validator_rejects_oversized_bytes() -> None:
    validator = FileValidator()
    rules = FileValidationRules(
        allowed_extensions=frozenset({".png"}), max_size_bytes=4
    )

    with pytest.raises(FileValidationError):
        validator.validate_bytes(b"12345", filename="test.png", rules=rules)


def test_file_validator_rejects_empty_bytes() -> None:
    validator = FileValidator()
    rules = FileValidationRules(
        allowed_extensions=frozenset({".png"}), max_size_bytes=1024
    )
    with pytest.raises(FileValidationError):
        validator.validate_bytes(b"", filename="test.png", rules=rules)


# --------------------------------------------------------------------------
# ImageValidator
# --------------------------------------------------------------------------
def _make_png_bytes(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color="red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_validator_accepts_valid_image() -> None:
    settings = ValidationSettings()
    validator = ImageValidator(settings)
    data = _make_png_bytes(256, 256)

    metadata = validator.validate_bytes(data, filename="person.png")

    assert metadata.width == 256
    assert metadata.height == 256
    assert metadata.format == "PNG"


def test_image_validator_rejects_too_small_image() -> None:
    settings = ValidationSettings(min_image_dimension_px=128)
    validator = ImageValidator(settings)
    data = _make_png_bytes(32, 32)

    with pytest.raises(ImageValidationError):
        validator.validate_bytes(data, filename="tiny.png")


def test_image_validator_rejects_corrupted_data() -> None:
    settings = ValidationSettings()
    validator = ImageValidator(settings)

    with pytest.raises(ImageValidationError):
        validator.validate_bytes(b"not an image at all", filename="fake.png")


# --------------------------------------------------------------------------
# CheckpointManager
# --------------------------------------------------------------------------
def test_checkpoint_manager_raises_when_missing_and_no_url(
    checkpoint_manager: CheckpointManager,
) -> None:
    model_config = ModelConfig(
        name="dummy_model",
        checkpoint_filename="dummy.pth",
        checkpoint_url="",
    )
    with pytest.raises(CheckpointNotFoundError):
        checkpoint_manager.resolve(model_config, auto_download=True)


def test_checkpoint_manager_rejects_unrecognized_extension(
    checkpoint_manager: CheckpointManager,
) -> None:
    model_config = ModelConfig(
        name="dummy_model",
        checkpoint_filename="dummy.exe",
        checkpoint_url="",
    )
    with pytest.raises(CheckpointIntegrityError):
        checkpoint_manager.resolve(model_config)


def test_checkpoint_manager_is_available_false_when_missing(
    checkpoint_manager: CheckpointManager,
) -> None:
    model_config = ModelConfig(name="dummy_model", checkpoint_filename="missing.pth")
    assert checkpoint_manager.is_available(model_config) is False


# --------------------------------------------------------------------------
# DeviceManager
# --------------------------------------------------------------------------
class _FakeGPUDetector(GPUDetector):
    def __init__(self, result: GPUDetectionResult) -> None:
        self._result = result

    def detect(self) -> GPUDetectionResult:
        return self._result


def test_device_manager_falls_back_to_cpu_when_no_gpu(settings) -> None:
    no_gpu = GPUDetectionResult(
        cuda_available=False,
        mps_available=False,
        gpu_count=0,
        gpus=(),
        detection_method="fake",
    )
    manager = DeviceManager(settings.device, gpu_detector=_FakeGPUDetector(no_gpu))

    resolved = manager.resolve("cuda")

    assert resolved.device_string == "cpu"
    assert resolved.fallback_applied is True


def test_device_manager_raises_when_fallback_disallowed(settings) -> None:
    from dataclasses import replace

    no_fallback_settings = replace(settings.device, allow_cpu_fallback=False)
    no_gpu = GPUDetectionResult(
        cuda_available=False,
        mps_available=False,
        gpu_count=0,
        gpus=(),
        detection_method="fake",
    )
    manager = DeviceManager(
        no_fallback_settings, gpu_detector=_FakeGPUDetector(no_gpu)
    )

    with pytest.raises(NoGPUAvailableError):
        manager.resolve("cuda")


def test_device_manager_uses_cpu_directly_when_requested(settings) -> None:
    manager = DeviceManager(settings.device)
    resolved = manager.resolve("cpu")
    assert resolved.device_string == "cpu"
    assert resolved.fallback_applied is False
