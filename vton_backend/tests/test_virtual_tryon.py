"""Tests for `garment_processor.GarmentProcessor` and
`virtual_tryon_service.VirtualTryOnService`.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("cv2")

from vton_backend.config.settings import GarmentProcessingSettings
from vton_backend.core.exceptions import (
    GarmentValidationError,
    PipelineStageError,
    ValidationError,
)
from vton_backend.services.garment_processor import (
    GarmentProcessingRequest,
    GarmentProcessor,
)
from vton_backend.services.virtual_tryon_service import (
    VirtualTryOnRequest,
    VirtualTryOnService,
)
from vton_backend.wrappers.birefnet_wrapper import GarmentSegmentationResult
from vton_backend.wrappers.densepose_wrapper import DensePoseResult
from vton_backend.wrappers.dwpose_wrapper import PersonPose, PoseEstimationResult
from vton_backend.wrappers.idm_vton_wrapper import TryOnResult
from vton_backend.wrappers.insightface_wrapper import FaceAnalysisResult, FaceDetection
from vton_backend.wrappers.instantid_wrapper import IdentityPreservedResult
from vton_backend.wrappers.schp_wrapper import HumanParsingResult


# --------------------------------------------------------------------------
# GarmentProcessor
# --------------------------------------------------------------------------
def _garment_image(size: int = 256) -> np.ndarray:
    return np.random.randint(0, 255, size=(size, size, 3), dtype=np.uint8)


def _garment_settings(**overrides) -> GarmentProcessingSettings:
    defaults = dict(
        target_width=128,
        target_height=160,
        mask_threshold=0.5,
        min_mask_coverage_ratio=0.03,
        max_mask_coverage_ratio=0.98,
        min_dimension_px=64,
    )
    defaults.update(overrides)
    return GarmentProcessingSettings(**defaults)


def _seg_result(size: int = 256, coverage: float = 0.4) -> GarmentSegmentationResult:
    mask = np.zeros((size, size), dtype=np.uint8)
    covered = int(size * size * coverage)
    flat = mask.reshape(-1)
    flat[:covered] = 255
    mask = flat.reshape(size, size)
    matte = mask.astype(np.float32) / 255.0
    rgba = np.dstack([_garment_image(size), mask])
    return GarmentSegmentationResult(alpha_matte=matte, garment_mask=mask, rgba_cutout=rgba)


class TestGarmentProcessor:
    def _build_processor(self, *, coverage: float = 0.4, settings=None):
        model_manager = MagicMock()
        wrapper_registry = MagicMock()
        birefnet_wrapper = MagicMock()
        birefnet_wrapper.run.return_value = _seg_result(coverage=coverage)
        wrapper_registry.create.return_value = birefnet_wrapper

        processor = GarmentProcessor(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            settings=settings or _garment_settings(),
        )
        return processor, birefnet_wrapper

    def test_process_happy_path(self) -> None:
        processor, birefnet_wrapper = self._build_processor()
        request = GarmentProcessingRequest(garment_image=_garment_image())

        result = processor.process(request)

        assert result.image.shape == (160, 128, 3)
        assert result.mask.shape == (160, 128)
        assert result.width == 128
        assert result.height == 160
        assert result.garment_category == "upper_body"
        assert 0.0 < result.mask_coverage_ratio < 1.0
        birefnet_wrapper.run.assert_called_once()

    def test_process_rejects_malformed_image(self) -> None:
        processor, _ = self._build_processor()
        request = GarmentProcessingRequest(
            garment_image=np.zeros((10, 10), dtype=np.uint8)
        )
        with pytest.raises(GarmentValidationError):
            processor.process(request)

    def test_process_rejects_undersized_image(self) -> None:
        processor, _ = self._build_processor(
            settings=_garment_settings(min_dimension_px=512)
        )
        request = GarmentProcessingRequest(garment_image=_garment_image())
        with pytest.raises(GarmentValidationError):
            processor.process(request)

    def test_process_rejects_mask_coverage_too_low(self) -> None:
        processor, _ = self._build_processor(coverage=0.001)
        request = GarmentProcessingRequest(garment_image=_garment_image())
        with pytest.raises(GarmentValidationError):
            processor.process(request)

    def test_process_rejects_mask_coverage_too_high(self) -> None:
        processor, _ = self._build_processor(coverage=0.999)
        request = GarmentProcessingRequest(garment_image=_garment_image())
        with pytest.raises(GarmentValidationError):
            processor.process(request)

    def test_for_ip_adapter_returns_normalized_image(self) -> None:
        processor, _ = self._build_processor()
        result = processor.process(GarmentProcessingRequest(garment_image=_garment_image()))
        assert result.for_ip_adapter() is result.image


# --------------------------------------------------------------------------
# VirtualTryOnService
# --------------------------------------------------------------------------
def _face_detection() -> FaceDetection:
    return FaceDetection(
        bbox_xyxy=(10.0, 10.0, 90.0, 110.0),
        score=0.95,
        landmarks_5=[[30.0, 40.0], [70.0, 40.0], [50.0, 60.0], [35.0, 80.0], [65.0, 80.0]],
        embedding=[0.1] * 512,
    )


def _person_pose() -> PersonPose:
    return PersonPose(
        bbox_xyxy=(10.0, 10.0, 90.0, 200.0),
        det_score=0.9,
        body=[[float(i), float(i), 1.0] for i in range(17)],
        feet=[[0.0, 0.0, 0.0]] * 6,
        face=[[0.0, 0.0, 0.0]] * 68,
        left_hand=[[0.0, 0.0, 0.0]] * 21,
        right_hand=[[0.0, 0.0, 0.0]] * 21,
    )


def _parsing_result(size: int = 256) -> HumanParsingResult:
    parsing_map = np.zeros((size, size), dtype=np.int32)
    parsing_map[50:150, 50:200] = 5  # LIPLabel.UPPER_CLOTHES
    upper_mask = np.where(parsing_map == 5, 255, 0).astype(np.uint8)
    lower_mask = np.zeros((size, size), dtype=np.uint8)
    return HumanParsingResult(
        parsing_map=parsing_map, upper_body_mask=upper_mask, lower_body_mask=lower_mask
    )


def _person_seg_result(size: int = 256) -> GarmentSegmentationResult:
    mask = np.full((size, size), 255, dtype=np.uint8)  # whole frame is "person"
    matte = mask.astype(np.float32) / 255.0
    rgba = np.dstack([np.zeros((size, size, 3), dtype=np.uint8), mask])
    return GarmentSegmentationResult(alpha_matte=matte, garment_mask=mask, rgba_cutout=rgba)


class TestVirtualTryOnService:
    def _build_service(self):
        model_manager = MagicMock()
        wrapper_registry = MagicMock()

        insightface_wrapper = MagicMock()
        insightface_wrapper.run.return_value = FaceAnalysisResult(
            faces=[_face_detection()]
        )
        dwpose_wrapper = MagicMock()
        dwpose_wrapper.run.return_value = PoseEstimationResult(
            image_width=256, image_height=256, persons=[_person_pose()]
        )
        instantid_wrapper = MagicMock()
        instantid_wrapper.run.return_value = IdentityPreservedResult(
            image=np.zeros((256, 256, 3), dtype=np.uint8),
            seed_used=42,
            width=256,
            height=256,
        )
        densepose_wrapper = MagicMock()
        densepose_wrapper.run.return_value = DensePoseResult(
            image_height=256, image_width=256, instances=[]
        )
        schp_wrapper = MagicMock()
        schp_wrapper.run.return_value = _parsing_result()
        birefnet_wrapper = MagicMock()
        birefnet_wrapper.run.return_value = _person_seg_result()
        idm_vton_wrapper = MagicMock()
        idm_vton_wrapper.run.return_value = TryOnResult(
            image=np.zeros((256, 256, 3), dtype=np.uint8),
            seed_used=99,
            width=256,
            height=256,
        )

        wrappers = {
            "insightface": insightface_wrapper,
            "dwpose": dwpose_wrapper,
            "instantid": instantid_wrapper,
            "densepose": densepose_wrapper,
            "schp_human_parsing": schp_wrapper,
            "birefnet": birefnet_wrapper,
            "idm_vton": idm_vton_wrapper,
        }
        wrapper_registry.create.side_effect = lambda name, model: wrappers[name]

        garment_processor = MagicMock()
        garment_processor.process.return_value = MagicMock(
            for_ip_adapter=lambda: _garment_image(),
            mask_coverage_ratio=0.4,
        )

        service = VirtualTryOnService(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            garment_processor=garment_processor,
        )
        return service, wrappers, garment_processor

    def test_generate_try_on_happy_path(self) -> None:
        service, wrappers, garment_processor = self._build_service()
        request = VirtualTryOnRequest(
            request_id="req-1",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a red cotton t-shirt",
        )

        result = service.generate_try_on(request)

        assert result.request_id == "req-1"
        assert result.tryon_image.shape == (256, 256, 3)
        assert result.seed_used == 99
        assert result.garment_category == "upper_body"
        assert result.source_face_score == pytest.approx(0.95)
        assert result.source_person_count == 1
        assert set(result.stage_durations_seconds) == {
            "insightface",
            "dwpose",
            "instantid",
            "densepose",
            "schp_human_parsing",
            "birefnet",
            "garment_mask",
            "garment_processing",
            "idm_vton",
        }
        wrappers["idm_vton"].run.assert_called_once()
        garment_processor.process.assert_called_once()

    def test_generate_try_on_raises_when_no_face_detected(self) -> None:
        service, wrappers, _ = self._build_service()
        wrappers["insightface"].run.return_value = FaceAnalysisResult(faces=[])
        request = VirtualTryOnRequest(
            request_id="req-2",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a jacket",
        )
        with pytest.raises(ValidationError):
            service.generate_try_on(request)

    def test_generate_try_on_rejects_invalid_person_image(self) -> None:
        service, _, _ = self._build_service()
        request = VirtualTryOnRequest(
            request_id="req-3",
            person_image=np.zeros((256, 256), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a jacket",
        )
        with pytest.raises(ValidationError):
            service.generate_try_on(request)

    def test_generate_try_on_rejects_empty_description(self) -> None:
        service, _, _ = self._build_service()
        request = VirtualTryOnRequest(
            request_id="req-4",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="   ",
        )
        with pytest.raises(ValidationError):
            service.generate_try_on(request)

    def test_generate_try_on_rejects_unsupported_category(self) -> None:
        service, _, _ = self._build_service()
        request = VirtualTryOnRequest(
            request_id="req-5",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a jacket",
            garment_category="footwear",  # type: ignore[arg-type]
        )
        with pytest.raises(ValidationError):
            service.generate_try_on(request)

    def test_stage_failure_wrapped_in_pipeline_stage_error(self) -> None:
        service, wrappers, _ = self._build_service()
        wrappers["idm_vton"].run.side_effect = RuntimeError("GPU OOM")
        request = VirtualTryOnRequest(
            request_id="req-6",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="a jacket",
        )
        with pytest.raises(PipelineStageError, match="idm_vton"):
            service.generate_try_on(request)

    def test_lower_body_category_uses_lower_body_labels(self) -> None:
        service, wrappers, _ = self._build_service()
        request = VirtualTryOnRequest(
            request_id="req-7",
            person_image=np.zeros((256, 256, 3), dtype=np.uint8),
            garment_image=_garment_image(),
            garment_description="jeans",
            garment_category="lower_body",
        )
        result = service.generate_try_on(request)
        # The fixture parsing result has no lower-body-labeled pixels, so
        # the resulting garment mask should be empty (coverage 0.0).
        assert result.garment_mask_coverage_ratio == 0.0
