"""Tests for `identity_refinement_service.IdentityRefinementService`."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("cv2")

from vton_backend.config.settings import IdentityRefinementSettings
from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.services.identity_refinement_service import (
    IdentityRefinementRequest,
    IdentityRefinementService,
)
from vton_backend.wrappers.sam2_wrapper import SAM2SegmentationResult

_WIDTH = 200
_HEIGHT = 150
_FACE_BBOX = (80.0, 30.0, 120.0, 70.0)


def _raw_tryon_image() -> np.ndarray:
    # Distinct constant color so composited-vs-untouched regions are easy
    # to tell apart in assertions.
    return np.full((_HEIGHT, _WIDTH, 3), 50, dtype=np.uint8)


def _reference_image() -> np.ndarray:
    return np.full((_HEIGHT, _WIDTH, 3), 200, dtype=np.uint8)


def _person_silhouette_mask() -> np.ndarray:
    mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    mask[10:140, 60:140] = 255  # central vertical "person" region
    return mask


def _box_mask(box: tuple[float, float, float, float]) -> np.ndarray:
    mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    x1, y1, x2, y2 = (int(v) for v in box)
    mask[y1:y2, x1:x2] = 255
    return mask


def _settings(**overrides) -> IdentityRefinementSettings:
    defaults = dict(face_margin_ratio=0.25, hair_margin_ratio=0.6, feather_px=0)
    defaults.update(overrides)
    return IdentityRefinementSettings(**defaults)


class TestIdentityRefinementService:
    def _build_service(self, *, settings=None):
        model_manager = MagicMock()
        wrapper_registry = MagicMock()
        sam2_wrapper = MagicMock()

        def run_side_effect(domain_input):
            box = domain_input.prompt_box
            if box == (0.0, 0.0, float(_WIDTH), float(_HEIGHT)):
                # The "person" full-frame prompt used to derive background.
                mask = _person_silhouette_mask()
                return SAM2SegmentationResult(mask=mask, score=0.99)
            # Face/hair prompts: return a mask exactly matching the (clipped)
            # prompt box, so composited regions are easy to assert on.
            mask = _box_mask(box)
            return SAM2SegmentationResult(mask=mask, score=0.8)

        sam2_wrapper.run.side_effect = run_side_effect
        wrapper_registry.create.return_value = sam2_wrapper

        service = IdentityRefinementService(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            settings=settings or _settings(),
        )
        return service, sam2_wrapper

    def _request(self, **overrides) -> IdentityRefinementRequest:
        defaults = dict(
            request_id="req-1",
            raw_tryon_image=_raw_tryon_image(),
            reference_image=_reference_image(),
            person_silhouette_mask=_person_silhouette_mask(),
            face_bbox_xyxy=_FACE_BBOX,
        )
        defaults.update(overrides)
        return IdentityRefinementRequest(**defaults)

    def test_refine_happy_path_hard_mask(self) -> None:
        service, sam2_wrapper = self._build_service()
        result = service.refine(self._request())

        assert result.request_id == "req-1"
        assert result.final_image.shape == (_HEIGHT, _WIDTH, 3)
        assert 0.0 < result.face_mask_coverage_ratio < 1.0
        assert 0.0 < result.hair_mask_coverage_ratio < 1.0
        assert 0.0 < result.background_mask_coverage_ratio < 1.0
        assert set(result.stage_durations_seconds) == {
            "sam2_face",
            "sam2_hair",
            "sam2_background",
            "composite",
        }
        # SAM2 called 3 times: face box, hair box, full-frame background box.
        assert sam2_wrapper.run.call_count == 3

        # Deep in the face box interior, the reference (identity) pixels
        # should have been restored (feather_px=0 -> hard-edged composite).
        assert tuple(result.final_image[50, 100]) == (200, 200, 200)
        # Inside the person silhouette but outside every face/hair/
        # background mask, the raw try-on pixels remain untouched.
        assert tuple(result.final_image[100, 100]) == (50, 50, 50)

    def test_refine_resizes_when_output_dims_given(self) -> None:
        service, _ = self._build_service()
        request = self._request(output_width=64, output_height=48)
        result = service.refine(request)
        assert result.final_image.shape == (48, 64, 3)

    def test_refine_with_feathering_still_restores_deep_interior(self) -> None:
        service, _ = self._build_service(settings=_settings(feather_px=9))
        result = service.refine(self._request())
        # Feathering only affects pixels near mask edges; deep interior
        # pixels should still end up close to the reference image value.
        assert result.final_image[50, 100].astype(int).sum() > 400  # closer to 200*3

    def test_refine_rejects_mismatched_canvas_sizes(self) -> None:
        service, _ = self._build_service()
        request = self._request(reference_image=np.zeros((10, 10, 3), dtype=np.uint8))
        with pytest.raises(ValidationError):
            service.refine(request)

    def test_refine_rejects_malformed_image(self) -> None:
        service, _ = self._build_service()
        request = self._request(raw_tryon_image=np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8))
        with pytest.raises(ValidationError):
            service.refine(request)

    def test_refine_rejects_malformed_face_bbox(self) -> None:
        service, _ = self._build_service()
        request = self._request(face_bbox_xyxy=(1.0, 2.0, 3.0))  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            service.refine(request)

    def test_stage_failure_wrapped_in_pipeline_stage_error(self) -> None:
        service, sam2_wrapper = self._build_service()
        sam2_wrapper.run.side_effect = RuntimeError("GPU OOM")
        with pytest.raises(PipelineStageError, match="sam2_face"):
            service.refine(self._request())

    def test_derive_prompt_boxes_clips_to_canvas(self) -> None:
        face_box, hair_box = IdentityRefinementService._derive_prompt_boxes(
            (0.0, 0.0, 10.0, 10.0), canvas_width=100, canvas_height=100,
            face_margin_ratio=1.0, hair_margin_ratio=1.0,
        )
        assert all(0.0 <= v <= 100.0 for v in face_box)
        assert all(0.0 <= v <= 100.0 for v in hair_box)
