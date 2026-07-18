"""End-to-end tests for `production_pipeline_service.ProductionPipelineService`,
which composes `VirtualTryOnService` (Phase 4: User Image -> ... ->
IDM-VTON) and `IdentityRefinementService` (Phase 5: SAM2 -> Final Image)
into the complete production pipeline described by the Phase 5
specification.

Unlike `test_virtual_tryon.py`/`test_identity_refinement.py` (which unit
test each service against mocked wrappers) and `test_final_pipeline.py`
(which verifies DI/registry wiring), this file verifies the *data contract*
between the two services — that `VirtualTryOnResult`'s Phase 5 fields
(`normalized_person_image`, `person_silhouette_mask`, `face_bbox_xyxy`) are
threaded correctly into `IdentityRefinementRequest` — using two levels of
fake: a fully mocked pair of services (fast, isolates the composition
logic) and a lightly-mocked pair built from each service's own real
implementation with only their wrapper calls faked (proves the seam holds
even when both services do their real internal work).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("cv2")

from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.services.identity_refinement_service import (
    IdentityRefinementResult,
    IdentityRefinementService,
)
from vton_backend.services.production_pipeline_service import (
    ProductionPipelineResult,
    ProductionPipelineService,
)
from vton_backend.services.virtual_tryon_service import (
    VirtualTryOnRequest,
    VirtualTryOnResult,
    VirtualTryOnService,
)

_WIDTH = 256
_HEIGHT = 256


def _tryon_result() -> VirtualTryOnResult:
    return VirtualTryOnResult(
        request_id="e2e-1",
        tryon_image=np.full((_HEIGHT, _WIDTH, 3), 10, dtype=np.uint8),
        seed_used=42,
        garment_category="upper_body",
        garment_mask_coverage_ratio=0.35,
        source_face_score=0.97,
        source_person_count=1,
        densepose_instance_count=1,
        densepose_iuv=None,
        normalized_person_image=np.full((_HEIGHT, _WIDTH, 3), 20, dtype=np.uint8),
        person_silhouette_mask=np.full((_HEIGHT, _WIDTH), 255, dtype=np.uint8),
        face_bbox_xyxy=(90.0, 40.0, 160.0, 110.0),
        stage_durations_seconds={"insightface": 0.01, "idm_vton": 1.2},
    )


def _refinement_result() -> IdentityRefinementResult:
    return IdentityRefinementResult(
        request_id="e2e-1",
        final_image=np.full((_HEIGHT, _WIDTH, 3), 30, dtype=np.uint8),
        face_mask_coverage_ratio=0.05,
        hair_mask_coverage_ratio=0.08,
        background_mask_coverage_ratio=0.4,
        face_mask_score=0.9,
        hair_mask_score=0.8,
        background_mask_score=1.0,
        stage_durations_seconds={"sam2_face": 0.3, "composite": 0.02},
    )


def _tryon_request() -> VirtualTryOnRequest:
    return VirtualTryOnRequest(
        request_id="e2e-1",
        person_image=np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8),
        garment_image=np.zeros((128, 128, 3), dtype=np.uint8),
        garment_description="a green summer dress",
    )


class TestProductionPipelineServiceMockedSubServices:
    def _build(self):
        virtual_tryon_service = MagicMock(spec=VirtualTryOnService)
        virtual_tryon_service.generate_try_on.return_value = _tryon_result()
        identity_refinement_service = MagicMock(spec=IdentityRefinementService)
        identity_refinement_service.refine.return_value = _refinement_result()

        service = ProductionPipelineService(
            virtual_tryon_service=virtual_tryon_service,
            identity_refinement_service=identity_refinement_service,
        )
        return service, virtual_tryon_service, identity_refinement_service

    def test_run_threads_virtual_tryon_artifacts_into_refinement_request(self) -> None:
        service, virtual_tryon_service, identity_refinement_service = self._build()

        result = service.run(_tryon_request())

        identity_refinement_service.refine.assert_called_once()
        refinement_request = identity_refinement_service.refine.call_args.args[0]
        tryon_result = _tryon_result()
        assert refinement_request.request_id == "e2e-1"
        np.testing.assert_array_equal(
            refinement_request.raw_tryon_image, tryon_result.tryon_image
        )
        np.testing.assert_array_equal(
            refinement_request.reference_image, tryon_result.normalized_person_image
        )
        np.testing.assert_array_equal(
            refinement_request.person_silhouette_mask,
            tryon_result.person_silhouette_mask,
        )
        assert refinement_request.face_bbox_xyxy == tryon_result.face_bbox_xyxy

        assert isinstance(result, ProductionPipelineResult)
        np.testing.assert_array_equal(result.final_image, _refinement_result().final_image)
        np.testing.assert_array_equal(result.raw_tryon_image, tryon_result.tryon_image)
        assert result.seed_used == 42
        assert result.garment_category == "upper_body"
        assert result.face_mask_coverage_ratio == pytest.approx(0.05)
        assert result.hair_mask_coverage_ratio == pytest.approx(0.08)
        assert result.background_mask_coverage_ratio == pytest.approx(0.4)

    def test_run_merges_and_namespaces_stage_durations(self) -> None:
        service, _, _ = self._build()
        result = service.run(_tryon_request())
        assert result.stage_durations_seconds == {
            "virtual_tryon.insightface": 0.01,
            "virtual_tryon.idm_vton": 1.2,
            "identity_refinement.sam2_face": 0.3,
            "identity_refinement.composite": 0.02,
        }

    def test_virtual_tryon_failure_short_circuits_before_refinement(self) -> None:
        service, virtual_tryon_service, identity_refinement_service = self._build()
        virtual_tryon_service.generate_try_on.side_effect = ValidationError(
            "no face detected"
        )

        with pytest.raises(ValidationError):
            service.run(_tryon_request())

        identity_refinement_service.refine.assert_not_called()

    def test_refinement_failure_propagates(self) -> None:
        service, _, identity_refinement_service = self._build()
        identity_refinement_service.refine.side_effect = PipelineStageError(
            "sam2 stage failed"
        )

        with pytest.raises(PipelineStageError):
            service.run(_tryon_request())

    def test_to_dict_excludes_large_arrays(self) -> None:
        service, _, _ = self._build()
        result = service.run(_tryon_request())
        result_dict = result.to_dict()
        assert "final_image" not in result_dict
        assert "raw_tryon_image" not in result_dict
        assert result_dict["seed_used"] == 42


class TestFullyComposedRealServices:
    """Builds real `VirtualTryOnService` + `IdentityRefinementService`
    instances (as `api.dependencies.build_container()` would), faking only
    the shared `wrapper_registry.create()` call so no actual model
    inference/checkpoints are involved — proving the full 8-stage data
    contract holds end-to-end, not just through the mocked-service test
    above.
    """

    def test_full_pipeline_produces_a_final_image(self) -> None:
        import cv2  # noqa: F401  (already skipped at module import if absent)

        from vton_backend.wrappers.birefnet_wrapper import GarmentSegmentationResult
        from vton_backend.wrappers.densepose_wrapper import DensePoseResult
        from vton_backend.wrappers.dwpose_wrapper import PersonPose, PoseEstimationResult
        from vton_backend.wrappers.idm_vton_wrapper import TryOnResult
        from vton_backend.wrappers.insightface_wrapper import (
            FaceAnalysisResult,
            FaceDetection,
        )
        from vton_backend.wrappers.instantid_wrapper import IdentityPreservedResult
        from vton_backend.wrappers.sam2_wrapper import SAM2SegmentationResult
        from vton_backend.wrappers.schp_wrapper import HumanParsingResult

        size = 256
        face = FaceDetection(
            bbox_xyxy=(90.0, 40.0, 160.0, 110.0),
            score=0.95,
            landmarks_5=[[110, 60], [140, 60], [125, 80], [115, 95], [135, 95]],
            embedding=[0.1] * 512,
        )
        person_pose = PersonPose(
            bbox_xyxy=(10.0, 10.0, 240.0, 250.0),
            det_score=0.9,
            body=[[float(i), float(i), 1.0] for i in range(17)],
            feet=[[0.0, 0.0, 0.0]] * 6,
            face=[[0.0, 0.0, 0.0]] * 68,
            left_hand=[[0.0, 0.0, 0.0]] * 21,
            right_hand=[[0.0, 0.0, 0.0]] * 21,
        )
        parsing_map = np.zeros((size, size), dtype=np.int32)
        parsing_map[120:220, 60:200] = 5
        upper_mask = np.where(parsing_map == 5, 255, 0).astype(np.uint8)

        wrappers = {
            "insightface": MagicMock(
                run=MagicMock(return_value=FaceAnalysisResult(faces=[face]))
            ),
            "dwpose": MagicMock(
                run=MagicMock(
                    return_value=PoseEstimationResult(
                        image_width=size, image_height=size, persons=[person_pose]
                    )
                )
            ),
            "instantid": MagicMock(
                run=MagicMock(
                    return_value=IdentityPreservedResult(
                        image=np.full((size, size, 3), 20, dtype=np.uint8),
                        seed_used=7,
                        width=size,
                        height=size,
                    )
                )
            ),
            "densepose": MagicMock(
                run=MagicMock(
                    return_value=DensePoseResult(
                        image_height=size, image_width=size, instances=[]
                    )
                )
            ),
            "schp_human_parsing": MagicMock(
                run=MagicMock(
                    return_value=HumanParsingResult(
                        parsing_map=parsing_map,
                        upper_body_mask=upper_mask,
                        lower_body_mask=np.zeros((size, size), dtype=np.uint8),
                    )
                )
            ),
            "birefnet": MagicMock(
                run=MagicMock(
                    return_value=GarmentSegmentationResult(
                        alpha_matte=np.ones((size, size), dtype=np.float32),
                        garment_mask=np.full((size, size), 255, dtype=np.uint8),
                        rgba_cutout=np.dstack(
                            [
                                np.zeros((size, size, 3), dtype=np.uint8),
                                np.full((size, size), 255, dtype=np.uint8),
                            ]
                        ),
                    )
                )
            ),
            "idm_vton": MagicMock(
                run=MagicMock(
                    return_value=TryOnResult(
                        image=np.full((size, size, 3), 10, dtype=np.uint8),
                        seed_used=42,
                        width=size,
                        height=size,
                    )
                )
            ),
            "sam2": MagicMock(
                run=MagicMock(
                    return_value=SAM2SegmentationResult(
                        mask=np.full((size, size), 255, dtype=np.uint8), score=0.9
                    )
                )
            ),
        }

        model_manager = MagicMock()
        wrapper_registry = MagicMock()
        wrapper_registry.create.side_effect = lambda name, model: wrappers[name]

        garment_processor = MagicMock()
        garment_processor.process.return_value = MagicMock(
            for_ip_adapter=lambda: np.zeros((size, size, 3), dtype=np.uint8),
            mask_coverage_ratio=0.4,
        )

        virtual_tryon_service = VirtualTryOnService(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            garment_processor=garment_processor,
        )
        identity_refinement_service = IdentityRefinementService(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            settings=__import__(
                "vton_backend.config.settings", fromlist=["IdentityRefinementSettings"]
            ).IdentityRefinementSettings(feather_px=0),
        )
        production_pipeline_service = ProductionPipelineService(
            virtual_tryon_service=virtual_tryon_service,
            identity_refinement_service=identity_refinement_service,
        )

        request = VirtualTryOnRequest(
            request_id="e2e-full-1",
            person_image=np.zeros((size, size, 3), dtype=np.uint8),
            garment_image=np.zeros((128, 128, 3), dtype=np.uint8),
            garment_description="a blue denim jacket",
        )

        result = production_pipeline_service.run(request)

        assert result.request_id == "e2e-full-1"
        assert result.final_image.shape == (size, size, 3)
        assert result.seed_used == 42
        assert wrappers["idm_vton"].run.call_count == 1
        assert wrappers["sam2"].run.call_count == 3  # face, hair, background
        assert any(
            name.startswith("virtual_tryon.") for name in result.stage_durations_seconds
        )
        assert any(
            name.startswith("identity_refinement.")
            for name in result.stage_durations_seconds
        )
