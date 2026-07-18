"""Production Pipeline Service: the complete, final end-to-end pipeline.

    User Image
      -> InsightFace -> DWPose -> InstantID -> DensePose -> SCHP ->
         BiRefNet -> IDM-VTON            (VirtualTryOnService, Phase 4)
      -> SAM2 -> Face/Hair/Background restoration
                                          (IdentityRefinementService, Phase 5)
      -> Final Image

This service is a thin composition layer — it contains no segmentation,
diffusion, or compositing logic of its own. It exists so callers (the API
layer, tests) have a single entry point for the full production pipeline
instead of having to know how to wire `VirtualTryOnResult`'s artifacts into
an `IdentityRefinementRequest` themselves. Both underlying services remain
fully usable independently (e.g. for a "raw try-on preview" endpoint that
skips the more expensive SAM2 refinement pass).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vton_backend.services.base_service import BaseService
from vton_backend.services.identity_refinement_service import (
    IdentityRefinementRequest,
    IdentityRefinementService,
)
from vton_backend.services.virtual_tryon_service import (
    VirtualTryOnRequest,
    VirtualTryOnService,
)


@dataclass(slots=True)
class ProductionPipelineResult:
    """Output of `ProductionPipelineService.run`."""

    request_id: str
    final_image: np.ndarray  # (H, W, 3) uint8 RGB — fully refined output
    raw_tryon_image: np.ndarray  # (H, W, 3) uint8 RGB — pre-SAM2, for QA/debugging
    seed_used: int
    garment_category: str
    garment_mask_coverage_ratio: float
    face_mask_coverage_ratio: float
    hair_mask_coverage_ratio: float
    background_mask_coverage_ratio: float
    stage_durations_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "seed_used": self.seed_used,
            "garment_category": self.garment_category,
            "garment_mask_coverage_ratio": self.garment_mask_coverage_ratio,
            "face_mask_coverage_ratio": self.face_mask_coverage_ratio,
            "hair_mask_coverage_ratio": self.hair_mask_coverage_ratio,
            "background_mask_coverage_ratio": self.background_mask_coverage_ratio,
            "stage_durations_seconds": self.stage_durations_seconds,
        }


class ProductionPipelineService(BaseService):
    """Composes `VirtualTryOnService` and `IdentityRefinementService` into
    the complete, final 8-stage production pipeline.
    """

    def __init__(
        self,
        virtual_tryon_service: VirtualTryOnService,
        identity_refinement_service: IdentityRefinementService,
    ) -> None:
        super().__init__()
        self._virtual_tryon_service = virtual_tryon_service
        self._identity_refinement_service = identity_refinement_service

    def run(self, request: VirtualTryOnRequest) -> ProductionPipelineResult:
        """Run the full 8-stage production pipeline for `request`.

        Raises the same exceptions as `VirtualTryOnService.generate_try_on`
        and `IdentityRefinementService.refine` (`ValidationError`,
        `GarmentValidationError`, `PipelineStageError`).
        """
        tryon_result = self._virtual_tryon_service.generate_try_on(request)

        refinement_result = self._identity_refinement_service.refine(
            IdentityRefinementRequest(
                request_id=request.request_id,
                raw_tryon_image=tryon_result.tryon_image,
                reference_image=tryon_result.normalized_person_image,
                person_silhouette_mask=tryon_result.person_silhouette_mask,
                face_bbox_xyxy=tryon_result.face_bbox_xyxy,
            )
        )

        merged_durations: dict[str, float] = {
            f"virtual_tryon.{name}": duration
            for name, duration in tryon_result.stage_durations_seconds.items()
        }
        merged_durations.update(
            {
                f"identity_refinement.{name}": duration
                for name, duration in refinement_result.stage_durations_seconds.items()
            }
        )

        return ProductionPipelineResult(
            request_id=request.request_id,
            final_image=refinement_result.final_image,
            raw_tryon_image=tryon_result.tryon_image,
            seed_used=tryon_result.seed_used,
            garment_category=tryon_result.garment_category,
            garment_mask_coverage_ratio=tryon_result.garment_mask_coverage_ratio,
            face_mask_coverage_ratio=refinement_result.face_mask_coverage_ratio,
            hair_mask_coverage_ratio=refinement_result.hair_mask_coverage_ratio,
            background_mask_coverage_ratio=refinement_result.background_mask_coverage_ratio,
            stage_durations_seconds=merged_durations,
        )
