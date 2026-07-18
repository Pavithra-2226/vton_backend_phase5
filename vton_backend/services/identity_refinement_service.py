"""Identity Refinement Service: SAM2-based final-image compositing.

Pipeline (matches the Phase 5 specification):

    Raw Try-On Image
      -> SAM2                  (promptable segmentation, called three times
                                 with different box prompts — face, hair,
                                 and the inverse of the person silhouette —
                                 mirroring the established precedent of
                                 `GarmentProcessor`/`VirtualTryOnService`
                                 both calling the shared `BiRefNetWrapper`
                                 more than once with different inputs)
      -> Face Refinement         (feathered composite: paste the subject's
                                 own face, from the pre-generation reference
                                 image, back over the SAM2 face mask)
      -> Hair Refinement          (feathered composite: paste the subject's
                                 own hair back over the SAM2 hair mask,
                                 excluding any overlap with the face mask)
      -> Background Restoration   (feathered composite: paste the original
                                 background back wherever SAM2's background
                                 mask agrees with BiRefNet's trusted person
                                 silhouette from `VirtualTryOnService`)
      -> Final High-Resolution Image

This exists because IDM-VTON's diffusion inpainting, while masked to the
garment region, can still introduce small drifts in face/hair/background
pixels at the mask boundary. This service restores those regions from the
already-validated `VirtualTryOnResult.normalized_person_image` (the
InstantID-normalized "ground truth" identity image), using SAM2 for
precise, prompt-driven region masks rather than the coarser masks already
computed upstream (SCHP/BiRefNet), which are shaped by different data
distributions.

This service sits above the orchestrator/wrapper layers (per the layering
documented in `services/base_service.py`): it composes the shared SAM2
model via `ModelManager` + `WrapperRegistry`, exactly like
`VirtualTryOnService` composes its own stages. It does not replace or
modify the orchestrator, `VirtualTryOnService`, or any existing wrapper/
model — see `services/production_pipeline_service.py` for how the two
compose into one end-to-end call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vton_backend.config.settings import IdentityRefinementSettings
from vton_backend.core.exceptions import ValidationError
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.services.base_service import BaseService
from vton_backend.wrappers.registry import WrapperRegistry
from vton_backend.wrappers.sam2_wrapper import SAM2Input, SAM2SegmentationResult

_MIN_FEATHER_KERNEL_PX = 1


@dataclass(slots=True)
class IdentityRefinementRequest:
    """Input to `IdentityRefinementService.refine`.

    All three images/masks must share the same (H, W) canvas — this is
    guaranteed when they come from a single `VirtualTryOnResult`
    (`tryon_image`, `normalized_person_image`, `person_silhouette_mask`),
    which is how `ProductionPipelineService` wires this request.
    """

    request_id: str
    raw_tryon_image: np.ndarray  # (H, W, 3) uint8 RGB — IDM-VTON output
    reference_image: np.ndarray  # (H, W, 3) uint8 RGB — pre-generation identity image
    person_silhouette_mask: np.ndarray  # (H, W) uint8 0/255 — trusted person mask
    face_bbox_xyxy: tuple[float, float, float, float]  # in reference_image's coordinate space
    face_margin_ratio: float | None = None
    hair_margin_ratio: float | None = None
    feather_px: int | None = None
    output_width: int | None = None
    output_height: int | None = None


@dataclass(slots=True)
class IdentityRefinementResult:
    """Output of `IdentityRefinementService.refine`."""

    request_id: str
    final_image: np.ndarray  # (H, W, 3) uint8 RGB
    face_mask_coverage_ratio: float
    hair_mask_coverage_ratio: float
    background_mask_coverage_ratio: float
    face_mask_score: float
    hair_mask_score: float
    background_mask_score: float
    stage_durations_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "face_mask_coverage_ratio": self.face_mask_coverage_ratio,
            "hair_mask_coverage_ratio": self.hair_mask_coverage_ratio,
            "background_mask_coverage_ratio": self.background_mask_coverage_ratio,
            "face_mask_score": self.face_mask_score,
            "hair_mask_score": self.hair_mask_score,
            "background_mask_score": self.background_mask_score,
            "stage_durations_seconds": self.stage_durations_seconds,
        }


class IdentityRefinementService(BaseService):
    """Composites SAM2-segmented face/hair/background regions from a
    reference identity image back onto a raw try-on image.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        wrapper_registry: WrapperRegistry,
        settings: IdentityRefinementSettings,
    ) -> None:
        super().__init__()
        self._model_manager = model_manager
        self._wrapper_registry = wrapper_registry
        self._settings = settings

    def refine(self, request: IdentityRefinementRequest) -> IdentityRefinementResult:
        """Run SAM2-based face/hair/background refinement for `request`.

        Raises:
            ValidationError: if the input images/mask are malformed or
                don't share a common canvas size.
            PipelineStageError: if any underlying SAM2 call fails.
        """
        self._validate_request(request)
        durations: dict[str, float] = {}

        face_margin_ratio = (
            request.face_margin_ratio
            if request.face_margin_ratio is not None
            else self._settings.face_margin_ratio
        )
        hair_margin_ratio = (
            request.hair_margin_ratio
            if request.hair_margin_ratio is not None
            else self._settings.hair_margin_ratio
        )
        feather_px = (
            request.feather_px
            if request.feather_px is not None
            else self._settings.feather_px
        )
        height, width = request.raw_tryon_image.shape[:2]

        face_box, hair_box = self._derive_prompt_boxes(
            request.face_bbox_xyxy, width, height, face_margin_ratio, hair_margin_ratio
        )

        face_result = self.run_stage(
            "sam2_face",
            durations,
            lambda: self._run_sam2(request.raw_tryon_image, prompt_box=face_box),
        )
        hair_result = self.run_stage(
            "sam2_hair",
            durations,
            lambda: self._run_sam2(request.raw_tryon_image, prompt_box=hair_box),
        )
        background_result = self.run_stage(
            "sam2_background",
            durations,
            lambda: self._run_sam2_background(
                request.raw_tryon_image, request.person_silhouette_mask, width, height
            ),
        )

        final_image = self.run_stage(
            "composite",
            durations,
            lambda: self._composite(
                request,
                face_result.mask,
                hair_result.mask,
                background_result,
                feather_px,
            ),
        )

        if request.output_width and request.output_height:
            final_image = self.run_stage(
                "resize",
                durations,
                lambda: self._resize(
                    final_image, request.output_width, request.output_height
                ),
            )

        return IdentityRefinementResult(
            request_id=request.request_id,
            final_image=final_image,
            face_mask_coverage_ratio=face_result.coverage_ratio,
            hair_mask_coverage_ratio=hair_result.coverage_ratio,
            background_mask_coverage_ratio=(
                float(np.count_nonzero(background_result)) / background_result.size
            ),
            face_mask_score=face_result.score,
            hair_mask_score=hair_result.score,
            background_mask_score=1.0,  # derived mask, not a direct SAM2 score
            stage_durations_seconds=durations,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_request(request: IdentityRefinementRequest) -> None:
        for field_name, image in (
            ("raw_tryon_image", request.raw_tryon_image),
            ("reference_image", request.reference_image),
        ):
            if (
                not isinstance(image, np.ndarray)
                or image.ndim != 3
                or image.shape[2] != 3
            ):
                raise ValidationError(
                    f"IdentityRefinementRequest.{field_name} must be an "
                    f"(H, W, 3) np.ndarray",
                    details={"request_id": request.request_id},
                )
        if (
            not isinstance(request.person_silhouette_mask, np.ndarray)
            or request.person_silhouette_mask.ndim != 2
        ):
            raise ValidationError(
                "IdentityRefinementRequest.person_silhouette_mask must be "
                "an (H, W) np.ndarray",
                details={"request_id": request.request_id},
            )
        shapes = {
            request.raw_tryon_image.shape[:2],
            request.reference_image.shape[:2],
            request.person_silhouette_mask.shape[:2],
        }
        if len(shapes) != 1:
            raise ValidationError(
                "IdentityRefinementRequest.raw_tryon_image, reference_image, "
                "and person_silhouette_mask must share the same (H, W) canvas",
                details={"request_id": request.request_id, "shapes": list(shapes)},
            )
        if len(request.face_bbox_xyxy) != 4:
            raise ValidationError(
                "IdentityRefinementRequest.face_bbox_xyxy must have exactly "
                "4 coordinates (x1, y1, x2, y2)",
                details={"request_id": request.request_id},
            )

    # ------------------------------------------------------------------
    # Prompt-box derivation
    # ------------------------------------------------------------------
    @staticmethod
    def _derive_prompt_boxes(
        face_bbox_xyxy: tuple[float, float, float, float],
        canvas_width: int,
        canvas_height: int,
        face_margin_ratio: float,
        hair_margin_ratio: float,
    ) -> tuple[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ]:
        """Expand the InsightFace face bounding box into a slightly
        generous SAM2 face prompt, and derive a heuristic hair-region
        prompt box above and around it. Both are clipped to the canvas.
        """
        x1, y1, x2, y2 = face_bbox_xyxy
        face_w = max(1.0, x2 - x1)
        face_h = max(1.0, y2 - y1)

        face_box = (
            max(0.0, x1 - face_w * face_margin_ratio),
            max(0.0, y1 - face_h * face_margin_ratio),
            min(float(canvas_width), x2 + face_w * face_margin_ratio),
            min(float(canvas_height), y2 + face_h * face_margin_ratio),
        )

        # Heuristic hair region: a box spanning somewhat wider than the
        # face, extending upward from the top of the face by
        # `hair_margin_ratio` of the face height, down to the mid-face line
        # (hair typically frames the sides/top of the face, not the lower
        # half). Documented as a heuristic since no dedicated hair detector
        # is used — SAM2's own segmentation refines the exact boundary
        # within this generous prompt box.
        hair_side_margin = face_w * 0.5
        hair_box = (
            max(0.0, x1 - hair_side_margin),
            max(0.0, y1 - face_h * hair_margin_ratio),
            min(float(canvas_width), x2 + hair_side_margin),
            min(float(canvas_height), y1 + face_h * 0.5),
        )
        return face_box, hair_box

    # ------------------------------------------------------------------
    # SAM2 calls
    # ------------------------------------------------------------------
    def _run_sam2(
        self, image: np.ndarray, *, prompt_box: tuple[float, float, float, float]
    ) -> SAM2SegmentationResult:
        model = self._model_manager.get("sam2")
        wrapper = self._wrapper_registry.create("sam2", model)
        return wrapper.run(
            SAM2Input(image=image, color_format="RGB", prompt_box=prompt_box)
        )

    def _run_sam2_background(
        self,
        image: np.ndarray,
        person_silhouette_mask: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Derive the background mask by asking SAM2 to segment the person
        (a full-frame box prompt) and intersecting SAM2's *inverse* with
        the already-trusted BiRefNet person silhouette from
        `VirtualTryOnService` — belt-and-suspenders masking, so background
        restoration only ever touches pixels both models agree are
        background, never risking garment/skin pixels.
        """
        import cv2

        model = self._model_manager.get("sam2")
        wrapper = self._wrapper_registry.create("sam2", model)
        person_result = wrapper.run(
            SAM2Input(
                image=image,
                color_format="RGB",
                prompt_box=(0.0, 0.0, float(width), float(height)),
            )
        )
        sam2_background_mask = cv2.bitwise_not(person_result.mask)
        trusted_background_mask = cv2.bitwise_not(person_silhouette_mask)
        return cv2.bitwise_and(sam2_background_mask, trusted_background_mask)

    # ------------------------------------------------------------------
    # Compositing
    # ------------------------------------------------------------------
    def _composite(
        self,
        request: IdentityRefinementRequest,
        face_mask: np.ndarray,
        hair_mask: np.ndarray,
        background_mask: np.ndarray,
        feather_px: int,
    ) -> np.ndarray:
        import cv2

        # Hair restoration should never override the face restoration.
        hair_only_mask = cv2.bitwise_and(hair_mask, cv2.bitwise_not(face_mask))

        final_image = request.raw_tryon_image.copy()
        # Order matters: background first, then hair, then face — face is
        # composited last so it's never partially overwritten by the
        # feathered edge of the hair or background regions.
        final_image = self._feathered_composite(
            final_image, request.reference_image, background_mask, feather_px
        )
        final_image = self._feathered_composite(
            final_image, request.reference_image, hair_only_mask, feather_px
        )
        final_image = self._feathered_composite(
            final_image, request.reference_image, face_mask, feather_px
        )
        return final_image

    @staticmethod
    def _feathered_composite(
        base: np.ndarray, overlay: np.ndarray, mask: np.ndarray, feather_px: int
    ) -> np.ndarray:
        """Alpha-blend `overlay` onto `base` wherever `mask` is set, with a
        Gaussian-blurred soft edge so the restored region doesn't leave a
        hard seam.
        """
        import cv2

        if not np.any(mask):
            return base

        kernel_size = max(_MIN_FEATHER_KERNEL_PX, feather_px)
        if kernel_size % 2 == 0:
            kernel_size += 1

        if feather_px > 0:
            soft_mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
        else:
            soft_mask = mask

        alpha = (soft_mask.astype(np.float32) / 255.0)[..., None]
        blended = base.astype(np.float32) * (1.0 - alpha) + overlay.astype(
            np.float32
        ) * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------
    @staticmethod
    def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
        import cv2

        if image.shape[1] == width and image.shape[0] == height:
            return image
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
