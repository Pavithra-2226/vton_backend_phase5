"""Virtual Try-On Service: end-to-end diffusion-based garment fitting.

Pipeline (matches the Phase 4 specification):

    User Image
      -> InsightFace          (face detection + embedding)
      -> DWPose                (whole-body pose sanity-check / subject
                                 localization)
      -> InstantID              (identity-preserving SDXL regeneration —
                                 normalizes the source photo to a clean,
                                 studio-quality base image at the pipeline's
                                 working resolution, preserving the
                                 subject's own pose/orientation)
      -> DensePose              (dense surface (IUV) map of the normalized
                                 person — recorded for QA/consumption by
                                 later stages, e.g. SAM2 mask refinement)
      -> SCHP                   (human parsing -> garment-region mask for
                                 the requested garment_category)
      -> BiRefNet                (person foreground/background
                                 segmentation -> used to clip the garment
                                 region mask to the subject's own
                                 silhouette, preventing stray inpainting
                                 outside the body)
      -> IDM-VTON               (diffusion-based garment synthesis, fed the
                                 normalized person image, the clipped
                                 garment-region mask, and a processed
                                 garment reference from
                                 `garment_processor.GarmentProcessor`)
      -> Raw Try-On Image

This service sits above the orchestrator/wrapper/model layers (per the
layering documented in `services/base_service.py`): it composes several
independently loaded models via `ModelManager` + `WrapperRegistry`, plus
the `GarmentProcessor` service, adding virtual-try-on-specific branching
logic (garment-category mask selection, silhouette clipping) that a single
linear `PipelineOrchestrator` stage list doesn't express. It does not
replace or modify the orchestrator, `PoseTransferService`, or any existing
wrapper/model — the same underlying components remain usable independently
by other services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.core.logger import get_logger
from vton_backend.models.schp_model import LOWER_BODY_LABELS, UPPER_BODY_LABELS
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.services.base_service import BaseService
from vton_backend.services.garment_processor import (
    GarmentProcessingRequest,
    GarmentProcessor,
    ProcessedGarment,
)
from vton_backend.utils.common import Timer
from vton_backend.wrappers.birefnet_wrapper import (
    GarmentSegmentationInput,
    GarmentSegmentationResult,
)
from vton_backend.wrappers.densepose_wrapper import DensePoseInput, DensePoseResult
from vton_backend.wrappers.dwpose_wrapper import PoseEstimationInput, PoseEstimationResult
from vton_backend.wrappers.idm_vton_wrapper import IDMVTONInput, TryOnResult
from vton_backend.wrappers.insightface_wrapper import FaceAnalysisInput, FaceAnalysisResult
from vton_backend.wrappers.instantid_wrapper import IdentityPreservedResult, InstantIDInput
from vton_backend.wrappers.registry import WrapperRegistry
from vton_backend.wrappers.schp_wrapper import HumanParsingInput, HumanParsingResult

logger = get_logger(__name__)

_DEFAULT_NORMALIZATION_PROMPT = (
    "a person, high quality, photorealistic, detailed, studio lighting"
)
_DEFAULT_NORMALIZATION_NEGATIVE_PROMPT = (
    "blurry, distorted, deformed, extra limbs, low quality, watermark"
)
_DEFAULT_GARMENT_NEGATIVE_PROMPT = (
    "blurry, distorted, wrinkled, low quality, artifacts, mismatched colors"
)
_GARMENT_CATEGORY_LABELS: dict[str, frozenset[int]] = {
    "upper_body": UPPER_BODY_LABELS,
    "lower_body": LOWER_BODY_LABELS,
    "dresses": frozenset(UPPER_BODY_LABELS | LOWER_BODY_LABELS),
}


@dataclass(slots=True)
class VirtualTryOnRequest:
    """Input to `VirtualTryOnService.generate_try_on`."""

    request_id: str
    person_image: np.ndarray
    garment_image: np.ndarray
    garment_description: str
    person_color_format: Literal["RGB", "BGR"] = "RGB"
    garment_color_format: Literal["RGB", "BGR"] = "RGB"
    garment_category: Literal["upper_body", "lower_body", "dresses"] = "upper_body"
    normalization_prompt: str = _DEFAULT_NORMALIZATION_PROMPT
    normalization_negative_prompt: str = _DEFAULT_NORMALIZATION_NEGATIVE_PROMPT
    garment_negative_prompt: str = _DEFAULT_GARMENT_NEGATIVE_PROMPT
    output_width: int = 768
    output_height: int = 1024
    mask_dilation_px: int = 15
    generation_options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VirtualTryOnResult:
    """Output of `VirtualTryOnService.generate_try_on`."""

    request_id: str
    tryon_image: np.ndarray  # (H, W, 3) uint8, RGB — the raw try-on image
    seed_used: int
    garment_category: str
    garment_mask_coverage_ratio: float
    source_face_score: float
    source_person_count: int
    densepose_instance_count: int
    densepose_iuv: np.ndarray | None
    # Phase 5: exposed for `identity_refinement_service.IdentityRefinementService`
    # (and `production_pipeline_service.ProductionPipelineService`), which
    # composites SAM2-segmented face/hair/background regions from these
    # artifacts back onto `tryon_image`. Not needed if you only want the
    # raw try-on image.
    normalized_person_image: np.ndarray  # (H, W, 3) uint8 RGB — InstantID output
    person_silhouette_mask: np.ndarray  # (H, W) uint8 0/255 — BiRefNet person mask
    face_bbox_xyxy: tuple[float, float, float, float]  # in normalized_person_image's coordinate space
    stage_durations_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "seed_used": self.seed_used,
            "garment_category": self.garment_category,
            "garment_mask_coverage_ratio": self.garment_mask_coverage_ratio,
            "source_face_score": self.source_face_score,
            "source_person_count": self.source_person_count,
            "densepose_instance_count": self.densepose_instance_count,
            "face_bbox_xyxy": self.face_bbox_xyxy,
            "stage_durations_seconds": self.stage_durations_seconds,
        }


class VirtualTryOnService(BaseService):
    """Coordinates InsightFace, DWPose, InstantID, DensePose, SCHP,
    BiRefNet, `GarmentProcessor`, and IDM-VTON into the end-to-end virtual
    try-on pipeline.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        wrapper_registry: WrapperRegistry,
        garment_processor: GarmentProcessor,
    ) -> None:
        super().__init__()
        self._model_manager = model_manager
        self._wrapper_registry = wrapper_registry
        self._garment_processor = garment_processor

    def generate_try_on(self, request: VirtualTryOnRequest) -> VirtualTryOnResult:
        """Run the full virtual try-on pipeline for `request`.

        Raises:
            ValidationError: if either input image is malformed or no face
                is detected in the person image.
            GarmentValidationError: if the garment image fails segmentation
                quality validation.
            PipelineStageError: if any underlying model stage fails.
        """
        self._validate_request(request)
        durations: dict[str, float] = {}

        face_result = self._run_stage(
            "insightface", durations, lambda: self._run_insightface(request)
        )
        primary_face = face_result.primary_face
        if primary_face is None:
            raise ValidationError(
                "No face detected in the provided person image; virtual "
                "try-on requires a visible face for identity preservation",
                details={"request_id": request.request_id},
            )

        pose_result = self._run_stage(
            "dwpose", durations, lambda: self._run_dwpose(request)
        )
        if pose_result.person_count == 0:
            self.logger.warning(
                "DWPose detected no person bodies for request '{}'; "
                "proceeding on face detection alone.",
                request.request_id,
            )

        identity_result = self._run_stage(
            "instantid",
            durations,
            lambda: self._run_instantid(request, primary_face),
        )
        normalized_image = identity_result.image

        densepose_result = self._run_stage(
            "densepose",
            durations,
            lambda: self._run_densepose(normalized_image),
        )

        parsing_result = self._run_stage(
            "schp_human_parsing",
            durations,
            lambda: self._run_schp(normalized_image),
        )

        person_seg_result = self._run_stage(
            "birefnet",
            durations,
            lambda: self._run_birefnet_person(normalized_image),
        )

        garment_mask, mask_coverage_ratio = self._run_stage(
            "garment_mask",
            durations,
            lambda: self._build_garment_mask(
                request, parsing_result, person_seg_result
            ),
        )

        processed_garment = self._run_stage(
            "garment_processing",
            durations,
            lambda: self._process_garment(request),
        )

        tryon_result = self._run_stage(
            "idm_vton",
            durations,
            lambda: self._run_idm_vton(
                request, normalized_image, garment_mask, processed_garment
            ),
        )

        return VirtualTryOnResult(
            request_id=request.request_id,
            tryon_image=tryon_result.image,
            seed_used=tryon_result.seed_used,
            garment_category=request.garment_category,
            garment_mask_coverage_ratio=mask_coverage_ratio,
            source_face_score=primary_face.score,
            source_person_count=pose_result.person_count,
            densepose_instance_count=densepose_result.instance_count,
            densepose_iuv=densepose_result.full_image_iuv(),
            normalized_person_image=normalized_image,
            person_silhouette_mask=person_seg_result.garment_mask,
            face_bbox_xyxy=tuple(primary_face.bbox_xyxy),
            stage_durations_seconds=durations,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_request(request: VirtualTryOnRequest) -> None:
        for field_name, image in (
            ("person_image", request.person_image),
            ("garment_image", request.garment_image),
        ):
            if (
                not isinstance(image, np.ndarray)
                or image.ndim != 3
                or image.shape[2] != 3
            ):
                raise ValidationError(
                    f"VirtualTryOnRequest.{field_name} must be an "
                    f"(H, W, 3) np.ndarray",
                    details={"request_id": request.request_id},
                )
        if not request.garment_description or not request.garment_description.strip():
            raise ValidationError(
                "VirtualTryOnRequest.garment_description must be non-empty",
                details={"request_id": request.request_id},
            )
        if request.garment_category not in _GARMENT_CATEGORY_LABELS:
            raise ValidationError(
                f"Unsupported garment_category "
                f"'{request.garment_category}'; supported: "
                f"{tuple(_GARMENT_CATEGORY_LABELS)}",
                details={"request_id": request.request_id},
            )
        if request.output_width <= 0 or request.output_height <= 0:
            raise ValidationError(
                "output_width/output_height must be positive",
                details={
                    "request_id": request.request_id,
                    "output_width": request.output_width,
                    "output_height": request.output_height,
                },
            )

    # ------------------------------------------------------------------
    # Stage execution helper
    # ------------------------------------------------------------------
    def _run_stage(self, stage_name: str, durations: dict[str, float], fn):
        timer = Timer().start()
        try:
            result = fn()
        except (ValidationError, PipelineStageError):
            raise
        except Exception as exc:
            elapsed = timer.stop()
            durations[stage_name] = elapsed
            self.logger.exception(
                "Virtual try-on stage '{}' failed after {:.3f}s.",
                stage_name,
                elapsed,
            )
            raise PipelineStageError(
                f"Virtual try-on stage '{stage_name}' failed: {exc}",
                details={"stage_name": stage_name},
            ) from exc
        else:
            elapsed = timer.stop()
            durations[stage_name] = elapsed
            self.logger.info(
                "Virtual try-on stage '{}' completed in {:.3f}s.",
                stage_name,
                elapsed,
            )
            return result

    # ------------------------------------------------------------------
    # Individual stages
    # ------------------------------------------------------------------
    def _run_insightface(self, request: VirtualTryOnRequest) -> FaceAnalysisResult:
        model = self._model_manager.get("insightface")
        wrapper = self._wrapper_registry.create("insightface", model)
        return wrapper.run(
            FaceAnalysisInput(
                image=request.person_image, color_format=request.person_color_format
            )
        )

    def _run_dwpose(self, request: VirtualTryOnRequest) -> PoseEstimationResult:
        model = self._model_manager.get("dwpose")
        wrapper = self._wrapper_registry.create("dwpose", model)
        return wrapper.run(
            PoseEstimationInput(
                image=request.person_image, color_format=request.person_color_format
            )
        )

    def _run_instantid(
        self, request: VirtualTryOnRequest, primary_face
    ) -> IdentityPreservedResult:
        source_h, source_w = request.person_image.shape[:2]
        model = self._model_manager.get("instantid")
        wrapper = self._wrapper_registry.create("instantid", model)
        return wrapper.run(
            InstantIDInput(
                face=primary_face,
                source_image_size=(source_w, source_h),
                prompt=request.normalization_prompt,
                negative_prompt=request.normalization_negative_prompt,
                # No target_landmarks_5 override: preserves the subject's
                # own pose/orientation — this stage normalizes image
                # quality/lighting, it does not repose the subject.
                target_landmarks_5=None,
                options={
                    **request.generation_options,
                    "output_width": request.output_width,
                    "output_height": request.output_height,
                },
            )
        )

    def _run_densepose(self, normalized_image_rgb: np.ndarray) -> DensePoseResult:
        model = self._model_manager.get("densepose")
        wrapper = self._wrapper_registry.create("densepose", model)
        return wrapper.run(
            DensePoseInput(image=normalized_image_rgb, color_format="RGB")
        )

    def _run_schp(self, normalized_image_rgb: np.ndarray) -> HumanParsingResult:
        model = self._model_manager.get("schp_human_parsing")
        wrapper = self._wrapper_registry.create("schp_human_parsing", model)
        return wrapper.run(
            HumanParsingInput(image=normalized_image_rgb, color_format="RGB")
        )

    def _run_birefnet_person(
        self, normalized_image_rgb: np.ndarray
    ) -> GarmentSegmentationResult:
        model = self._model_manager.get("birefnet")
        wrapper = self._wrapper_registry.create("birefnet", model)
        return wrapper.run(
            GarmentSegmentationInput(image=normalized_image_rgb, color_format="RGB")
        )

    def _process_garment(self, request: VirtualTryOnRequest) -> ProcessedGarment:
        return self._garment_processor.process(
            GarmentProcessingRequest(
                garment_image=request.garment_image,
                color_format=request.garment_color_format,
                garment_category=request.garment_category,
            )
        )

    def _build_garment_mask(
        self,
        request: VirtualTryOnRequest,
        parsing_result: HumanParsingResult,
        person_seg_result: GarmentSegmentationResult,
    ) -> tuple[np.ndarray, float]:
        """Select the garment-region mask for the requested category from
        SCHP's parsing map, dilate it to comfortably cover the true garment
        boundary (SCHP's segmentation is often a slightly tight fit), and
        clip it to BiRefNet's person-silhouette mask so dilation never
        bleeds inpainting into the background.
        """
        import cv2

        label_ids = _GARMENT_CATEGORY_LABELS[request.garment_category]
        category_mask = parsing_result.mask_for_labels(set(label_ids))

        dilation_px = max(0, int(request.mask_dilation_px))
        if dilation_px > 0:
            kernel = np.ones((dilation_px, dilation_px), dtype=np.uint8)
            category_mask = cv2.dilate(category_mask, kernel, iterations=1)

        clipped_mask = cv2.bitwise_and(category_mask, person_seg_result.garment_mask)
        coverage_ratio = float(np.count_nonzero(clipped_mask)) / clipped_mask.size
        return clipped_mask, coverage_ratio

    def _run_idm_vton(
        self,
        request: VirtualTryOnRequest,
        normalized_image: np.ndarray,
        garment_mask: np.ndarray,
        processed_garment: ProcessedGarment,
    ) -> TryOnResult:
        model = self._model_manager.get("idm_vton")
        wrapper = self._wrapper_registry.create("idm_vton", model)
        return wrapper.run(
            IDMVTONInput(
                person_image=normalized_image,
                person_mask=garment_mask,
                garment_image=processed_garment.for_ip_adapter(),
                garment_description=request.garment_description,
                color_format="RGB",
                negative_prompt=request.garment_negative_prompt,
                options={
                    **request.generation_options,
                    "output_width": request.output_width,
                    "output_height": request.output_height,
                },
            )
        )
