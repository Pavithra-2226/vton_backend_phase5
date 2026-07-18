"""Pose Transfer Service: identity-preserving pose transfer.

Pipeline (matches the Phase 3 specification):

    User Image
      -> InsightFace          (face detection + embedding)
      -> DWPose                (whole-body pose sanity-check / subject
                                 localization)
      -> Target Pose           (PoseManager resolves the requested
                                 predefined/custom pose onto the output
                                 canvas)
      -> InstantID              (identity-preserving SDXL generation,
                                 conditioned on the source face embedding +
                                 the target pose's face orientation)
      -> DensePose              (dense surface (IUV) map of the generated,
                                 reposed human — consumed by later stages,
                                 e.g. IDM-VTON garment warping, out of
                                 scope for Phase 3)
      -> Reposed Human Image

This service sits above the orchestrator/wrapper/model layers (per the
layering documented in `services/base_service.py`): it composes several
independently loaded models via `ModelManager` + `WrapperRegistry`, adding
pose-resolution branching logic that a single linear `PipelineOrchestrator`
stage list doesn't express. It does not replace or modify the orchestrator
— the same underlying models/wrappers remain usable as ordinary pipeline
stages for other services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.core.logger import get_logger
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.services.base_service import BaseService
from vton_backend.services.pose_manager import PoseManager, ResolvedPose
from vton_backend.services.pose_templates import FaceOrientation, NormalizedKeypoints, PoseName
from vton_backend.utils.common import Timer
from vton_backend.wrappers.densepose_wrapper import DensePoseInput, DensePoseResult
from vton_backend.wrappers.dwpose_wrapper import PoseEstimationInput, PoseEstimationResult
from vton_backend.wrappers.insightface_wrapper import FaceAnalysisInput, FaceAnalysisResult
from vton_backend.wrappers.instantid_wrapper import IdentityPreservedResult, InstantIDInput
from vton_backend.wrappers.registry import WrapperRegistry

logger = get_logger(__name__)

_DEFAULT_PROMPT = "a person, high quality, photorealistic, detailed"
_DEFAULT_NEGATIVE_PROMPT = (
    "blurry, distorted, deformed, extra limbs, low quality, watermark"
)


@dataclass(slots=True)
class PoseTransferRequest:
    """Input to `PoseTransferService.transfer_pose`."""

    request_id: str
    person_image: np.ndarray
    color_format: Literal["RGB", "BGR"] = "RGB"
    target_pose: PoseName = PoseName.STANDING
    custom_body_keypoints_normalized: NormalizedKeypoints | None = None
    custom_face_orientation: FaceOrientation | None = None
    prompt: str = _DEFAULT_PROMPT
    negative_prompt: str = _DEFAULT_NEGATIVE_PROMPT
    output_width: int = 1024
    output_height: int = 1024
    generation_options: dict[str, Any] = field(default_factory=dict)
    run_densepose_on_result: bool = True


@dataclass(slots=True)
class PoseTransferResult:
    """Output of `PoseTransferService.transfer_pose`."""

    request_id: str
    reposed_image: np.ndarray  # (H, W, 3) uint8, RGB
    seed_used: int
    pose_used: PoseName
    source_face_score: float
    source_person_count: int
    densepose_instance_count: int
    densepose_iuv: np.ndarray | None
    stage_durations_seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "seed_used": self.seed_used,
            "pose_used": self.pose_used.value,
            "source_face_score": self.source_face_score,
            "source_person_count": self.source_person_count,
            "densepose_instance_count": self.densepose_instance_count,
            "stage_durations_seconds": self.stage_durations_seconds,
        }


class PoseTransferService(BaseService):
    """Coordinates InsightFace, DWPose, PoseManager, InstantID, and
    DensePose into the end-to-end pose-transfer pipeline.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        wrapper_registry: WrapperRegistry,
        pose_manager: PoseManager,
    ) -> None:
        super().__init__()
        self._model_manager = model_manager
        self._wrapper_registry = wrapper_registry
        self._pose_manager = pose_manager

    def transfer_pose(self, request: PoseTransferRequest) -> PoseTransferResult:
        """Run the full pose-transfer pipeline for `request`.

        Raises:
            ValidationError: if the input image is malformed or no face is
                detected in it.
            PipelineStageError: if any underlying model stage fails.
        """
        self._validate_request(request)
        durations: dict[str, float] = {}

        face_result = self._run_stage(
            "insightface",
            durations,
            lambda: self._run_insightface(request),
        )
        primary_face = face_result.primary_face
        if primary_face is None:
            raise ValidationError(
                "No face detected in the provided person image; pose "
                "transfer requires a visible face for identity preservation",
                details={"request_id": request.request_id},
            )

        pose_result = self._run_stage(
            "dwpose",
            durations,
            lambda: self._run_dwpose(request),
        )
        if pose_result.person_count == 0:
            self.logger.warning(
                "DWPose detected no person bodies for request '{}'; "
                "proceeding on face detection alone.",
                request.request_id,
            )

        resolved_pose: ResolvedPose = self._run_stage(
            "target_pose",
            durations,
            lambda: self._resolve_target_pose(request),
        )

        identity_result = self._run_stage(
            "instantid",
            durations,
            lambda: self._run_instantid(request, primary_face, resolved_pose),
        )

        densepose_result: DensePoseResult | None = None
        if request.run_densepose_on_result:
            densepose_result = self._run_stage(
                "densepose",
                durations,
                lambda: self._run_densepose(identity_result.image),
            )

        return PoseTransferResult(
            request_id=request.request_id,
            reposed_image=identity_result.image,
            seed_used=identity_result.seed_used,
            pose_used=resolved_pose.template.name,
            source_face_score=primary_face.score,
            source_person_count=pose_result.person_count,
            densepose_instance_count=(
                densepose_result.instance_count if densepose_result else 0
            ),
            densepose_iuv=(
                densepose_result.full_image_iuv() if densepose_result else None
            ),
            stage_durations_seconds=durations,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_request(request: PoseTransferRequest) -> None:
        image = request.person_image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValidationError(
                "PoseTransferRequest.person_image must be an (H, W, 3) "
                "np.ndarray",
                details={"request_id": request.request_id},
            )
        if request.target_pose == PoseName.CUSTOM and (
            request.custom_body_keypoints_normalized is None
        ):
            raise ValidationError(
                "target_pose=CUSTOM requires "
                "custom_body_keypoints_normalized to be provided",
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
                "Pose transfer stage '{}' failed after {:.3f}s.",
                stage_name,
                elapsed,
            )
            raise PipelineStageError(
                f"Pose transfer stage '{stage_name}' failed: {exc}",
                details={"stage_name": stage_name},
            ) from exc
        else:
            elapsed = timer.stop()
            durations[stage_name] = elapsed
            self.logger.info(
                "Pose transfer stage '{}' completed in {:.3f}s.",
                stage_name,
                elapsed,
            )
            return result

    # ------------------------------------------------------------------
    # Individual stages
    # ------------------------------------------------------------------
    def _run_insightface(self, request: PoseTransferRequest) -> FaceAnalysisResult:
        model = self._model_manager.get("insightface")
        wrapper = self._wrapper_registry.create("insightface", model)
        return wrapper.run(
            FaceAnalysisInput(
                image=request.person_image, color_format=request.color_format
            )
        )

    def _run_dwpose(self, request: PoseTransferRequest) -> PoseEstimationResult:
        model = self._model_manager.get("dwpose")
        wrapper = self._wrapper_registry.create("dwpose", model)
        return wrapper.run(
            PoseEstimationInput(
                image=request.person_image, color_format=request.color_format
            )
        )

    def _resolve_target_pose(self, request: PoseTransferRequest) -> ResolvedPose:
        return self._pose_manager.resolve(
            request.target_pose,
            canvas_size=(request.output_width, request.output_height),
            custom_body_keypoints_normalized=request.custom_body_keypoints_normalized,
            custom_face_orientation=request.custom_face_orientation,
        )

    def _run_instantid(
        self,
        request: PoseTransferRequest,
        primary_face,
        resolved_pose: ResolvedPose,
    ) -> IdentityPreservedResult:
        source_h, source_w = request.person_image.shape[:2]
        target_landmarks = resolved_pose.target_face_landmarks(
            np.asarray(primary_face.landmarks_5, dtype=np.float32)
        )

        model = self._model_manager.get("instantid")
        wrapper = self._wrapper_registry.create("instantid", model)
        return wrapper.run(
            InstantIDInput(
                face=primary_face,
                source_image_size=(source_w, source_h),
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                target_landmarks_5=target_landmarks,
                options={
                    **request.generation_options,
                    "output_width": request.output_width,
                    "output_height": request.output_height,
                },
            )
        )

    def _run_densepose(self, generated_image_rgb: np.ndarray) -> DensePoseResult:
        model = self._model_manager.get("densepose")
        wrapper = self._wrapper_registry.create("densepose", model)
        return wrapper.run(
            DensePoseInput(image=generated_image_rgb, color_format="RGB")
        )
