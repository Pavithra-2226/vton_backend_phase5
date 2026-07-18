"""Pose management: resolves a requested pose (predefined or custom) into a
`PoseTemplate`, and projects that template's body/face keypoints onto a
concrete output canvas for downstream stages (InstantID's face ControlNet,
DensePose-driven visualization, etc.).

`PoseManager` is configuration-driven via `extra_params` on a
`ModelConfig`-shaped settings block (`pipeline.pose.*` in
`config/default.yaml`), consistent with every other component in this
codebase — no hardcoded pose catalogue lives outside `pose_templates.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vton_backend.core.exceptions import ValidationError
from vton_backend.core.logger import get_logger
from vton_backend.services.pose_templates import (
    FaceOrientation,
    NormalizedKeypoints,
    PoseName,
    PoseTemplate,
    get_predefined_template,
    predefined_pose_names,
)
from vton_backend.services.pose_utils import (
    project_face_landmarks,
    rescale_normalized_keypoints,
    validate_custom_body_keypoints,
    validate_face_orientation,
)

logger = get_logger(__name__)


@dataclass(slots=True)
class ResolvedPose:
    """A `PoseTemplate` projected onto a concrete output canvas."""

    template: PoseTemplate
    canvas_width: int
    canvas_height: int
    body_keypoints_xy: np.ndarray  # (17, 2) float32, absolute pixel coords

    def target_face_landmarks(self, source_landmarks_5: np.ndarray) -> np.ndarray:
        """Project the subject's own 5-point face landmarks toward this
        pose's target head orientation, positioned within this canvas.
        """
        return project_face_landmarks(
            source_landmarks_5,
            self.template.face_orientation,
            (self.canvas_width, self.canvas_height),
        )


class PoseManager:
    """Resolves pose requests (by name or fully custom) into `ResolvedPose`
    objects ready for the pose-transfer service to consume.
    """

    def __init__(self, default_canvas_size: tuple[int, int] = (1024, 1024)) -> None:
        self._default_canvas_size = default_canvas_size

    # ------------------------------------------------------------------
    # Catalogue introspection
    # ------------------------------------------------------------------
    def list_available_poses(self) -> tuple[PoseName, ...]:
        """Every pose name usable with `resolve()`, including `CUSTOM`."""
        return (*predefined_pose_names(), PoseName.CUSTOM)

    def describe(self, pose_name: PoseName) -> str:
        template = get_predefined_template(pose_name)
        if template is None:
            if pose_name == PoseName.CUSTOM:
                return "User-supplied custom body keypoints and face orientation."
            raise ValidationError(
                f"Unknown pose name: '{pose_name}'",
                details={
                    "pose_name": str(pose_name),
                    "available": [p.value for p in self.list_available_poses()],
                },
            )
        return template.description

    # ------------------------------------------------------------------
    # Template construction
    # ------------------------------------------------------------------
    def get_template(self, pose_name: PoseName) -> PoseTemplate:
        """Look up a predefined pose template by name.

        Raises:
            ValidationError: if `pose_name` is unknown, or is `CUSTOM`
                (use `build_custom_template` for custom poses instead).
        """
        if pose_name == PoseName.CUSTOM:
            raise ValidationError(
                "PoseName.CUSTOM has no static template; call "
                "build_custom_template() with explicit keypoints instead",
                details={"pose_name": pose_name.value},
            )
        template = get_predefined_template(pose_name)
        if template is None:
            raise ValidationError(
                f"Unknown pose name: '{pose_name}'",
                details={
                    "pose_name": str(pose_name),
                    "available": [p.value for p in predefined_pose_names()],
                },
            )
        return template

    def build_custom_template(
        self,
        body_keypoints_normalized: NormalizedKeypoints,
        face_orientation: FaceOrientation | None = None,
        *,
        description: str = "User-supplied custom pose.",
    ) -> PoseTemplate:
        """Construct a validated `PoseTemplate` from user-supplied,
        normalized body keypoints and an optional target face orientation.

        Raises:
            ValidationError: if the keypoints or orientation are invalid.
        """
        validate_custom_body_keypoints(body_keypoints_normalized)
        orientation = face_orientation or FaceOrientation()
        validate_face_orientation(orientation)

        return PoseTemplate(
            name=PoseName.CUSTOM,
            description=description,
            face_orientation=orientation,
            body_keypoints_normalized=tuple(body_keypoints_normalized),
            tags=("custom",),
        )

    # ------------------------------------------------------------------
    # Resolution against a concrete canvas
    # ------------------------------------------------------------------
    def resolve(
        self,
        pose_name: PoseName,
        *,
        canvas_size: tuple[int, int] | None = None,
        custom_body_keypoints_normalized: NormalizedKeypoints | None = None,
        custom_face_orientation: FaceOrientation | None = None,
    ) -> ResolvedPose:
        """Resolve a pose request into a `ResolvedPose` projected onto
        `canvas_size` (defaults to this manager's configured default).

        For `PoseName.CUSTOM`, `custom_body_keypoints_normalized` is
        required; `custom_face_orientation` defaults to a neutral (0, 0, 0)
        orientation when omitted.

        Raises:
            ValidationError: if the pose name is unknown, or `CUSTOM` is
                requested without `custom_body_keypoints_normalized`.
        """
        width, height = canvas_size or self._default_canvas_size

        if pose_name == PoseName.CUSTOM:
            if custom_body_keypoints_normalized is None:
                raise ValidationError(
                    "PoseName.CUSTOM requires "
                    "custom_body_keypoints_normalized to be provided",
                    details={"pose_name": pose_name.value},
                )
            template = self.build_custom_template(
                custom_body_keypoints_normalized, custom_face_orientation
            )
        else:
            template = self.get_template(pose_name)

        body_xy = rescale_normalized_keypoints(
            template.body_keypoints_normalized, width, height
        )
        logger.debug(
            "Resolved pose '{}' onto a {}x{} canvas.", template.name.value, width, height
        )
        return ResolvedPose(
            template=template,
            canvas_width=width,
            canvas_height=height,
            body_keypoints_xy=body_xy,
        )
