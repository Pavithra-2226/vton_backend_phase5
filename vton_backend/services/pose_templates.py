"""Predefined pose templates for the pose-transfer pipeline.

Each template describes a target body pose as a set of normalized (x, y)
body keypoints (COCO-17 layout, matching the `BODY_SLICE` of DWPose's
133-keypoint whole-body output — see `models/dwpose_model.py`) plus an
approximate target head orientation used to drive InstantID's ControlNet
face-keypoint conditioning image.

Keypoints are stored as fractions of a canvas ([0, 1] x [0, 1], origin
top-left) rather than absolute pixels, so a single template scales cleanly
to any output resolution via `pose_utils.rescale_normalized_keypoints`.

This module holds pure data — no I/O, no framework dependencies — so new
poses can be added by appending a new `PoseTemplate` and registering it in
`_TEMPLATES_BY_NAME` without touching `pose_manager.py` or any other file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class PoseName(str, Enum):
    """Canonical identifiers for every predefined pose."""

    STANDING = "standing"
    WALKING = "walking"
    SITTING = "sitting"
    HANDS_IN_POCKET = "hands_in_pocket"
    CROSSED_ARMS = "crossed_arms"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"
    CUSTOM = "custom"


# COCO-17 body keypoint order — identical to `dwpose_model.BODY_SLICE`
# (indices 0-16 of the 133-keypoint whole-body layout).
COCO_BODY_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
NUM_BODY_KEYPOINTS = len(COCO_BODY_KEYPOINT_NAMES)

# Skeleton edges (index pairs into COCO_BODY_KEYPOINT_NAMES) used by
# `pose_utils.draw_body_skeleton` for visualization/conditioning renders.
COCO_BODY_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
    (5, 6),  # shoulders
    (5, 7), (7, 9),  # left arm
    (6, 8), (8, 10),  # right arm
    (5, 11), (6, 12), (11, 12),  # torso
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
)


@dataclass(frozen=True, slots=True)
class FaceOrientation:
    """Approximate target head orientation, in degrees.

    Attributes:
        yaw: Left (-) / right (+) rotation around the vertical axis.
        pitch: Down (-) / up (+) rotation around the horizontal axis.
        roll: In-plane tilt.
    """

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


NormalizedKeypoints = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class PoseTemplate:
    """A single predefined (or custom) target pose."""

    name: PoseName
    description: str
    face_orientation: FaceOrientation
    body_keypoints_normalized: NormalizedKeypoints
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if len(self.body_keypoints_normalized) != NUM_BODY_KEYPOINTS:
            raise ValueError(
                f"PoseTemplate '{self.name}' must supply exactly "
                f"{NUM_BODY_KEYPOINTS} body keypoints, got "
                f"{len(self.body_keypoints_normalized)}"
            )


def _kp(*pairs: tuple[float, float]) -> NormalizedKeypoints:
    return tuple(pairs)


# --------------------------------------------------------------------------
# Hand-authored normalized skeletons, in COCO_BODY_KEYPOINT_NAMES order.
# Coordinates are fractions of a canvas: (0, 0) top-left, (1, 1) bottom-right.
# --------------------------------------------------------------------------
_STANDING_KPS = _kp(
    (0.500, 0.080), (0.480, 0.062), (0.520, 0.062), (0.460, 0.070), (0.540, 0.070),
    (0.400, 0.200), (0.600, 0.200), (0.375, 0.380), (0.625, 0.380),
    (0.360, 0.540), (0.640, 0.540), (0.430, 0.560), (0.570, 0.560),
    (0.420, 0.780), (0.580, 0.780), (0.415, 0.980), (0.585, 0.980),
)

_WALKING_KPS = _kp(
    (0.500, 0.080), (0.480, 0.062), (0.520, 0.062), (0.460, 0.070), (0.540, 0.070),
    (0.400, 0.200), (0.600, 0.200), (0.360, 0.370), (0.640, 0.390),
    (0.330, 0.520), (0.660, 0.560), (0.440, 0.560), (0.560, 0.560),
    (0.390, 0.770), (0.610, 0.790), (0.360, 0.980), (0.640, 0.960),
)

_SITTING_KPS = _kp(
    (0.500, 0.120), (0.480, 0.102), (0.520, 0.102), (0.460, 0.110), (0.540, 0.110),
    (0.400, 0.240), (0.600, 0.240), (0.370, 0.400), (0.630, 0.400),
    (0.350, 0.540), (0.650, 0.540), (0.430, 0.560), (0.570, 0.560),
    (0.430, 0.700), (0.570, 0.700), (0.560, 0.760), (0.440, 0.760),
)

_HANDS_IN_POCKET_KPS = _kp(
    (0.500, 0.080), (0.480, 0.062), (0.520, 0.062), (0.460, 0.070), (0.540, 0.070),
    (0.400, 0.200), (0.600, 0.200), (0.395, 0.370), (0.605, 0.370),
    (0.430, 0.520), (0.570, 0.520), (0.430, 0.560), (0.570, 0.560),
    (0.420, 0.780), (0.580, 0.780), (0.415, 0.980), (0.585, 0.980),
)

_CROSSED_ARMS_KPS = _kp(
    (0.500, 0.080), (0.480, 0.062), (0.520, 0.062), (0.460, 0.070), (0.540, 0.070),
    (0.400, 0.200), (0.600, 0.200), (0.430, 0.330), (0.570, 0.330),
    (0.560, 0.360), (0.440, 0.360), (0.430, 0.560), (0.570, 0.560),
    (0.420, 0.780), (0.580, 0.780), (0.415, 0.980), (0.585, 0.980),
)

_LEFT_PROFILE_KPS = _kp(
    (0.470, 0.080), (0.460, 0.062), (0.470, 0.064), (0.455, 0.070), (0.475, 0.070),
    (0.410, 0.200), (0.560, 0.200), (0.390, 0.380), (0.585, 0.380),
    (0.380, 0.540), (0.600, 0.540), (0.440, 0.560), (0.550, 0.560),
    (0.430, 0.780), (0.560, 0.780), (0.425, 0.980), (0.565, 0.980),
)

_RIGHT_PROFILE_KPS = _kp(
    (0.530, 0.080), (0.540, 0.064), (0.530, 0.062), (0.545, 0.070), (0.525, 0.070),
    (0.440, 0.200), (0.590, 0.200), (0.415, 0.380), (0.610, 0.380),
    (0.400, 0.540), (0.620, 0.540), (0.450, 0.560), (0.560, 0.560),
    (0.440, 0.780), (0.570, 0.780), (0.435, 0.980), (0.575, 0.980),
)

_TEMPLATES_BY_NAME: dict[PoseName, PoseTemplate] = {
    PoseName.STANDING: PoseTemplate(
        name=PoseName.STANDING,
        description="Neutral standing pose, facing forward, arms at sides.",
        face_orientation=FaceOrientation(yaw=0.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_STANDING_KPS,
        tags=("neutral", "frontal", "default"),
    ),
    PoseName.WALKING: PoseTemplate(
        name=PoseName.WALKING,
        description="Mid-stride walking pose with a slight forward lean.",
        face_orientation=FaceOrientation(yaw=10.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_WALKING_KPS,
        tags=("dynamic", "stride"),
    ),
    PoseName.SITTING: PoseTemplate(
        name=PoseName.SITTING,
        description="Seated pose with bent knees and shortened torso.",
        face_orientation=FaceOrientation(yaw=0.0, pitch=-5.0, roll=0.0),
        body_keypoints_normalized=_SITTING_KPS,
        tags=("seated", "frontal"),
    ),
    PoseName.HANDS_IN_POCKET: PoseTemplate(
        name=PoseName.HANDS_IN_POCKET,
        description="Standing pose with both hands tucked at the hip/pocket line.",
        face_orientation=FaceOrientation(yaw=0.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_HANDS_IN_POCKET_KPS,
        tags=("casual", "frontal"),
    ),
    PoseName.CROSSED_ARMS: PoseTemplate(
        name=PoseName.CROSSED_ARMS,
        description="Standing pose with forearms crossed over the chest.",
        face_orientation=FaceOrientation(yaw=0.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_CROSSED_ARMS_KPS,
        tags=("confident", "frontal"),
    ),
    PoseName.LEFT_PROFILE: PoseTemplate(
        name=PoseName.LEFT_PROFILE,
        description="Body and head turned toward the subject's left.",
        face_orientation=FaceOrientation(yaw=-45.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_LEFT_PROFILE_KPS,
        tags=("profile", "turned"),
    ),
    PoseName.RIGHT_PROFILE: PoseTemplate(
        name=PoseName.RIGHT_PROFILE,
        description="Body and head turned toward the subject's right.",
        face_orientation=FaceOrientation(yaw=45.0, pitch=0.0, roll=0.0),
        body_keypoints_normalized=_RIGHT_PROFILE_KPS,
        tags=("profile", "turned"),
    ),
}


def get_predefined_template(name: PoseName) -> PoseTemplate | None:
    """Return the predefined `PoseTemplate` for `name`, or `None` if `name`
    is `PoseName.CUSTOM` (custom templates are built dynamically — see
    `pose_manager.PoseManager.build_custom_template`).
    """
    return _TEMPLATES_BY_NAME.get(name)


def predefined_pose_names() -> tuple[PoseName, ...]:
    return tuple(_TEMPLATES_BY_NAME.keys())
