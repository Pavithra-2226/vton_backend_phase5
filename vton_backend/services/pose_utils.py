"""Geometry helper functions for the pose-transfer pipeline.

Pure, dependency-light (numpy + optional cv2) functions with no framework
or model dependencies, so they stay trivially unit testable and reusable
from both `PoseManager` and `PoseTransferService`.
"""

from __future__ import annotations

import math

import numpy as np

from vton_backend.core.exceptions import ValidationError
from vton_backend.services.pose_templates import (
    COCO_BODY_SKELETON_EDGES,
    FaceOrientation,
    NormalizedKeypoints,
    NUM_BODY_KEYPOINTS,
)

# Maximum plausible head rotation this simplified 2D projection supports
# before results become geometrically unreliable.
_MAX_YAW_DEGREES = 90.0
_MAX_PITCH_DEGREES = 60.0
_MAX_ROLL_DEGREES = 45.0

# Fraction of canvas height a projected face is assumed to occupy when no
# source scale information is otherwise available.
_DEFAULT_FACE_HEIGHT_FRACTION = 0.18


def rescale_normalized_keypoints(
    keypoints_normalized: NormalizedKeypoints, width: int, height: int
) -> np.ndarray:
    """Convert `[0, 1]`-normalized (x, y) keypoints into absolute pixel
    coordinates for a `width` x `height` canvas.

    Returns:
        `np.ndarray` of shape `(N, 2)`, float32.
    """
    if width <= 0 or height <= 0:
        raise ValidationError(
            f"Canvas dimensions must be positive, got ({width}, {height})",
            details={"width": width, "height": height},
        )
    points = np.asarray(keypoints_normalized, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValidationError(
            f"Expected an (N, 2) array of normalized keypoints, got shape "
            f"{points.shape}",
            details={"shape": list(points.shape)},
        )
    scaled = points.copy()
    scaled[:, 0] *= width
    scaled[:, 1] *= height
    return scaled


def validate_custom_body_keypoints(
    keypoints_normalized: NormalizedKeypoints,
) -> None:
    """Validate a user-supplied custom pose's body keypoints: correct count
    and every coordinate within `[0, 1]`.

    Raises:
        ValidationError: if the count or coordinate range is invalid.
    """
    if len(keypoints_normalized) != NUM_BODY_KEYPOINTS:
        raise ValidationError(
            f"Custom pose requires exactly {NUM_BODY_KEYPOINTS} body "
            f"keypoints, got {len(keypoints_normalized)}",
            details={
                "expected": NUM_BODY_KEYPOINTS,
                "received": len(keypoints_normalized),
            },
        )
    for idx, (x, y) in enumerate(keypoints_normalized):
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValidationError(
                f"Custom pose keypoint {idx} must be within [0, 1], got "
                f"({x}, {y})",
                details={"index": idx, "x": x, "y": y},
            )


def validate_face_orientation(orientation: FaceOrientation) -> None:
    """Clamp-check a `FaceOrientation` against supported rotation ranges.

    Raises:
        ValidationError: if any axis exceeds the supported range.
    """
    if abs(orientation.yaw) > _MAX_YAW_DEGREES:
        raise ValidationError(
            f"Face yaw {orientation.yaw} exceeds supported range "
            f"[-{_MAX_YAW_DEGREES}, {_MAX_YAW_DEGREES}]",
            details={"yaw": orientation.yaw},
        )
    if abs(orientation.pitch) > _MAX_PITCH_DEGREES:
        raise ValidationError(
            f"Face pitch {orientation.pitch} exceeds supported range "
            f"[-{_MAX_PITCH_DEGREES}, {_MAX_PITCH_DEGREES}]",
            details={"pitch": orientation.pitch},
        )
    if abs(orientation.roll) > _MAX_ROLL_DEGREES:
        raise ValidationError(
            f"Face roll {orientation.roll} exceeds supported range "
            f"[-{_MAX_ROLL_DEGREES}, {_MAX_ROLL_DEGREES}]",
            details={"roll": orientation.roll},
        )


def project_face_landmarks(
    source_landmarks_5: np.ndarray,
    orientation: FaceOrientation,
    canvas_size: tuple[int, int],
) -> np.ndarray:
    """Approximate a target-orientation 5-point face landmark layout.

    This applies a lightweight 2D geometric approximation — NOT a 3D face
    model — to the subject's own landmark topology (preserving their
    proportions) while nudging it toward the requested yaw/pitch/roll:

        * yaw:   horizontal foreshortening of the far side of the face.
        * pitch: vertical redistribution between eye-line and mouth-line.
        * roll:  in-plane rotation about the face center.

    This is sufficient to drive InstantID's ControlNet conditioning image
    toward a requested head orientation while keeping the rendered
    keypoints self-consistent (correct topology/scale), which is what the
    ControlNet was trained to condition on.

    Args:
        source_landmarks_5: (5, 2) float array, original image pixel
            coordinates, in InsightFace order (left eye, right eye, nose,
            left mouth corner, right mouth corner).
        orientation: Target head orientation.
        canvas_size: (width, height) of the output canvas the returned
            landmarks should be positioned within.

    Returns:
        `np.ndarray` of shape `(5, 2)`, float32, in `canvas_size` pixel
        coordinates.
    """
    validate_face_orientation(orientation)
    points = np.asarray(source_landmarks_5, dtype=np.float64).copy()
    if points.shape != (5, 2):
        raise ValidationError(
            f"Expected 5 (x, y) face landmarks, got shape {points.shape}",
            details={"shape": list(points.shape)},
        )

    left_eye, right_eye, nose, left_mouth, right_mouth = points
    center = points.mean(axis=0)
    interocular = float(np.linalg.norm(right_eye - left_eye)) or 1.0

    # 1. Recenter around the origin for rotation/scaling operations.
    centered = points - center

    # 2. Yaw: compress the horizontal spread on the side the face is
    #    turning toward (foreshortening), expand slightly on the near side.
    yaw_ratio = orientation.yaw / _MAX_YAW_DEGREES  # in [-1, 1]
    for i in range(5):
        x, y = centered[i]
        # Points to the right of center shrink toward center when turning
        # right (yaw > 0), and vice-versa for the left side.
        side_factor = 1.0 - 0.6 * abs(yaw_ratio) * (1.0 if x * yaw_ratio > 0 else -0.3)
        side_factor = max(0.15, side_factor)
        centered[i, 0] = x * side_factor
    # Global recentering shift so the visible "mass" of points re-centers
    # toward the turned-away side, mimicking a rotated head silhouette.
    centered[:, 0] -= yaw_ratio * 0.15 * interocular

    # 3. Pitch: redistribute vertical spacing between eye-line and
    #    mouth-line (looking up compresses the lower half, and vice versa).
    pitch_ratio = orientation.pitch / _MAX_PITCH_DEGREES  # in [-1, 1]
    eye_line_y = (centered[0, 1] + centered[1, 1]) / 2.0
    for i in range(5):
        y = centered[i, 1]
        if y > eye_line_y:  # nose/mouth points, below the eye line
            centered[i, 1] = eye_line_y + (y - eye_line_y) * (1.0 - 0.35 * pitch_ratio)

    # 4. Roll: rotate every point about the (now-origin) center.
    roll_rad = math.radians(orientation.roll)
    cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)
    rotation = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    centered = centered @ rotation.T

    # 5. Place the result within the output canvas: centered horizontally,
    #    positioned in the upper-middle third (typical portrait framing),
    #    scaled so the face occupies a consistent fraction of the canvas.
    out_w, out_h = canvas_size
    target_face_height = out_h * _DEFAULT_FACE_HEIGHT_FRACTION
    current_face_height = float(
        np.linalg.norm(
            centered[3:5].mean(axis=0) - (centered[0] + centered[1]) / 2.0
        )
    ) or 1.0
    scale = target_face_height / current_face_height

    canvas_center = np.array([out_w / 2.0, out_h * 0.28])
    result = centered * scale + canvas_center
    return result.astype(np.float32)


def draw_body_skeleton(
    body_keypoints_xy: np.ndarray,
    canvas_size: tuple[int, int],
    *,
    point_color: tuple[int, int, int] = (0, 255, 0),
    line_color: tuple[int, int, int] = (0, 200, 255),
) -> np.ndarray:
    """Render a COCO-17 body skeleton onto a blank canvas, for preview /
    debugging / as an auxiliary conditioning image for pose-aware stages.

    Args:
        body_keypoints_xy: (17, 2) float array, absolute pixel coordinates.
        canvas_size: (width, height) of the output canvas.

    Returns:
        `np.ndarray` of shape `(height, width, 3)`, uint8, BGR (OpenCV
        convention).
    """
    import cv2

    points = np.asarray(body_keypoints_xy, dtype=np.float32)
    if points.shape != (NUM_BODY_KEYPOINTS, 2):
        raise ValidationError(
            f"Expected ({NUM_BODY_KEYPOINTS}, 2) body keypoints, got shape "
            f"{points.shape}",
            details={"shape": list(points.shape)},
        )

    out_w, out_h = canvas_size
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    thickness = max(2, out_w // 250)
    radius = max(3, out_w // 180)

    for a, b in COCO_BODY_SKELETON_EDGES:
        pt_a = (int(points[a][0]), int(points[a][1]))
        pt_b = (int(points[b][0]), int(points[b][1]))
        cv2.line(canvas, pt_a, pt_b, line_color, thickness=thickness)

    for x, y in points:
        cv2.circle(canvas, (int(x), int(y)), radius, point_color, thickness=-1)

    return canvas


def body_keypoints_bbox(body_keypoints_xy: np.ndarray) -> tuple[float, float, float, float]:
    """Return the (x1, y1, x2, y2) bounding box enclosing a set of body
    keypoints, in the same coordinate space they were provided in.
    """
    points = np.asarray(body_keypoints_xy, dtype=np.float32)
    x1, y1 = points[:, 0].min(), points[:, 1].min()
    x2, y2 = points[:, 0].max(), points[:, 1].max()
    return float(x1), float(y1), float(x2), float(y2)
