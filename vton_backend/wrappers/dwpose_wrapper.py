"""Domain-level wrapper around `DWPoseModel`.

Produces a JSON-serializable whole-body pose result and can render it as an
OpenPose-style control image (black canvas + colored skeleton/hands/face),
the standard input format expected by ControlNet-conditioned diffusion
pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.dwpose_model import (
    BODY_SLICE,
    FACE_SLICE,
    FEET_SLICE,
    LEFT_HAND_SLICE,
    RIGHT_HAND_SLICE,
    RawPersonPose,
)
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)

# 18-point OpenPose body skeleton connections (COCO 17-point body + neck,
# the 18th point synthesized as the shoulder midpoint) and their canonical
# BGR colors, matching the widely-used OpenPose/DWPose visualization palette.
_BODY_LIMB_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)
_BODY_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85),
)
_HAND_LIMB_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass(slots=True)
class PoseEstimationInput:
    image: np.ndarray
    color_format: Literal["BGR", "RGB"] = "RGB"


@dataclass(slots=True)
class PersonPose:
    """One person's decoded whole-body keypoints, grouped by region."""

    bbox_xyxy: tuple[float, float, float, float]
    det_score: float
    body: list[list[float]]  # 17 x [x, y, conf]
    feet: list[list[float]]  # 6 x [x, y, conf]
    face: list[list[float]]  # 68 x [x, y, conf]
    left_hand: list[list[float]]  # 21 x [x, y, conf]
    right_hand: list[list[float]]  # 21 x [x, y, conf]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "det_score": self.det_score,
            "keypoints": {
                "body": self.body,
                "feet": self.feet,
                "face": self.face,
                "left_hand": self.left_hand,
                "right_hand": self.right_hand,
            },
        }


@dataclass(slots=True)
class PoseEstimationResult:
    image_width: int
    image_height: int
    persons: list[PersonPose] = field(default_factory=list)

    @property
    def person_count(self) -> int:
        return len(self.persons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "person_count": self.person_count,
            "persons": [p.to_dict() for p in self.persons],
        }

    def render(
        self,
        *,
        draw_body: bool = True,
        draw_hands: bool = True,
        draw_face: bool = True,
        confidence_threshold: float = 0.3,
    ) -> np.ndarray:
        """Render an OpenPose-style control image: a black canvas the same
        size as the source image with the skeleton/hands/face drawn on it.
        Returns a BGR `np.ndarray` of shape (H, W, 3), uint8.
        """
        import cv2

        canvas = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

        for person in self.persons:
            if draw_body:
                self._draw_body(canvas, person.body, confidence_threshold, cv2)
            if draw_hands:
                self._draw_hand(
                    canvas, person.left_hand, confidence_threshold, cv2
                )
                self._draw_hand(
                    canvas, person.right_hand, confidence_threshold, cv2
                )
            if draw_face:
                self._draw_face(canvas, person.face, confidence_threshold, cv2)

        return canvas

    @staticmethod
    def _to_openpose_18(body_17: list[list[float]]) -> list[list[float]]:
        """COCO 17-keypoint body -> 18-point OpenPose layout by synthesizing
        a 'neck' point as the midpoint of left/right shoulders.
        """
        l_shoulder, r_shoulder = body_17[5], body_17[6]
        if l_shoulder[2] > 0 and r_shoulder[2] > 0:
            neck = [
                (l_shoulder[0] + r_shoulder[0]) / 2.0,
                (l_shoulder[1] + r_shoulder[1]) / 2.0,
                min(l_shoulder[2], r_shoulder[2]),
            ]
        else:
            neck = [0.0, 0.0, 0.0]
        # OpenPose order: nose, neck, Rsho, Relb, Rwri, Lsho, Lelb, Lwri,
        # Rhip, Rknee, Rankle, Lhip, Lknee, Lankle, Reye, Leye, Rear, Lear
        coco = body_17
        return [
            coco[0], neck, coco[6], coco[8], coco[10], coco[5], coco[7],
            coco[9], coco[12], coco[14], coco[16], coco[11], coco[13],
            coco[15], coco[2], coco[1], coco[4], coco[3],
        ]

    @classmethod
    def _draw_body(cls, canvas, body_17, conf_thresh, cv2) -> None:
        points = cls._to_openpose_18(body_17)
        for (a, b), color in zip(_BODY_LIMB_PAIRS, _BODY_COLORS):
            pa, pb = points[a], points[b]
            if pa[2] < conf_thresh or pb[2] < conf_thresh:
                continue
            cv2.line(
                canvas,
                (int(pa[0]), int(pa[1])),
                (int(pb[0]), int(pb[1])),
                color,
                thickness=4,
                lineType=cv2.LINE_AA,
            )
        for point, color in zip(points, _BODY_COLORS):
            if point[2] < conf_thresh:
                continue
            cv2.circle(
                canvas, (int(point[0]), int(point[1])), 4, color, thickness=-1
            )

    @staticmethod
    def _draw_hand(canvas, hand_21, conf_thresh, cv2) -> None:
        for idx, (a, b) in enumerate(_HAND_LIMB_PAIRS):
            pa, pb = hand_21[a], hand_21[b]
            if pa[2] < conf_thresh or pb[2] < conf_thresh:
                continue
            hue = int(idx / len(_HAND_LIMB_PAIRS) * 179)
            color = tuple(
                int(c)
                for c in cv2.cvtColor(
                    np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR
                )[0, 0]
            )
            cv2.line(
                canvas,
                (int(pa[0]), int(pa[1])),
                (int(pb[0]), int(pb[1])),
                color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        for point in hand_21:
            if point[2] < conf_thresh:
                continue
            cv2.circle(
                canvas, (int(point[0]), int(point[1])), 3, (255, 255, 255), thickness=-1
            )

    @staticmethod
    def _draw_face(canvas, face_68, conf_thresh, cv2) -> None:
        for point in face_68:
            if point[2] < conf_thresh:
                continue
            cv2.circle(
                canvas, (int(point[0]), int(point[1])), 2, (255, 255, 255), thickness=-1
            )


class DWPoseWrapper(BaseWrapper[PoseEstimationInput, PoseEstimationResult]):
    """Adapts `DWPoseModel` for use by services/orchestrator code."""

    def __init__(self, model) -> None:
        super().__init__(model)
        self._last_image_shape: tuple[int, int] | None = None

    def preprocess(self, domain_input: PoseEstimationInput) -> np.ndarray:
        image = domain_input.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                "DWPoseWrapper expects an (H, W, 3) np.ndarray image",
                details={"wrapper": self.wrapper_name},
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if domain_input.color_format == "RGB":
            image = image[:, :, ::-1]

        self._last_image_shape = (image.shape[0], image.shape[1])
        return np.ascontiguousarray(image)

    def postprocess(self, raw_output: list[RawPersonPose]) -> PoseEstimationResult:
        height, width = self._last_image_shape or (0, 0)
        persons = [
            PersonPose(
                bbox_xyxy=tuple(float(v) for v in person.bbox_xyxy.tolist()),
                det_score=float(person.det_score),
                body=person.keypoints[BODY_SLICE].tolist(),
                feet=person.keypoints[FEET_SLICE].tolist(),
                face=person.keypoints[FACE_SLICE].tolist(),
                left_hand=person.keypoints[LEFT_HAND_SLICE].tolist(),
                right_hand=person.keypoints[RIGHT_HAND_SLICE].tolist(),
            )
            for person in raw_output
        ]
        logger.debug("DWPoseWrapper produced {} person pose(s).", len(persons))
        return PoseEstimationResult(
            image_width=width, image_height=height, persons=persons
        )
