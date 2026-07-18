"""Domain-level wrapper around `InsightFaceModel`.

Converts a plain image (any common in-memory representation) into the BGR
`np.ndarray` the ONNX model expects, and converts the model's raw
`RawFaceDetection` list into a JSON-friendly `FaceAnalysisResult` domain
object usable by the orchestrator/services layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.insightface_model import RawFaceDetection
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


@dataclass(slots=True)
class FaceAnalysisInput:
    """Domain-level input to the InsightFace wrapper.

    Attributes:
        image: Image data as an `np.ndarray` of shape (H, W, 3), uint8.
        color_format: Channel order of `image` as provided by the caller.
            The wrapper normalizes to BGR (what the ONNX graphs expect)
            during `preprocess`.
    """

    image: np.ndarray
    color_format: Literal["BGR", "RGB"] = "RGB"


@dataclass(slots=True)
class FaceDetection:
    """A single detected + embedded face, in domain (JSON-friendly) form."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    landmarks_5: list[list[float]]
    embedding: list[float]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "score": self.score,
            "landmarks_5": self.landmarks_5,
            "embedding": self.embedding,
        }


@dataclass(slots=True)
class FaceAnalysisResult:
    """Domain output: every face found in the input image, ready for the
    orchestrator to stash as a pipeline artifact.
    """

    faces: list[FaceDetection] = field(default_factory=list)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def primary_face(self) -> FaceDetection | None:
        """The most likely "subject" face: highest detection score, with
        area as a tiebreaker. Returns `None` if no faces were detected.
        """
        if not self.faces:
            return None
        return max(self.faces, key=lambda f: (f.score, f.area))

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_count": self.face_count,
            "faces": [f.to_dict() for f in self.faces],
        }


class InsightFaceWrapper(BaseWrapper[FaceAnalysisInput, FaceAnalysisResult]):
    """Adapts `InsightFaceModel` for use by services/orchestrator code."""

    def preprocess(self, domain_input: FaceAnalysisInput) -> np.ndarray:
        image = domain_input.image
        if not isinstance(image, np.ndarray):
            raise WrapperError(
                "InsightFaceWrapper expects `image` to be an np.ndarray",
                details={"wrapper": self.wrapper_name, "got_type": str(type(image))},
            )
        if image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                f"InsightFaceWrapper expects an (H, W, 3) image, got shape "
                f"{image.shape}",
                details={"wrapper": self.wrapper_name, "shape": list(image.shape)},
            )

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        if domain_input.color_format == "RGB":
            image = image[:, :, ::-1]  # RGB -> BGR, no cv2 dependency needed here

        return np.ascontiguousarray(image)

    def postprocess(self, raw_output: list[RawFaceDetection]) -> FaceAnalysisResult:
        faces = [
            FaceDetection(
                bbox_xyxy=tuple(float(v) for v in det.bbox.tolist()),
                score=float(det.score),
                landmarks_5=[[float(x), float(y)] for x, y in det.landmark_5.tolist()],
                embedding=[float(v) for v in det.embedding.tolist()],
            )
            for det in raw_output
        ]
        logger.debug("InsightFaceWrapper produced {} face(s).", len(faces))
        return FaceAnalysisResult(faces=faces)
