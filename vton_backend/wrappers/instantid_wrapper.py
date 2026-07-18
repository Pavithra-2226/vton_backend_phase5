"""Domain-level wrapper around `InstantIDModel`.

Adapts a domain-level `InstantIDInput` (a face detection from the existing
`InsightFaceWrapper`, optional target-pose landmarks from `PoseManager`, and
generation options) into the `InstantIDRawInput` the model expects, and
converts the raw generated image into a JSON/service-friendly
`IdentityPreservedResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.instantid_model import InstantIDRawInput, RawInstantIDOutput
from vton_backend.wrappers.base_wrapper import BaseWrapper
from vton_backend.wrappers.insightface_wrapper import FaceDetection

logger = get_logger(__name__)


@dataclass(slots=True)
class InstantIDInput:
    """Domain-level input to the InstantID wrapper.

    Attributes:
        face: The subject face (embedding + landmarks) as produced by
            `InsightFaceWrapper`, typically `FaceAnalysisResult.primary_face`.
        source_image_size: (width, height) of the image `face` was detected
            in — required to rescale landmarks into the output canvas.
        prompt: Text prompt describing the desired generation.
        negative_prompt: Text prompt describing what to avoid.
        target_landmarks_5: Optional 5-point face landmarks describing the
            desired output pose/orientation (e.g. supplied by
            `PoseManager` for a non-frontal target pose). Falls back to the
            source face's own landmarks (identity pose) when omitted.
        options: Free-form generation overrides (num_inference_steps,
            guidance_scale, ip_adapter_scale, controlnet_conditioning_scale,
            seed, output_width, output_height).
    """

    face: FaceDetection
    source_image_size: tuple[int, int]
    prompt: str
    negative_prompt: str = ""
    target_landmarks_5: np.ndarray | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IdentityPreservedResult:
    """Domain output: the generated identity-preserving image."""

    image: np.ndarray  # (H, W, 3) uint8, RGB
    seed_used: int
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_used": self.seed_used,
            "width": self.width,
            "height": self.height,
        }


class InstantIDWrapper(BaseWrapper[InstantIDInput, IdentityPreservedResult]):
    """Adapts `InstantIDModel` for use by services/orchestrator code."""

    def preprocess(self, domain_input: InstantIDInput) -> InstantIDRawInput:
        if not domain_input.face.embedding:
            raise WrapperError(
                "InstantIDWrapper requires a face with a non-empty embedding",
                details={"wrapper": self.wrapper_name},
            )
        if not domain_input.prompt or not domain_input.prompt.strip():
            raise WrapperError(
                "InstantIDWrapper requires a non-empty prompt",
                details={"wrapper": self.wrapper_name},
            )

        embedding = np.asarray(domain_input.face.embedding, dtype=np.float32)
        landmarks = np.asarray(domain_input.face.landmarks_5, dtype=np.float32)
        options = domain_input.options

        return InstantIDRawInput(
            face_embedding=embedding,
            face_landmarks_5=landmarks,
            source_image_size=domain_input.source_image_size,
            prompt=domain_input.prompt,
            negative_prompt=domain_input.negative_prompt,
            target_landmarks_5=domain_input.target_landmarks_5,
            num_inference_steps=options.get("num_inference_steps"),
            guidance_scale=options.get("guidance_scale"),
            ip_adapter_scale=options.get("ip_adapter_scale"),
            controlnet_conditioning_scale=options.get(
                "controlnet_conditioning_scale"
            ),
            seed=options.get("seed"),
            output_width=int(options.get("output_width", 1024)),
            output_height=int(options.get("output_height", 1024)),
        )

    def postprocess(self, raw_output: RawInstantIDOutput) -> IdentityPreservedResult:
        height, width = raw_output.image.shape[:2]
        logger.debug(
            "InstantIDWrapper produced a {}x{} image (seed={}).",
            width,
            height,
            raw_output.seed_used,
        )
        return IdentityPreservedResult(
            image=raw_output.image,
            seed_used=raw_output.seed_used,
            width=width,
            height=height,
        )
