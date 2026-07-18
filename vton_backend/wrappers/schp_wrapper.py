"""Domain-level wrapper around `SCHPModel`.

Converts the raw per-pixel LIP-label parsing map into ready-to-use binary
masks (upper-body garment region, lower-body garment region), a
human-readable colorized visualization, and the full label map for callers
that need finer-grained access (e.g. isolating just the face or hair).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.schp_model import (
    LIP_LABEL_NAMES,
    LIP_PALETTE_BGR,
    LOWER_BODY_LABELS,
    UPPER_BODY_LABELS,
    RawParsingOutput,
)
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


@dataclass(slots=True)
class HumanParsingInput:
    image: np.ndarray
    color_format: Literal["BGR", "RGB"] = "RGB"


@dataclass(slots=True)
class HumanParsingResult:
    """Domain output of human parsing.

    Attributes:
        parsing_map: (H, W) int32 array, LIP label id per pixel.
        upper_body_mask: (H, W) uint8 array, 255 where any upper-body
            garment label is present, else 0.
        lower_body_mask: (H, W) uint8 array, 255 where any lower-body
            garment label is present, else 0.
        label_names: The 20 LIP class names, indexed by label id.
    """

    parsing_map: np.ndarray
    upper_body_mask: np.ndarray
    lower_body_mask: np.ndarray
    label_names: tuple[str, ...] = LIP_LABEL_NAMES

    def mask_for_label(self, label_id: int) -> np.ndarray:
        """Binary (0/255) mask for a single LIP label id."""
        return np.where(self.parsing_map == label_id, 255, 0).astype(np.uint8)

    def mask_for_labels(self, label_ids: set[int]) -> np.ndarray:
        """Binary (0/255) mask for the union of several LIP label ids."""
        return np.isin(self.parsing_map, list(label_ids)).astype(np.uint8) * 255

    def full_body_mask(self) -> np.ndarray:
        """Binary (0/255) mask of every non-background pixel (the full
        human silhouette, useful as a general foreground mask).
        """
        return np.where(self.parsing_map != 0, 255, 0).astype(np.uint8)

    def visualize(self) -> np.ndarray:
        """Render the parsing map as a colorized BGR image using the
        standard LIP palette, for debugging/QA purposes.
        """
        h, w = self.parsing_map.shape
        palette = np.array(LIP_PALETTE_BGR, dtype=np.uint8)
        return palette[self.parsing_map.reshape(-1)].reshape(h, w, 3)


class SCHPWrapper(BaseWrapper[HumanParsingInput, HumanParsingResult]):
    """Adapts `SCHPModel` for use by services/orchestrator code."""

    def preprocess(self, domain_input: HumanParsingInput) -> np.ndarray:
        image = domain_input.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                "SCHPWrapper expects an (H, W, 3) np.ndarray image",
                details={"wrapper": self.wrapper_name},
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if domain_input.color_format == "BGR":
            image = image[:, :, ::-1]  # BGR -> RGB (SCHP net expects RGB)
        return np.ascontiguousarray(image)

    def postprocess(self, raw_output: RawParsingOutput) -> HumanParsingResult:
        parsing_map = raw_output.parsing_map
        upper_mask = np.isin(
            parsing_map, list(UPPER_BODY_LABELS)
        ).astype(np.uint8) * 255
        lower_mask = np.isin(
            parsing_map, list(LOWER_BODY_LABELS)
        ).astype(np.uint8) * 255

        logger.debug(
            "SCHPWrapper produced parsing map {}x{} ({} unique labels).",
            parsing_map.shape[1],
            parsing_map.shape[0],
            len(np.unique(parsing_map)),
        )
        return HumanParsingResult(
            parsing_map=parsing_map,
            upper_body_mask=upper_mask,
            lower_body_mask=lower_mask,
        )
