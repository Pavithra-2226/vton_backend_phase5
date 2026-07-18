"""
core/loaders/sam2_loader.py

SAM2 (Segment Anything 2) loader, used for identity/mask refinement
in the final pipeline stage. Runtime: PyTorch.
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class SAM2Loader(BaseLoader):
    """Loader for SAM2 image predictor."""

    def __init__(self):
        super().__init__(model_name="SAM2")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        checkpoint_path = settings.CHECKPOINT_PATHS["sam2"]["checkpoint"]

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"SAM2 checkpoint missing at {checkpoint_path}")

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        # build_sam2() resolves its config via Hydra against the config
        # module bundled inside the installed `sam2` package itself -- it
        # is NOT a filesystem path, so we pass the package-relative Hydra
        # config name here instead of our copied checkpoints/sam2/*.yaml
        # file (which build_sam2() never actually reads).
        model_cfg = "configs/sam2/sam2_hiera_l.yaml"

        sam2_model = build_sam2(model_cfg, str(checkpoint_path), device=str(device))
        return SAM2ImagePredictor(sam2_model)

    def _predict(self, model: Any, image, **kwargs) -> Any:
        """
        Args:
            image: RGB numpy array (H, W, 3).
            point_coords, point_labels, box: standard SAM2 prompt inputs.
            multimask_output: whether to return multiple candidate masks.

        Returns:
            dict with "masks", "scores", "logits" arrays.
        """
        model.set_image(image)
        masks, scores, logits = model.predict(
            point_coords=kwargs.get("point_coords"),
            point_labels=kwargs.get("point_labels"),
            box=kwargs.get("box"),
            multimask_output=kwargs.get("multimask_output", False),
        )
        return {"masks": masks, "scores": scores, "logits": logits}
