"""
core/loaders/densepose_loader.py

DensePose loader (Detectron2 / PyTorch runtime).
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class DensePoseLoader(BaseLoader):
    """Loader for DensePose dense human-body surface correspondence estimation."""

    def __init__(self):
        super().__init__(model_name="DensePose")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        config_path = settings.CHECKPOINT_PATHS["densepose"]["config_yaml"]
        weights_path = settings.CHECKPOINT_PATHS["densepose"]["weights"]

        if not config_path.exists():
            raise FileNotFoundError(f"DensePose config not found at {config_path}")
        if not weights_path.exists():
            raise FileNotFoundError(f"DensePose weights not found at {weights_path}")

        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor

        try:
            from densepose import add_densepose_config
        except ImportError as exc:
            raise ImportError(
                "The 'densepose' package (Detectron2's projects/DensePose) is "
                "required but not installed."
            ) from exc

        cfg = get_cfg()
        add_densepose_config(cfg)
        cfg.merge_from_file(str(config_path))
        cfg.MODEL.WEIGHTS = str(weights_path)
        cfg.MODEL.DEVICE = "cuda" if device.type == "cuda" else "cpu"
        cfg.freeze()

        return DefaultPredictor(cfg)

    def _predict(self, model: Any, image, **kwargs) -> Any:
        """
        Args:
            image: BGR numpy array (H, W, 3), as expected by Detectron2's
                   DefaultPredictor (it applies its own preprocessing).

        Returns:
            Detectron2 model output dict, including `pred_densepose`
            (IUV / UV coordinate predictions per detected instance).
        """
        return model(image)
