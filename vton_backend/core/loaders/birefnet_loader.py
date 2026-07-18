"""
core/loaders/birefnet_loader.py

BiRefNet foreground/background segmentation loader.

IMPORTANT - READ BEFORE MODIFYING:
BiRefNet's decoder depends on torchvision::deform_conv2d. The exported
birefnet.onnx (opset 19) loads fine but fails at inference time on
ONNX Runtime CPU with:

    NOT_IMPLEMENTED: Could not find an implementation for DeformConv(19)

Because of this, BiRefNet is deliberately loaded via PyTorch/HuggingFace
`transformers`, NOT ONNX Runtime. Do not point this loader at
birefnet.onnx and do not attempt to reconvert or modify the model
architecture -- keep the official HuggingFace implementation unchanged.
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from vton_backend.config.settings import Settings
from vton_backend.models.birefnet_model import RawMatteOutput
settings = Settings()

logger = logging.getLogger(__name__)


class BiRefNetLoader(BaseLoader):
    """Loader for BiRefNet, run via PyTorch (never ONNX Runtime)."""

    def __init__(self):
        super().__init__(model_name="BiRefNet")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        from transformers import AutoModelForImageSegmentation

        repo_dir = settings.CHECKPOINT_PATHS["birefnet"]["hf_repo_dir"]
        safetensors_path = settings.CHECKPOINT_PATHS["birefnet"]["safetensors"]
        config_path = settings.CHECKPOINT_PATHS["birefnet"]["config"]

        if not safetensors_path.exists():
            raise FileNotFoundError(
                f"BiRefNet checkpoint not found at {safetensors_path}"
            )

        if not config_path.exists():
            raise FileNotFoundError(
                f"BiRefNet config.json not found at {config_path}"
            )

        logger.debug("BiRefNet: calling from_pretrained (offline mode)...")

        model = AutoModelForImageSegmentation.from_pretrained(
            str(repo_dir),
            trust_remote_code=True,
            local_files_only=True,
        )

        logger.debug("BiRefNet: from_pretrained returned.")

        model.to(device)

        logger.debug("BiRefNet: model.to(device) returned.")

        model.eval()

        logger.debug("BiRefNet: model.eval() returned.")

        return model

    def _predict(self, model: Any, image, input_size=(1024, 1024), **kwargs) -> Any:
        """
        Args:
            image: RGB PIL.Image or numpy array (H, W, 3), uint8.
            input_size: (H, W) BiRefNet was trained/exported for.

        Returns:
            2D numpy float32 array in [0, 1], the foreground alpha matte,
            resized back to the original image's (H, W).
        """
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import transforms

        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")

        original_size = pil_image.size[::-1]  # (H, W)

        transform = transforms.Compose(
            [
                transforms.Resize(input_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        tensor = transform(pil_image).unsqueeze(0).to(self._device)

        # BiRefNet's weights may be loaded in fp16 (Half) -- match the
        # input tensor's dtype to whatever the model's parameters actually
        # are, so conv2d doesn't see a float32/float16 mismatch.
        model_dtype = next(model.parameters()).dtype
        tensor = tensor.to(model_dtype)

        with torch.no_grad():
            outputs = model(tensor)
            pred = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
            mask = pred.sigmoid().squeeze().cpu()

        mask_pil = transforms.ToPILImage()(mask).resize(
            (original_size[1], original_size[0]), Image.BILINEAR
        )
        return np.asarray(mask_pil, dtype=np.float32) / 255.0
        return RawMatteOutput(matte=mask_array)