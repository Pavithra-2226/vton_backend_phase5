"""Global, immutable constants for the Virtual Try-On backend.

Only truly static, environment-independent values belong here. Anything that
can vary per-deployment (paths, hosts, ports, thresholds) belongs in
`config/settings.py` instead.
"""

from __future__ import annotations

from enum import Enum
from typing import Final


# --------------------------------------------------------------------------
# Project metadata
# --------------------------------------------------------------------------
PROJECT_NAME: Final[str] = "ai-virtual-tryon-backend"
API_VERSION: Final[str] = "v1"
API_PREFIX: Final[str] = f"/api/{API_VERSION}"


# --------------------------------------------------------------------------
# Supported model identifiers
# --------------------------------------------------------------------------
class ModelName(str, Enum):
    """Canonical identifiers for every model in the try-on pipeline.

    Adding a new model to the system means adding a new member here plus a
    registration call — no existing code is modified (Open/Closed).
    """

    INSIGHTFACE = "insightface"
    DWPOSE = "dwpose"
    INSTANTID = "instantid"
    SCHP_HUMAN_PARSING = "schp_human_parsing"
    DENSEPOSE = "densepose"
    BIREFNET = "birefnet"
    IDM_VTON = "idm_vton"
    SAM2 = "sam2"


class ModelTask(str, Enum):
    """High-level task category each model performs."""

    FACE_ANALYSIS = "face_analysis"
    FACE_IDENTITY = "face_identity"
    POSE_ESTIMATION = "pose_estimation"
    HUMAN_PARSING = "human_parsing"
    DENSE_POSE_ESTIMATION = "dense_pose_estimation"
    BACKGROUND_REMOVAL = "background_removal"
    VIRTUAL_TRY_ON = "virtual_try_on"
    SEGMENTATION = "segmentation"


# --------------------------------------------------------------------------
# Device / hardware
# --------------------------------------------------------------------------
class DeviceType(str, Enum):
    CUDA = "cuda"
    CPU = "cpu"
    MPS = "mps"
    AUTO = "auto"


DEFAULT_GPU_MEMORY_FRACTION: Final[float] = 0.9
MIN_REQUIRED_VRAM_MB: Final[int] = 4096

# --------------------------------------------------------------------------
# File / image constraints
# --------------------------------------------------------------------------
ALLOWED_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
)
ALLOWED_IMAGE_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/webp", "image/bmp"}
)
MAX_IMAGE_SIZE_BYTES: Final[int] = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIMENSION_PX: Final[int] = 64
MAX_IMAGE_DIMENSION_PX: Final[int] = 8192

ALLOWED_CHECKPOINT_EXTENSIONS: Final[frozenset[str]] = frozenset(
    # ".pkl" added in Phase 3 for Detectron2/DensePose model-zoo weights,
    # which are distributed in Python pickle format.
    {".pth", ".pt", ".onnx", ".safetensors", ".bin", ".ckpt", ".pkl"}
)

# --------------------------------------------------------------------------
# Checkpoint / download
# --------------------------------------------------------------------------
DOWNLOAD_CHUNK_SIZE_BYTES: Final[int] = 1024 * 1024  # 1 MB
DOWNLOAD_MAX_RETRIES: Final[int] = 3
DOWNLOAD_RETRY_BACKOFF_SECONDS: Final[float] = 2.0
CHECKPOINT_HASH_ALGORITHM: Final[str] = "sha256"

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


DEFAULT_LOG_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)
LOG_ROTATION_SIZE: Final[str] = "50 MB"
LOG_RETENTION_DAYS: Final[str] = "14 days"

# --------------------------------------------------------------------------
# Pipeline stage ordering (default virtual try-on pipeline)
# --------------------------------------------------------------------------
# As of Phase 5, SAM2 is implemented and appended as the final refinement
# stage. No earlier stage's position changes.
DEFAULT_PIPELINE_STAGE_ORDER: Final[tuple[str, ...]] = (
    ModelName.INSIGHTFACE.value,
    ModelName.DWPOSE.value,
    ModelName.INSTANTID.value,
    ModelName.DENSEPOSE.value,
    ModelName.SCHP_HUMAN_PARSING.value,
    ModelName.BIREFNET.value,
    ModelName.IDM_VTON.value,
    ModelName.SAM2.value,
)

# --------------------------------------------------------------------------
# Garment processing (Phase 4)
# --------------------------------------------------------------------------
GARMENT_CATEGORIES: Final[tuple[str, ...]] = ("upper_body", "lower_body", "dresses")
DEFAULT_GARMENT_TARGET_WIDTH: Final[int] = 768
DEFAULT_GARMENT_TARGET_HEIGHT: Final[int] = 1024
DEFAULT_GARMENT_MASK_THRESHOLD: Final[float] = 0.5
DEFAULT_GARMENT_MIN_MASK_COVERAGE_RATIO: Final[float] = 0.03
DEFAULT_GARMENT_MAX_MASK_COVERAGE_RATIO: Final[float] = 0.98
DEFAULT_GARMENT_MIN_DIMENSION_PX: Final[int] = 128

# --------------------------------------------------------------------------
# Virtual try-on (Phase 4)
# --------------------------------------------------------------------------
DEFAULT_TRYON_OUTPUT_WIDTH: Final[int] = 768
DEFAULT_TRYON_OUTPUT_HEIGHT: Final[int] = 1024
DEFAULT_TRYON_MASK_DILATION_PX: Final[int] = 15

# --------------------------------------------------------------------------
# SAM2 / identity refinement (Phase 5)
# --------------------------------------------------------------------------
DEFAULT_SAM2_MODEL_CFG: Final[str] = "sam2_hiera_l.yaml"
DEFAULT_SAM2_MULTIMASK_OUTPUT: Final[bool] = False
DEFAULT_IDENTITY_FACE_MARGIN_RATIO: Final[float] = 0.25
DEFAULT_IDENTITY_HAIR_MARGIN_RATIO: Final[float] = 0.6
DEFAULT_IDENTITY_FEATHER_PX: Final[int] = 21

# --------------------------------------------------------------------------
# Environment names
# --------------------------------------------------------------------------
class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"
