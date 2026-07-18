"""Typed configuration schema for the Virtual Try-On backend.

These dataclasses define the SHAPE of configuration. They contain no I/O —
loading/parsing/merging YAML + env vars is the responsibility of
`config/config.py::ConfigLoader`. Keeping schema and loading separate follows
the Single Responsibility Principle and makes the schema trivially unit
testable and reusable (e.g. for generating JSON schema / docs later).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from vton_backend.core.constants import (
    DEFAULT_GARMENT_MASK_THRESHOLD,
    DEFAULT_GARMENT_MAX_MASK_COVERAGE_RATIO,
    DEFAULT_GARMENT_MIN_DIMENSION_PX,
    DEFAULT_GARMENT_MIN_MASK_COVERAGE_RATIO,
    DEFAULT_GARMENT_TARGET_HEIGHT,
    DEFAULT_GARMENT_TARGET_WIDTH,
    DEFAULT_IDENTITY_FACE_MARGIN_RATIO,
    DEFAULT_IDENTITY_FEATHER_PX,
    DEFAULT_IDENTITY_HAIR_MARGIN_RATIO,
    Environment,
    LogLevel,
)


@dataclass(frozen=True, slots=True)
class AppSettings:
    name: str = "ai-virtual-tryon-backend"
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    cors_origins: tuple[str, ...] = ("*",)


@dataclass(frozen=True, slots=True)
class PathSettings:
    """All filesystem locations used by the application.

    `base_dir` is resolved to an absolute path at load time; every other
    directory is stored relative to it and exposed as an absolute,
    already-resolved `Path` via properties, so downstream code never
    concatenates path strings manually.
    """
    base_dir: Path = field(
    default_factory=lambda: Path(__file__).resolve().parents[2]   
    )
    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    temp_dir: str = "temp"
    outputs_dir: str = "outputs"
    cache_dir: str = "cache"

    @property
    def data_path(self) -> Path:
        return self.base_dir / self.data_dir

    @property
    def checkpoints_path(self) -> Path:
        return self.base_dir / self.checkpoints_dir

    @property
    def logs_path(self) -> Path:
        return self.base_dir / self.logs_dir

    @property
    def temp_path(self) -> Path:
        return self.base_dir / self.temp_dir

    @property
    def outputs_path(self) -> Path:
        return self.base_dir / self.outputs_dir

    @property
    def cache_path(self) -> Path:
        return self.base_dir / self.cache_dir

    def all_paths(self) -> tuple[Path, ...]:
        return (
            self.data_path,
            self.checkpoints_path,
            self.logs_path,
            self.temp_path,
            self.outputs_path,
            self.cache_path,
        )


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    console_level: LogLevel = LogLevel.INFO
    file_level: LogLevel = LogLevel.DEBUG
    enable_file_logging: bool = True
    json_logs: bool = False


@dataclass(frozen=True, slots=True)
class DeviceSettings:
    preferred: str = "auto"  # auto | cuda | cpu | mps
    allow_cpu_fallback: bool = True
    gpu_memory_fraction: float = 0.9
    min_required_vram_mb: int = 4096
    cuda_device_index: int = 0


@dataclass(frozen=True, slots=True)
class ValidationSettings:
    max_image_size_bytes: int = 20 * 1024 * 1024
    min_image_dimension_px: int = 64
    max_image_dimension_px: int = 8192
    allowed_image_extensions: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
    )


@dataclass(frozen=True, slots=True)
class DownloadSettings:
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    chunk_size_bytes: int = 1024 * 1024
    verify_checksum: bool = True


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Per-model configuration block.

    One instance of this is created per entry under `models:` in YAML. This
    is the ONLY dataclass a new model integration needs to populate — no
    other schema changes are required to onboard a new model.
    """

    name: str
    enabled: bool = True
    checkpoint_filename: str = ""
    checkpoint_subdir: str = ""
    checkpoint_url: str = ""
    checkpoint_sha256: str = ""
    device: str = "auto"
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    stage_order: tuple[str, ...] = ()
    fail_fast: bool = True
    max_parallel_stages: int = 1


@dataclass(frozen=True, slots=True)
class GarmentProcessingSettings:
    """Configuration for `garment_processor.GarmentProcessor` (Phase 4):
    target canvas size and quality-validation thresholds applied to every
    garment image before it is fed to IDM-VTON as IP-Adapter conditioning.
    """

    target_width: int = DEFAULT_GARMENT_TARGET_WIDTH
    target_height: int = DEFAULT_GARMENT_TARGET_HEIGHT
    mask_threshold: float = DEFAULT_GARMENT_MASK_THRESHOLD
    min_mask_coverage_ratio: float = DEFAULT_GARMENT_MIN_MASK_COVERAGE_RATIO
    max_mask_coverage_ratio: float = DEFAULT_GARMENT_MAX_MASK_COVERAGE_RATIO
    min_dimension_px: int = DEFAULT_GARMENT_MIN_DIMENSION_PX


@dataclass(frozen=True, slots=True)
class IdentityRefinementSettings:
    """Configuration for `identity_refinement_service.IdentityRefinementService`
    (Phase 5): how generously SAM2's face/hair prompt boxes are expanded
    from the InsightFace face bounding box, and how strongly composited
    region edges are feathered.
    """

    face_margin_ratio: float = DEFAULT_IDENTITY_FACE_MARGIN_RATIO
    hair_margin_ratio: float = DEFAULT_IDENTITY_HAIR_MARGIN_RATIO
    feather_px: int = DEFAULT_IDENTITY_FEATHER_PX


@dataclass(frozen=True, slots=True)
class Settings:
    """Root configuration object — the single object passed around the app."""

    app: AppSettings = field(default_factory=AppSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    device: DeviceSettings = field(default_factory=DeviceSettings)
    validation: ValidationSettings = field(default_factory=ValidationSettings)
    downloads: DownloadSettings = field(default_factory=DownloadSettings)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    garment_processing: GarmentProcessingSettings = field(
        default_factory=GarmentProcessingSettings
    )
    identity_refinement: IdentityRefinementSettings = field(
        default_factory=IdentityRefinementSettings
    )
    CHECKPOINT_PATHS: dict = field(
        default_factory=lambda: CHECKPOINT_PATHS
    )
    ONNX_RUNTIME_SETTINGS: dict = field(
        default_factory=lambda: ONNX_RUNTIME_SETTINGS
    )


    def get_model_config(self, model_name: str) -> Optional[ModelConfig]:
        return self.models.get(model_name)

    def is_production(self) -> bool:
        return self.app.environment == Environment.PRODUCTION
# ============================================================================
# HAIRA MODEL CHECKPOINT SETTINGS
# ============================================================================

import os

BASE_CHECKPOINT_DIR: Path = Path(
    os.environ.get(
        "HAIRA_CHECKPOINT_DIR",
        str(PathSettings().checkpoints_path)
    )
).resolve()

CHECKPOINT_PATHS = {
    "birefnet": {
        "safetensors": BASE_CHECKPOINT_DIR / "birefnet" / "model.safetensors",
        "config": BASE_CHECKPOINT_DIR / "birefnet" / "config.json",
        "hf_repo_dir": BASE_CHECKPOINT_DIR / "birefnet",
    },

    "densepose": {
        "config_yaml": BASE_CHECKPOINT_DIR / "densepose" / "densepose_rcnn_R_50_FPN_s1x.yaml",
        "weights": BASE_CHECKPOINT_DIR / "densepose" / "densepose_r50_fpn.pkl",
    },

    "dwpose": {
        "pose_onnx": BASE_CHECKPOINT_DIR / "dwpose" / "dw-ll_ucoco_384.onnx",
        "detector_onnx": BASE_CHECKPOINT_DIR / "dwpose" / "yolox_l.onnx",
    },

    "insightface": {
        "detection_onnx": BASE_CHECKPOINT_DIR / "insightface" / "det_10g.onnx",
        "recognition_onnx": BASE_CHECKPOINT_DIR / "insightface" / "w600k_r50.onnx",
    },

    "schp": {
        "onnx": BASE_CHECKPOINT_DIR / "schp" / "schp_lip.onnx",
    },

    "sam2": {
        "checkpoint": BASE_CHECKPOINT_DIR / "sam2" / "sam2_hiera_large.pt",
        "config_yaml": BASE_CHECKPOINT_DIR / "sam2" / "sam2_hiera_l.yaml",
    },

    "instantid": {
        "ip_adapter": BASE_CHECKPOINT_DIR / "instantid" / "instantid-ip-adapter.bin",
    },

    "idm_vton": {
        "ip_adapter": BASE_CHECKPOINT_DIR / "idm_vton" / "idm_vton_ip_adapter.bin",
    },
}

ONNX_RUNTIME_SETTINGS = {
    "intra_op_num_threads": int(
        os.environ.get("HAIRA_ORT_THREADS", "4")
    ),
    "graph_optimization_level": os.environ.get(
        "HAIRA_ORT_OPT_LEVEL",
        "ORT_ENABLE_ALL",
    ),
}

FORCE_DEVICE = os.environ.get(
    "HAIRA_FORCE_DEVICE",
    "auto",
)

LOG_LEVEL = os.environ.get(
    "HAIRA_LOG_LEVEL",
    "INFO",
)