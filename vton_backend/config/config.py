"""Configuration loader: merges YAML files + environment variables into a
strongly-typed, immutable `Settings` object.

Precedence (low -> high):
    1. `config/default.yaml`
    2. `config/{environment}.yaml` (optional, e.g. config/production.yaml)
    3. Environment variables prefixed with `VTON_` (double-underscore
       delimited for nesting, e.g. `VTON_APP__PORT=9000`)
    4. Explicit overrides passed to `ConfigLoader.load(overrides=...)`

No module-level mutable globals are used. Callers that want a
process-wide cached instance should use `get_settings()`, which relies on
`functools.lru_cache` (a controlled, explicit caching mechanism — not an
ad-hoc global).
"""

from __future__ import annotations

import os
from dataclasses import fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from vton_backend.core.constants import Environment, LogLevel
from vton_backend.core.exceptions import ConfigFileNotFoundError, ConfigValidationError
from vton_backend.config.settings import (
    AppSettings,
    DeviceSettings,
    DownloadSettings,
    GarmentProcessingSettings,
    IdentityRefinementSettings,
    LoggingSettings,
    ModelConfig,
    PathSettings,
    PipelineSettings,
    Settings,
    ValidationSettings,
)

_ENV_PREFIX = "VTON_"
_ENV_NESTED_DELIMITER = "__"


class ConfigLoader:
    """Loads and merges configuration from YAML + environment variables.

    Usage:
        loader = ConfigLoader(config_dir=Path("config"))
        settings = loader.load()
    """

    def __init__(self, config_dir: Path, base_dir: Optional[Path] = None) -> None:
        """
        Args:
            config_dir: Directory containing `default.yaml` and optional
                environment-specific YAML overrides.
            base_dir: Project root used to resolve relative paths in
                `PathSettings`. Defaults to `config_dir.parent`.
        """
        self._config_dir = config_dir
        self._base_dir = base_dir or config_dir.parent

    def load(
        self,
        *,
        environment: Optional[str] = None,
        overrides: Optional[dict[str, Any]] = None,
    ) -> Settings:
        """Build a fully-resolved `Settings` instance.

        Args:
            environment: Explicit environment name. Falls back to the
                `VTON_APP__ENVIRONMENT` env var, then to the value in
                default.yaml, then to "development".
            overrides: Highest-precedence dict, deep-merged last. Useful for
                tests (`loader.load(overrides={"app": {"port": 0}})`).
        """
        merged = self._load_yaml_layer("default.yaml", required=True)
        print("AFTER LOAD YAML")
        print(merged["models"]["schp_human_parsing"])
        env_name = (
            environment
            or os.environ.get(f"{_ENV_PREFIX}APP__ENVIRONMENT")
            or merged.get("app", {}).get("environment", "development")
        )
        env_layer = self._load_yaml_layer(f"{env_name}.yaml", required=False)
        merged = self._deep_merge(merged, env_layer)

        env_var_layer = self._parse_env_vars()
        merged = self._deep_merge(merged, env_var_layer)

        if overrides:
            merged = self._deep_merge(merged, overrides)

        return self._build_settings(merged)

    # ------------------------------------------------------------------
    # YAML loading
    # ------------------------------------------------------------------
    def _load_yaml_layer(self, filename: str, *, required: bool) -> dict[str, Any]:
        path = self._config_dir / filename
        if not path.exists():
            if required:
                raise ConfigFileNotFoundError(
                    f"Required configuration file not found: {path}",
                    details={"path": str(path)},
                )
            return {}

        try:
            with path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise ConfigValidationError(
                f"Failed to parse YAML config file: {path}",
                details={"path": str(path), "error": str(exc)},
            ) from exc
        if not isinstance(data, dict):
            raise ConfigValidationError(
                f"Top-level YAML content must be a mapping in: {path}",
                details={"path": str(path)},
            )
        return data

    # ------------------------------------------------------------------
    # Environment variable parsing
    # ------------------------------------------------------------------
    def _parse_env_vars(self) -> dict[str, Any]:
        """Parse `VTON_SECTION__KEY=value` style env vars into a nested dict."""
        result: dict[str, Any] = {}
        for raw_key, raw_value in os.environ.items():
            if not raw_key.startswith(_ENV_PREFIX):
                continue
            path_parts = raw_key[len(_ENV_PREFIX):].lower().split(
                _ENV_NESTED_DELIMITER
            )
            self._assign_nested(result, path_parts, self._coerce_env_value(raw_value))
        return result

    @staticmethod
    def _coerce_env_value(value: str) -> Any:
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value

    @staticmethod
    def _assign_nested(target: dict[str, Any], path_parts: list[str], value: Any) -> None:
        cursor = target
        for part in path_parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                # A scalar already occupies this path — env var wins by
                # replacing it with a nested dict.
                cursor = {}
        cursor[path_parts[-1]] = value

    # ------------------------------------------------------------------
    # Merging
    # ------------------------------------------------------------------
    @classmethod
    def _deep_merge(cls, base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for key, value in overlay.items():
            if (
                key in merged
                and isinstance(merged[key], dict)
                and isinstance(value, dict)
            ):
                merged[key] = cls._deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    # ------------------------------------------------------------------
    # Settings construction
    # ------------------------------------------------------------------
    def _build_settings(self, data: dict[str, Any]) -> Settings:
        try:
            app_data = data.get("app", {})
            app_settings = AppSettings(
                name=app_data.get("name", AppSettings.name),
                environment=Environment(app_data.get("environment", "development")),
                debug=bool(app_data.get("debug", True)),
                host=app_data.get("host", AppSettings.host),
                port=int(app_data.get("port", AppSettings.port)),
                workers=int(app_data.get("workers", AppSettings.workers)),
                cors_origins=tuple(app_data.get("cors_origins", ["*"])),
            )

            paths_data = data.get("paths", {})
            base_dir = (self._base_dir / paths_data.get("base_dir", ".")).resolve()
            path_settings = PathSettings(
                base_dir=base_dir,
                data_dir=paths_data.get("data_dir", PathSettings.data_dir),
                checkpoints_dir=paths_data.get(
                    "checkpoints_dir", PathSettings.checkpoints_dir
                ),
                logs_dir=paths_data.get("logs_dir", PathSettings.logs_dir),
                temp_dir=paths_data.get("temp_dir", PathSettings.temp_dir),
                outputs_dir=paths_data.get("outputs_dir", PathSettings.outputs_dir),
                cache_dir=paths_data.get("cache_dir", PathSettings.cache_dir),
            )

            logging_data = data.get("logging", {})
            logging_settings = LoggingSettings(
                console_level=LogLevel(logging_data.get("console_level", "INFO")),
                file_level=LogLevel(logging_data.get("file_level", "DEBUG")),
                enable_file_logging=bool(
                    logging_data.get("enable_file_logging", True)
                ),
                json_logs=bool(logging_data.get("json_logs", False)),
            )

            device_data = data.get("device", {})
            device_settings = DeviceSettings(
                preferred=device_data.get("preferred", "auto"),
                allow_cpu_fallback=bool(
                    device_data.get("allow_cpu_fallback", True)
                ),
                gpu_memory_fraction=float(
                    device_data.get("gpu_memory_fraction", 0.9)
                ),
                min_required_vram_mb=int(
                    device_data.get("min_required_vram_mb", 4096)
                ),
                cuda_device_index=int(device_data.get("cuda_device_index", 0)),
            )

            validation_data = data.get("validation", {})
            validation_settings = ValidationSettings(
                max_image_size_bytes=int(
                    validation_data.get("max_image_size_bytes", 20 * 1024 * 1024)
                ),
                min_image_dimension_px=int(
                    validation_data.get("min_image_dimension_px", 64)
                ),
                max_image_dimension_px=int(
                    validation_data.get("max_image_dimension_px", 8192)
                ),
                allowed_image_extensions=tuple(
                    validation_data.get(
                        "allowed_image_extensions",
                        [".jpg", ".jpeg", ".png", ".webp", ".bmp"],
                    )
                ),
            )

            downloads_data = data.get("downloads", {})
            download_settings = DownloadSettings(
                max_retries=int(downloads_data.get("max_retries", 3)),
                retry_backoff_seconds=float(
                    downloads_data.get("retry_backoff_seconds", 2.0)
                ),
                chunk_size_bytes=int(
                    downloads_data.get("chunk_size_bytes", 1024 * 1024)
                ),
                verify_checksum=bool(downloads_data.get("verify_checksum", True)),
            )
            print("=" * 60)
            print("RAW YAML VALUE:")
            print(data["models"]["schp_human_parsing"])
            print(data["models"]["schp_human_parsing"]["checkpoint_filename"])
            print("=" * 60)
            models_data = data.get("models", {})
            model_configs: dict[str, ModelConfig] = {}
            for model_name, model_block in models_data.items():
                model_block = model_block or {}
                model_configs[model_name] = ModelConfig(
                    name=model_name,
                    enabled=bool(model_block.get("enabled", True)),
                    checkpoint_filename=model_block.get("checkpoint_filename", ""),
                    checkpoint_subdir=model_block.get("checkpoint_subdir", model_name), 
                    checkpoint_url=model_block.get("checkpoint_url", ""),
                    checkpoint_sha256=model_block.get("checkpoint_sha256", ""),
                    device=model_block.get("device", "auto"),
                    extra_params=dict(model_block.get("extra_params", {})),
                )

            pipeline_data = data.get("pipeline", {})
            pipeline_settings = PipelineSettings(
                stage_order=tuple(pipeline_data.get("stage_order", [])),
                fail_fast=bool(pipeline_data.get("fail_fast", True)),
                max_parallel_stages=int(
                    pipeline_data.get("max_parallel_stages", 1)
                ),
            )

            garment_data = data.get("garment_processing", {})
            garment_settings = GarmentProcessingSettings(
                target_width=int(
                    garment_data.get(
                        "target_width", GarmentProcessingSettings.target_width
                    )
                ),
                target_height=int(
                    garment_data.get(
                        "target_height", GarmentProcessingSettings.target_height
                    )
                ),
                mask_threshold=float(
                    garment_data.get(
                        "mask_threshold", GarmentProcessingSettings.mask_threshold
                    )
                ),
                min_mask_coverage_ratio=float(
                    garment_data.get(
                        "min_mask_coverage_ratio",
                        GarmentProcessingSettings.min_mask_coverage_ratio,
                    )
                ),
                max_mask_coverage_ratio=float(
                    garment_data.get(
                        "max_mask_coverage_ratio",
                        GarmentProcessingSettings.max_mask_coverage_ratio,
                    )
                ),
                min_dimension_px=int(
                    garment_data.get(
                        "min_dimension_px",
                        GarmentProcessingSettings.min_dimension_px,
                    )
                ),
            )

            identity_data = data.get("identity_refinement", {})
            identity_settings = IdentityRefinementSettings(
                face_margin_ratio=float(
                    identity_data.get(
                        "face_margin_ratio",
                        IdentityRefinementSettings.face_margin_ratio,
                    )
                ),
                hair_margin_ratio=float(
                    identity_data.get(
                        "hair_margin_ratio",
                        IdentityRefinementSettings.hair_margin_ratio,
                    )
                ),
                feather_px=int(
                    identity_data.get(
                        "feather_px", IdentityRefinementSettings.feather_px
                    )
                ),
            )

            return Settings(
                app=app_settings,
                paths=path_settings,
                logging=logging_settings,
                device=device_settings,
                validation=validation_settings,
                downloads=download_settings,
                models=model_configs,
                pipeline=pipeline_settings,
                garment_processing=garment_settings,
                identity_refinement=identity_settings,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ConfigValidationError(
                f"Failed to build Settings from merged configuration: {exc}",
                details={"error": str(exc)},
            ) from exc


@lru_cache(maxsize=1)
def get_settings(config_dir: Optional[str] = None) -> Settings:
    """Process-wide cached Settings accessor.

    Args:
        config_dir: Optional override for the config directory (mainly for
            tests). Once cached, subsequent calls with a *different*
            `config_dir` still return the first cached value within the same
            process — call `get_settings.cache_clear()` between tests that
            need a fresh load.
    """
    resolved_config_dir = Path(config_dir) if config_dir else Path(__file__).parent
    loader = ConfigLoader(config_dir=resolved_config_dir)
    return loader.load()
