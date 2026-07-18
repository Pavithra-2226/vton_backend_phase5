from __future__ import annotations

import os
from pathlib import Path

import pytest

from vton_backend.config.config import ConfigLoader
from vton_backend.core.constants import Environment
from vton_backend.core.exceptions import ConfigFileNotFoundError


def test_loads_default_yaml(config_dir: Path, tmp_path: Path) -> None:
    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)
    settings = loader.load()

    assert settings.app.name == "ai-virtual-tryon-backend"
    assert settings.app.environment == Environment.DEVELOPMENT
    assert "insightface" in settings.models
    assert settings.pipeline.stage_order[0] == "insightface"


def test_raises_when_default_yaml_missing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_config"
    empty_dir.mkdir()
    loader = ConfigLoader(config_dir=empty_dir, base_dir=tmp_path)

    with pytest.raises(ConfigFileNotFoundError):
        loader.load()


def test_env_var_override(config_dir: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VTON_APP__PORT", "9999")
    monkeypatch.setenv("VTON_APP__DEBUG", "false")

    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)
    settings = loader.load()

    assert settings.app.port == 9999
    assert settings.app.debug is False


def test_explicit_overrides_take_highest_precedence(
    config_dir: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("VTON_APP__PORT", "9999")
    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)

    settings = loader.load(overrides={"app": {"port": 1234}})

    assert settings.app.port == 1234


def test_paths_resolved_relative_to_base_dir(config_dir: Path, tmp_path: Path) -> None:
    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)
    settings = loader.load()

    assert settings.paths.base_dir == tmp_path.resolve()
    assert settings.paths.checkpoints_path == (tmp_path / "checkpoints").resolve()


def test_model_config_parsed_for_every_model(config_dir: Path, tmp_path: Path) -> None:
    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)
    settings = loader.load()

    expected_models = {
        "insightface",
        "dwpose",
        "instantid",
        "schp_human_parsing",
        "densepose",
        "birefnet",
        "idm_vton",
        "sam2",
    }
    assert expected_models.issubset(set(settings.models.keys()))
    for model_config in settings.models.values():
        assert model_config.device == "auto"
