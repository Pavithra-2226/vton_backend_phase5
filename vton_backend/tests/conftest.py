"""Shared pytest fixtures for the test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from vton_backend.config.config import ConfigLoader
from vton_backend.config.settings import Settings
from vton_backend.utils.checkpoint_manager import CheckpointManager
from vton_backend.utils.device_manager import DeviceManager
from vton_backend.utils.download_manager import DownloadManager
from vton_backend.utils.path_manager import PathManager


@pytest.fixture()
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture()
def config_dir(project_root: Path) -> Path:
    return project_root / "config"


@pytest.fixture()
def settings(config_dir: Path, tmp_path: Path) -> Settings:
    loader = ConfigLoader(config_dir=config_dir, base_dir=tmp_path)
    return loader.load(overrides={"logging": {"enable_file_logging": False}})


@pytest.fixture()
def path_manager(settings: Settings) -> PathManager:
    manager = PathManager(settings.paths)
    manager.ensure_directories()
    return manager


@pytest.fixture()
def device_manager(settings: Settings) -> DeviceManager:
    return DeviceManager(settings.device)


@pytest.fixture()
def download_manager(settings: Settings) -> DownloadManager:
    return DownloadManager(settings.downloads)


@pytest.fixture()
def checkpoint_manager(
    path_manager: PathManager, download_manager: DownloadManager
) -> CheckpointManager:
    return CheckpointManager(path_manager, download_manager)
