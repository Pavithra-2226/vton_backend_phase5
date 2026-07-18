from __future__ import annotations

from typing import Any

import pytest

from vton_backend.config.settings import ModelConfig, PipelineSettings
from vton_backend.core.exceptions import (
    ModelAlreadyRegisteredError,
    ModelNotLoadedError,
    ModelNotRegisteredError,
    WrapperAlreadyRegisteredError,
    WrapperNotRegisteredError,
)
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.models.registry import ModelRegistry
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.orchestrator.pipeline_context import PipelineContext
from vton_backend.orchestrator.pipeline_orchestrator import PipelineOrchestrator
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.wrappers.base_wrapper import BaseWrapper
from vton_backend.wrappers.registry import WrapperRegistry


class DummyModel(BaseModel):
    """A minimal, fast, dependency-free BaseModel used only for tests."""

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="dummy", version="0.0.1", task="test", description="test model"
        )

    @property
    def required_dependencies(self) -> list:
        return []

    def _load_impl(self, checkpoint_info: CheckpointInfo, device) -> Any:
        return {"loaded": True}

    def _predict_impl(self, model_handle: Any, inputs: Any) -> Any:
        return {"echo": inputs}


class DummyWrapper(BaseWrapper):
    def preprocess(self, domain_input: Any) -> Any:
        return domain_input

    def postprocess(self, raw_output: Any) -> Any:
        return raw_output["echo"]


# --------------------------------------------------------------------------
# ModelRegistry
# --------------------------------------------------------------------------
def test_model_registry_register_and_create(
    device_manager, checkpoint_manager, tmp_path
) -> None:
    registry = ModelRegistry()
    registry.register("dummy", DummyModel)

    checkpoint_file = checkpoint_manager._path_manager.checkpoint_path_for(  # noqa: SLF001
        "dummy.pth"
    )
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_bytes(b"fake-weights")

    model_config = ModelConfig(name="dummy", checkpoint_filename="dummy.pth")
    model = registry.create(
        "dummy", model_config, device_manager, checkpoint_manager
    )

    assert isinstance(model, DummyModel)
    assert model.is_loaded is False


def test_model_registry_duplicate_registration_raises() -> None:
    registry = ModelRegistry()
    registry.register("dummy", DummyModel)
    with pytest.raises(ModelAlreadyRegisteredError):
        registry.register("dummy", DummyModel)


def test_model_registry_unknown_model_raises(device_manager, checkpoint_manager) -> None:
    registry = ModelRegistry()
    model_config = ModelConfig(name="nonexistent")
    with pytest.raises(ModelNotRegisteredError):
        registry.create("nonexistent", model_config, device_manager, checkpoint_manager)


# --------------------------------------------------------------------------
# BaseModel lifecycle
# --------------------------------------------------------------------------
def test_base_model_predict_before_load_raises(
    device_manager, checkpoint_manager
) -> None:
    model_config = ModelConfig(name="dummy", checkpoint_filename="dummy.pth")
    model = DummyModel(model_config, device_manager, checkpoint_manager)
    with pytest.raises(ModelNotLoadedError):
        model.predict({"x": 1})


def test_base_model_full_lifecycle(device_manager, checkpoint_manager) -> None:
    checkpoint_file = checkpoint_manager._path_manager.checkpoint_path_for(  # noqa: SLF001
        "dummy.pth"
    )
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_bytes(b"fake-weights")

    model_config = ModelConfig(name="dummy", checkpoint_filename="dummy.pth")
    model = DummyModel(model_config, device_manager, checkpoint_manager)

    with model as loaded_model:
        assert loaded_model.is_loaded
        result = loaded_model.predict({"x": 1})
        assert result == {"echo": {"x": 1}}

    assert model.is_loaded is False


# --------------------------------------------------------------------------
# WrapperRegistry
# --------------------------------------------------------------------------
def test_wrapper_registry_register_and_create(
    device_manager, checkpoint_manager
) -> None:
    checkpoint_file = checkpoint_manager._path_manager.checkpoint_path_for(  # noqa: SLF001
        "dummy.pth"
    )
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_bytes(b"fake-weights")

    model_config = ModelConfig(name="dummy", checkpoint_filename="dummy.pth")
    model = DummyModel(model_config, device_manager, checkpoint_manager)
    model.load()

    wrapper_registry = WrapperRegistry()
    wrapper_registry.register("dummy", DummyWrapper)
    wrapper = wrapper_registry.create("dummy", model)

    assert isinstance(wrapper, DummyWrapper)
    assert wrapper.run({"x": 42}) == {"x": 42}


def test_wrapper_registry_duplicate_registration_raises() -> None:
    registry = WrapperRegistry()
    registry.register("dummy", DummyWrapper)
    with pytest.raises(WrapperAlreadyRegisteredError):
        registry.register("dummy", DummyWrapper)


def test_wrapper_registry_unknown_wrapper_raises(
    device_manager, checkpoint_manager
) -> None:
    model_config = ModelConfig(name="dummy", checkpoint_filename="dummy.pth")
    model = DummyModel(model_config, device_manager, checkpoint_manager)
    registry = WrapperRegistry()
    with pytest.raises(WrapperNotRegisteredError):
        registry.create("nonexistent", model)


# --------------------------------------------------------------------------
# PipelineOrchestrator (end-to-end with dummy stage)
# --------------------------------------------------------------------------
def test_pipeline_orchestrator_runs_single_stage(
    settings, device_manager, checkpoint_manager
) -> None:
    checkpoint_file = checkpoint_manager._path_manager.checkpoint_path_for(  # noqa: SLF001
        "dummy.pth"
    )
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_bytes(b"fake-weights")

    from dataclasses import replace

    settings_with_dummy = replace(
        settings,
        models={
            **settings.models,
            "dummy": ModelConfig(name="dummy", checkpoint_filename="dummy.pth"),
        },
    )

    model_registry = ModelRegistry()
    model_registry.register("dummy", DummyModel)
    wrapper_registry = WrapperRegistry()
    wrapper_registry.register("dummy", DummyWrapper)

    model_manager = ModelManager(
        settings=settings_with_dummy,
        model_registry=model_registry,
        device_manager=device_manager,
        checkpoint_manager=checkpoint_manager,
        dependency_checker=DependencyChecker(),
    )

    orchestrator = PipelineOrchestrator(
        pipeline_settings=PipelineSettings(stage_order=("dummy",)),
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
    )
    orchestrator.register_stage_input_adapter(
        "dummy", lambda ctx: ctx.inputs["value"]
    )

    context = PipelineContext(request_id="test-req-1", inputs={"value": {"a": 1}})
    result_context = orchestrator.run(context)

    assert result_context.has_failures is False
    assert result_context.get_artifact("dummy") == {"a": 1}
    assert len(result_context.stage_results) == 1
    assert result_context.stage_results[0].success is True
