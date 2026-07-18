"""Tests for the end-to-end pipeline configuration and
`PipelineOrchestrator` behaviour across the full (8-stage) default stage
order, including the "idm_vton" (Phase 4) and "sam2" (Phase 5) stages.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from vton_backend.config.settings import ModelConfig, PipelineSettings, Settings
from vton_backend.core.constants import DEFAULT_PIPELINE_STAGE_ORDER, ModelName
from vton_backend.core.exceptions import PipelineStageError
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.models.registry import ModelRegistry
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.orchestrator.pipeline_context import PipelineContext
from vton_backend.orchestrator.pipeline_orchestrator import PipelineOrchestrator
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.wrappers.base_wrapper import BaseWrapper
from vton_backend.wrappers.registry import WrapperRegistry


# --------------------------------------------------------------------------
# Default configuration: stage order + model registration sanity
# --------------------------------------------------------------------------
class TestDefaultPipelineConfiguration:
    def test_default_stage_order_matches_phase5_specification(self) -> None:
        assert DEFAULT_PIPELINE_STAGE_ORDER == (
            "insightface",
            "dwpose",
            "instantid",
            "densepose",
            "schp_human_parsing",
            "birefnet",
            "idm_vton",
            "sam2",
        )

    def test_default_stage_order_includes_sam2_as_final_stage(self) -> None:
        assert DEFAULT_PIPELINE_STAGE_ORDER[-1] == ModelName.SAM2.value

    def test_idm_vton_present_in_model_name_enum(self) -> None:
        assert ModelName.IDM_VTON.value == "idm_vton"

    def test_loaded_settings_pipeline_stage_order_matches_constant(
        self, settings: Settings
    ) -> None:
        assert settings.pipeline.stage_order == DEFAULT_PIPELINE_STAGE_ORDER

    def test_loaded_settings_idm_vton_model_config_present_and_enabled(
        self, settings: Settings
    ) -> None:
        idm_vton_config = settings.get_model_config("idm_vton")
        assert idm_vton_config is not None
        assert idm_vton_config.enabled is True
        assert idm_vton_config.checkpoint_filename

    def test_loaded_settings_sam2_model_config_present_and_enabled(
        self, settings: Settings
    ) -> None:
        sam2_config = settings.get_model_config("sam2")
        assert sam2_config is not None
        assert sam2_config.enabled is True
        assert sam2_config.checkpoint_filename

    def test_loaded_settings_garment_processing_present(
        self, settings: Settings
    ) -> None:
        assert settings.garment_processing.target_width > 0
        assert settings.garment_processing.target_height > 0
        assert 0.0 <= settings.garment_processing.min_mask_coverage_ratio < 1.0

    def test_loaded_settings_identity_refinement_present(
        self, settings: Settings
    ) -> None:
        assert settings.identity_refinement.feather_px >= 0
        assert 0.0 <= settings.identity_refinement.face_margin_ratio
        assert 0.0 <= settings.identity_refinement.hair_margin_ratio


# --------------------------------------------------------------------------
# Full-pipeline orchestrator run (dependency-free dummy stages)
# --------------------------------------------------------------------------
class _DummyStageModel(BaseModel):
    """A minimal, fast, dependency-free `BaseModel` standing in for a real
    pipeline stage, so this test exercises orchestrator sequencing/failure
    semantics across the entire default stage order without requiring
    torch/diffusers/onnxruntime/sam2 to be installed.
    """

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self._config.name, version="0.0.1", task="test", description="test"
        )

    @property
    def required_dependencies(self) -> list:
        return []

    def _load_impl(self, checkpoint_info: CheckpointInfo, device: Any) -> Any:
        return {"loaded_for": self._config.name}

    def _predict_impl(self, model_handle: Any, inputs: Any) -> Any:
        return {"stage": self._config.name, "input": inputs}


class _DummyStageWrapper(BaseWrapper):
    def preprocess(self, domain_input: Any) -> Any:
        return domain_input

    def postprocess(self, raw_output: Any) -> Any:
        return raw_output


def _write_fake_checkpoint(checkpoint_manager, filename: str) -> None:
    checkpoint_file = checkpoint_manager._path_manager.checkpoint_path_for(  # noqa: SLF001
        filename
    )
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_bytes(b"fake-weights")


def _build_full_pipeline(settings: Settings, device_manager, checkpoint_manager):
    model_registry = ModelRegistry()
    wrapper_registry = WrapperRegistry()

    model_configs = dict(settings.models)
    for stage_name in DEFAULT_PIPELINE_STAGE_ORDER:
        model_registry.register(stage_name, _DummyStageModel)
        wrapper_registry.register(stage_name, _DummyStageWrapper)
        checkpoint_filename = f"{stage_name}_dummy.pth"
        _write_fake_checkpoint(checkpoint_manager, checkpoint_filename)
        model_configs[stage_name] = ModelConfig(
            name=stage_name, checkpoint_filename=checkpoint_filename
        )

    settings_with_dummies = replace(settings, models=model_configs)

    model_manager = ModelManager(
        settings=settings_with_dummies,
        model_registry=model_registry,
        device_manager=device_manager,
        checkpoint_manager=checkpoint_manager,
        dependency_checker=DependencyChecker(),
    )
    orchestrator = PipelineOrchestrator(
        pipeline_settings=PipelineSettings(
            stage_order=DEFAULT_PIPELINE_STAGE_ORDER, fail_fast=True
        ),
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
    )
    for stage_name in DEFAULT_PIPELINE_STAGE_ORDER:
        orchestrator.register_stage_input_adapter(
            stage_name, lambda ctx, name=stage_name: ctx.inputs.get(name, name)
        )
    return orchestrator


class TestFullPipelineOrchestration:
    def test_all_eight_stages_run_in_declared_order(
        self, settings: Settings, device_manager, checkpoint_manager
    ) -> None:
        orchestrator = _build_full_pipeline(settings, device_manager, checkpoint_manager)
        context = PipelineContext(request_id="pipeline-test-1")

        result_context = orchestrator.run(context)

        assert result_context.has_failures is False
        assert [r.stage_name for r in result_context.stage_results] == list(
            DEFAULT_PIPELINE_STAGE_ORDER
        )
        assert result_context.get_artifact("sam2") == {
            "stage": "sam2",
            "input": "sam2",
        }

    def test_sam2_is_the_final_stage(
        self, settings: Settings, device_manager, checkpoint_manager
    ) -> None:
        orchestrator = _build_full_pipeline(settings, device_manager, checkpoint_manager)
        context = PipelineContext(request_id="pipeline-test-2")
        result_context = orchestrator.run(context)
        assert result_context.stage_results[-1].stage_name == "sam2"

    def test_stage_failure_stops_before_idm_vton_and_sam2_and_taints_context(
        self, settings: Settings, device_manager, checkpoint_manager
    ) -> None:
        """A failing earlier stage aborts the run (raising
        `PipelineStageError`, per `PipelineOrchestrator._run_stage`'s
        existing, unmodified error-propagation behaviour) before later
        stages — including "idm_vton" and "sam2" — ever execute. The
        shared `PipelineContext` passed to `run()` is mutated in place, so
        its recorded stage results are still inspectable after the
        exception is caught.
        """
        orchestrator = _build_full_pipeline(settings, device_manager, checkpoint_manager)

        def _failing_adapter(ctx: PipelineContext) -> Any:
            raise RuntimeError("simulated stage failure")

        # `register_stage_input_adapter` is a plain dict assignment, so
        # re-registering for an already-registered stage name simply
        # replaces the earlier adapter.
        orchestrator.register_stage_input_adapter(
            "schp_human_parsing", _failing_adapter
        )

        context = PipelineContext(request_id="pipeline-test-3")
        with pytest.raises(PipelineStageError, match="schp_human_parsing"):
            orchestrator.run(context)

        assert context.has_failures is True
        ran_stages = [r.stage_name for r in context.stage_results]
        assert ran_stages == [
            "insightface",
            "dwpose",
            "instantid",
            "densepose",
            "schp_human_parsing",
        ]
        assert "idm_vton" not in ran_stages
        assert "sam2" not in ran_stages
        assert context.get_artifact("idm_vton") is None
        assert context.get_artifact("sam2") is None

    def test_stage_failure_raised_as_pipeline_stage_error_when_not_caught(
        self, settings: Settings, device_manager, checkpoint_manager
    ) -> None:
        orchestrator = _build_full_pipeline(settings, device_manager, checkpoint_manager)

        def _failing_adapter(ctx: PipelineContext) -> Any:
            raise RuntimeError("boom")

        orchestrator.register_stage_input_adapter("sam2", _failing_adapter)

        context = PipelineContext(request_id="pipeline-test-4")
        with pytest.raises(PipelineStageError, match="sam2"):
            orchestrator._run_stage("sam2", context)  # noqa: SLF001
