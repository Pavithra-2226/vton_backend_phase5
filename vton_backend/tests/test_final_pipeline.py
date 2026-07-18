"""Tests for the final, fully-wired production pipeline's dependency
injection, registries, and service container — i.e. that
`api.dependencies.build_container()` assembles a complete, consistent
object graph for all 8 stages (InsightFace through SAM2) without needing
to actually load any heavyweight model checkpoint.

This complements `test_pipeline.py` (which exercises `PipelineOrchestrator`
sequencing/failure semantics with dependency-free dummy stages) by
verifying the *real* composition root instead: registries, stage adapters,
and the service container `build_container()` produces.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vton_backend.api.dependencies import ApplicationContainer, build_container
from vton_backend.core.constants import DEFAULT_PIPELINE_STAGE_ORDER


@pytest.fixture()
def container(config_dir: Path, tmp_path: Path) -> ApplicationContainer:
    # `base_dir=tmp_path` sandboxes every path the container touches
    # (checkpoints/logs/uploads directories), exactly like the `settings`
    # fixture in conftest.py does for `ConfigLoader` directly.
    return build_container(config_dir=config_dir, base_dir=tmp_path)


class TestBuildContainerSucceeds:
    def test_build_container_does_not_raise(self, container: ApplicationContainer) -> None:
        assert container is not None

    def test_settings_loaded_with_full_stage_order(
        self, container: ApplicationContainer
    ) -> None:
        assert container.settings.pipeline.stage_order == DEFAULT_PIPELINE_STAGE_ORDER


class TestModelAndWrapperRegistries:
    def test_every_default_stage_has_a_registered_model_factory(
        self, container: ApplicationContainer
    ) -> None:
        registered = set(container.model_registry.registered_names())
        assert set(DEFAULT_PIPELINE_STAGE_ORDER).issubset(registered)

    def test_every_default_stage_has_a_registered_wrapper_factory(
        self, container: ApplicationContainer
    ) -> None:
        registered = set(container.wrapper_registry.registered_names())
        assert set(DEFAULT_PIPELINE_STAGE_ORDER).issubset(registered)

    def test_every_default_stage_has_an_enabled_model_config(
        self, container: ApplicationContainer
    ) -> None:
        for stage_name in DEFAULT_PIPELINE_STAGE_ORDER:
            config = container.settings.get_model_config(stage_name)
            assert config is not None, f"missing config for '{stage_name}'"
            assert config.enabled is True, f"'{stage_name}' unexpectedly disabled"


class TestOrchestratorStageAdapters:
    def test_stage_adapters_registered_for_context_dependent_stages(
        self, container: ApplicationContainer
    ) -> None:
        # "instantid", "idm_vton", and "sam2" all derive their wrapper
        # input from prior stage artifacts (see api/dependencies.py's
        # adapter functions), so each must have an adapter registered —
        # otherwise a declarative `orchestrator.run()` would fail at that
        # stage with a `PipelineStageError` about a missing adapter.
        adapters = container.orchestrator._stage_input_adapters  # noqa: SLF001
        for stage_name in ("instantid", "densepose", "idm_vton", "sam2"):
            assert stage_name in adapters, f"no stage adapter for '{stage_name}'"


class TestServiceContainerWiring:
    def test_all_phase5_services_present(self, container: ApplicationContainer) -> None:
        assert container.garment_processor is not None
        assert container.virtual_tryon_service is not None
        assert container.identity_refinement_service is not None
        assert container.production_pipeline_service is not None

    def test_production_pipeline_service_wired_to_the_same_instances(
        self, container: ApplicationContainer
    ) -> None:
        production = container.production_pipeline_service
        assert production._virtual_tryon_service is container.virtual_tryon_service  # noqa: SLF001
        assert (
            production._identity_refinement_service  # noqa: SLF001
            is container.identity_refinement_service
        )

    def test_virtual_tryon_service_shares_model_manager_and_wrapper_registry(
        self, container: ApplicationContainer
    ) -> None:
        service = container.virtual_tryon_service
        assert service._model_manager is container.model_manager  # noqa: SLF001
        assert service._wrapper_registry is container.wrapper_registry  # noqa: SLF001

    def test_identity_refinement_service_uses_configured_settings(
        self, container: ApplicationContainer
    ) -> None:
        service = container.identity_refinement_service
        assert service._settings is container.settings.identity_refinement  # noqa: SLF001
