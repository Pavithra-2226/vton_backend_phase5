"""Composition root for the API layer.

This module is the ONE place allowed to construct concrete infrastructure
objects (settings, managers, registries) and wire them together. Every
other module receives its dependencies via constructor injection. FastAPI's
`Depends()` mechanism reads from `ApplicationContainer` so route handlers
stay thin and testable (swap the container in tests to inject fakes).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vton_backend.config.config import ConfigLoader
from vton_backend.config.settings import Settings
from vton_backend.core.logger import configure_logging, get_logger
from vton_backend.models.birefnet_model import BiRefNetModel
from vton_backend.models.densepose_model import DensePoseModel
from vton_backend.models.dwpose_model import DWPoseModel
from vton_backend.models.idm_vton import IDMVTONModel
from vton_backend.models.insightface_model import InsightFaceModel
from vton_backend.models.instantid_model import InstantIDModel
from vton_backend.models.registry import ModelRegistry
from vton_backend.models.loader_registrations import register_loader_backed_models
from vton_backend.models.sam2 import SAM2Model
from vton_backend.models.schp_model import LOWER_BODY_LABELS, SCHPModel, UPPER_BODY_LABELS
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.orchestrator.pipeline_context import PipelineContext
from vton_backend.orchestrator.pipeline_orchestrator import PipelineOrchestrator
from vton_backend.services.garment_processor import GarmentProcessor
from vton_backend.services.identity_refinement_service import IdentityRefinementService
from vton_backend.services.pose_manager import PoseManager
from vton_backend.services.pose_transfer_service import PoseTransferService
from vton_backend.services.production_pipeline_service import ProductionPipelineService
from vton_backend.services.virtual_tryon_service import VirtualTryOnService
from vton_backend.utils.checkpoint_manager import CheckpointManager
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager
from vton_backend.utils.download_manager import DownloadManager
from vton_backend.utils.file_validator import FileValidator
from vton_backend.utils.image_validator import ImageValidator
from vton_backend.utils.path_manager import PathManager
from vton_backend.utils.request_validator import RequestValidator
from vton_backend.wrappers.birefnet_wrapper import BiRefNetWrapper
from vton_backend.wrappers.densepose_wrapper import DensePoseInput, DensePoseWrapper
from vton_backend.wrappers.dwpose_wrapper import DWPoseWrapper
from vton_backend.wrappers.idm_vton_wrapper import IDMVTONInput, IDMVTONWrapper
from vton_backend.wrappers.insightface_wrapper import InsightFaceWrapper
from vton_backend.wrappers.instantid_wrapper import InstantIDInput, InstantIDWrapper
from vton_backend.wrappers.registry import WrapperRegistry
from vton_backend.wrappers.sam2_wrapper import SAM2Input, SAM2Wrapper
from vton_backend.wrappers.schp_wrapper import SCHPWrapper

logger = get_logger(__name__)


# --------------------------------------------------------------------------
# Orchestrator stage input adapters (Phase 3)
# --------------------------------------------------------------------------
# These describe how the "instantid" and "densepose" pipeline stages derive
# their wrapper input from the shared `PipelineContext` when run through
# `PipelineOrchestrator` (as opposed to `PoseTransferService`, which composes
# the same wrappers directly with its own pose-resolution branching logic).
#
# Convention (set by the request-handling layer before `orchestrator.run()`):
#   context.inputs["person_image"]: np.ndarray (H, W, 3), RGB, uint8.
#   context.inputs["prompt"] / ["negative_prompt"]: optional str overrides.
#   context.inputs["generation_options"]: optional dict of InstantID
#       generation overrides (num_inference_steps, guidance_scale, ...).
def _instantid_stage_adapter(context: PipelineContext) -> InstantIDInput:
    from vton_backend.wrappers.insightface_wrapper import FaceAnalysisResult

    face_result: FaceAnalysisResult | None = context.get_artifact("insightface")
    if face_result is None or face_result.primary_face is None:
        raise ValueError(
            "'instantid' stage requires a preceding 'insightface' stage "
            "artifact with at least one detected face"
        )
    person_image = context.inputs["person_image"]
    source_h, source_w = person_image.shape[:2]

    return InstantIDInput(
        face=face_result.primary_face,
        source_image_size=(source_w, source_h),
        prompt=context.inputs.get("prompt", "a person, high quality, photorealistic"),
        negative_prompt=context.inputs.get("negative_prompt", ""),
        target_landmarks_5=None,
        options=context.inputs.get("generation_options", {}),
    )


def _densepose_stage_adapter(context: PipelineContext) -> DensePoseInput:
    return DensePoseInput(image=context.inputs["person_image"], color_format="RGB")


# --------------------------------------------------------------------------
# Orchestrator stage input adapter (Phase 4)
# --------------------------------------------------------------------------
# Additional convention for orchestrator-driven runs (set by the
# request-handling layer before `orchestrator.run()`):
#   context.inputs["garment_image"]: np.ndarray (H, W, 3), RGB, uint8 —
#       already processed by `GarmentProcessor` (its output is not itself a
#       pipeline stage; see `VirtualTryOnService` for the fully-composed,
#       branching version of this same flow).
#   context.inputs["garment_description"]: str.
#   context.inputs["garment_category"]: "upper_body" | "lower_body" |
#       "dresses", defaults to "upper_body".
#   context.inputs["mask_dilation_px"]: optional int override.
_GARMENT_CATEGORY_LABELS: dict[str, frozenset[int]] = {
    "upper_body": UPPER_BODY_LABELS,
    "lower_body": LOWER_BODY_LABELS,
    "dresses": frozenset(UPPER_BODY_LABELS | LOWER_BODY_LABELS),
}


def _idm_vton_stage_adapter(context: PipelineContext) -> IDMVTONInput:
    import cv2

    from vton_backend.wrappers.schp_wrapper import HumanParsingResult

    parsing_result: HumanParsingResult | None = context.get_artifact(
        "schp_human_parsing"
    )
    person_seg_result = context.get_artifact("birefnet")
    if parsing_result is None or person_seg_result is None:
        raise ValueError(
            "'idm_vton' stage requires preceding 'schp_human_parsing' and "
            "'birefnet' stage artifacts"
        )

    garment_category = context.inputs.get("garment_category", "upper_body")
    label_ids = _GARMENT_CATEGORY_LABELS.get(
        garment_category, UPPER_BODY_LABELS
    )
    category_mask = parsing_result.mask_for_labels(set(label_ids))

    dilation_px = max(0, int(context.inputs.get("mask_dilation_px", 15)))
    if dilation_px > 0:
        kernel = np.ones((dilation_px, dilation_px), dtype=np.uint8)
        category_mask = cv2.dilate(category_mask, kernel, iterations=1)
    garment_mask = cv2.bitwise_and(category_mask, person_seg_result.garment_mask)

    normalized_image = context.get_artifact("instantid")
    person_image = (
        normalized_image.image
        if normalized_image is not None
        else context.inputs["person_image"]
    )

    return IDMVTONInput(
        person_image=person_image,
        person_mask=garment_mask,
        garment_image=context.inputs["garment_image"],
        garment_description=context.inputs["garment_description"],
        color_format="RGB",
        negative_prompt=context.inputs.get("garment_negative_prompt", ""),
        options=context.inputs.get("generation_options", {}),
    )


# --------------------------------------------------------------------------
# Orchestrator stage input adapter (Phase 5)
# --------------------------------------------------------------------------
# Additional convention for orchestrator-driven runs (set by the
# request-handling layer before `orchestrator.run()`):
#   context.inputs["face_bbox_xyxy"]: (x1, y1, x2, y2) in the "idm_vton"
#       stage output's coordinate space — required for this simplified
#       single-prompt adapter. Falls back to the "insightface" stage
#       artifact's primary face bbox if not explicitly provided.
#
# This adapter runs SAM2 once, prompted with the face box only — a
# simplified analog of `IdentityRefinementService.refine()`, which calls
# SAM2 three times (face/hair/background) and composites the results. Use
# `IdentityRefinementService` directly (via `ProductionPipelineService`)
# for the full face+hair+background refinement the Phase 5 spec describes;
# this adapter exists so the declarative orchestrator pipeline (all 8
# stages run via `PipelineOrchestrator.run()`) still produces a meaningful
# "sam2" artifact on its own.
def _sam2_stage_adapter(context: PipelineContext) -> SAM2Input:
    from vton_backend.wrappers.idm_vton_wrapper import TryOnResult
    from vton_backend.wrappers.insightface_wrapper import FaceAnalysisResult

    tryon_result: TryOnResult | None = context.get_artifact("idm_vton")
    if tryon_result is None:
        raise ValueError(
            "'sam2' stage requires a preceding 'idm_vton' stage artifact"
        )

    face_bbox_xyxy = context.inputs.get("face_bbox_xyxy")
    if face_bbox_xyxy is None:
        face_result: FaceAnalysisResult | None = context.get_artifact("insightface")
        if face_result is None or face_result.primary_face is None:
            raise ValueError(
                "'sam2' stage requires either context.inputs['face_bbox_xyxy'] "
                "or a preceding 'insightface' stage artifact with at least "
                "one detected face"
            )
        face_bbox_xyxy = face_result.primary_face.bbox_xyxy

    return SAM2Input(
        image=tryon_result.image, color_format="RGB", prompt_box=tuple(face_bbox_xyxy)
    )


@dataclass(slots=True)
class ApplicationContainer:
    """Holds every long-lived, process-wide component. Constructed once at
    startup via `build_container()` and stored on `app.state.container`.
    """

    settings: Settings
    path_manager: PathManager
    device_manager: DeviceManager
    dependency_checker: DependencyChecker
    download_manager: DownloadManager
    checkpoint_manager: CheckpointManager
    file_validator: FileValidator
    image_validator: ImageValidator
    request_validator: RequestValidator
    model_registry: ModelRegistry
    wrapper_registry: WrapperRegistry
    model_manager: ModelManager
    orchestrator: PipelineOrchestrator
    pose_manager: PoseManager
    pose_transfer_service: PoseTransferService
    garment_processor: GarmentProcessor
    virtual_tryon_service: VirtualTryOnService
    identity_refinement_service: IdentityRefinementService
    production_pipeline_service: ProductionPipelineService


def build_container(
    *, config_dir: Path | None = None, base_dir: Path | None = None
) -> ApplicationContainer:
    """Construct and wire the full dependency graph for the application.

    This is intentionally explicit (no DI framework/magic) so the object
    graph is easy to read top-to-bottom and easy to override piecewise in
    tests.

    Args:
        config_dir: Directory containing `default.yaml` (and optional
            environment overrides). Defaults to this package's `config/`.
        base_dir: Project root used to resolve relative paths in
            `PathSettings` (checkpoints, logs, uploads, ...). Defaults to
            `config_dir.parent`. Tests pass a `tmp_path` here (see
            `tests/conftest.py`'s `settings` fixture for the equivalent
            `ConfigLoader` usage) so `path_manager.ensure_directories()`
            never touches the real project tree.
    """
    resolved_config_dir = config_dir or Path(__file__).resolve().parent.parent / "config"
    loader = ConfigLoader(config_dir=resolved_config_dir, base_dir=base_dir)
    settings = loader.load()

    configure_logging(
        log_dir=settings.paths.logs_path,
        console_level=settings.logging.console_level,
        file_level=settings.logging.file_level,
        enable_file_logging=settings.logging.enable_file_logging,
        json_logs=settings.logging.json_logs,
    )

    path_manager = PathManager(settings.paths)
    path_manager.ensure_directories()

    device_manager = DeviceManager(settings.device)
    dependency_checker = DependencyChecker()
    download_manager = DownloadManager(settings.downloads)
    checkpoint_manager = CheckpointManager(path_manager, download_manager)

    file_validator = FileValidator()
    image_validator = ImageValidator(settings.validation, file_validator)
    request_validator = RequestValidator()

    model_registry = ModelRegistry()
    register_loader_backed_models(model_registry)
    wrapper_registry = WrapperRegistry()
    

    wrapper_registry.register("insightface", InsightFaceWrapper)
    wrapper_registry.register("dwpose", DWPoseWrapper)
    wrapper_registry.register("schp_human_parsing", SCHPWrapper)
    wrapper_registry.register("birefnet", BiRefNetWrapper)
    wrapper_registry.register("instantid", InstantIDWrapper)
    wrapper_registry.register("densepose", DensePoseWrapper)
    wrapper_registry.register("idm_vton", IDMVTONWrapper)
    wrapper_registry.register("sam2", SAM2Wrapper)

    model_manager = ModelManager(
        settings=settings,
        model_registry=model_registry,
        device_manager=device_manager,
        checkpoint_manager=checkpoint_manager,
        dependency_checker=dependency_checker,
    )

    orchestrator = PipelineOrchestrator(
        pipeline_settings=settings.pipeline,
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
    )
    # Phase 3: register how the "instantid"/"densepose" stages derive their
    # wrapper input when run through the declarative orchestrator pipeline
    # (see the adapter functions defined above build_container()).
    orchestrator.register_stage_input_adapter("instantid", _instantid_stage_adapter)
    orchestrator.register_stage_input_adapter("densepose", _densepose_stage_adapter)
    # Phase 4: register how the "idm_vton" stage derives its wrapper input
    # when run through the declarative orchestrator pipeline.
    orchestrator.register_stage_input_adapter("idm_vton", _idm_vton_stage_adapter)
    # Phase 5: register how the "sam2" stage derives its wrapper input when
    # run through the declarative orchestrator pipeline.
    orchestrator.register_stage_input_adapter("sam2", _sam2_stage_adapter)

    # `PoseManager`'s default canvas is only a fallback: both the
    # orchestrator's stage adapter and `PoseTransferService` always pass an
    # explicit `canvas_size` derived from the actual request, matching
    # InstantID's own default 1024x1024 SDXL generation size.
    pose_manager = PoseManager(default_canvas_size=(1024, 1024))
    pose_transfer_service = PoseTransferService(
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
        pose_manager=pose_manager,
    )

    # Phase 4: garment preparation + end-to-end virtual try-on.
    garment_processor = GarmentProcessor(
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
        settings=settings.garment_processing,
    )
    virtual_tryon_service = VirtualTryOnService(
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
        garment_processor=garment_processor,
    )

    # Phase 5: SAM2-based identity refinement + the full production pipeline.
    identity_refinement_service = IdentityRefinementService(
        model_manager=model_manager,
        wrapper_registry=wrapper_registry,
        settings=settings.identity_refinement,
    )
    production_pipeline_service = ProductionPipelineService(
        virtual_tryon_service=virtual_tryon_service,
        identity_refinement_service=identity_refinement_service,
    )

    logger.info(
        "Application container built (environment={}, registered_models={}).",
        settings.app.environment.value,
        model_registry.registered_names(),
    )

    return ApplicationContainer(
        settings=settings,
        path_manager=path_manager,
        device_manager=device_manager,
        dependency_checker=dependency_checker,
        download_manager=download_manager,
        checkpoint_manager=checkpoint_manager,
        file_validator=file_validator,
        image_validator=image_validator,
        request_validator=request_validator,
        model_registry=model_registry,
        wrapper_registry=wrapper_registry,
        model_manager=model_manager,
        orchestrator=orchestrator,
        pose_manager=pose_manager,
        pose_transfer_service=pose_transfer_service,
        garment_processor=garment_processor,
        virtual_tryon_service=virtual_tryon_service,
        identity_refinement_service=identity_refinement_service,
        production_pipeline_service=production_pipeline_service,
    )
