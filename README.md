# AI Virtual Try-On Backend

A production-ready, modular backend for an AI Virtual Try-On pipeline.

**Implemented so far:**
- **Phase 1 — Foundation:** architectural scaffolding (config, core,
  utils, models/wrappers ABCs + registries, orchestrator, API, DI
  composition root) that every model integration plugs into without
  modifying existing code.
- **Phase 2 — Human/Garment Understanding:** InsightFace (face detection +
  ArcFace embeddings), DWPose (whole-body pose estimation), SCHP (human
  parsing), BiRefNet (background/garment segmentation).
- **Phase 3 — Pose Transfer + Identity Preservation:** InstantID (SDXL +
  ControlNet + IP-Adapter FaceID identity-preserving generation),
  DensePose (Detectron2 dense human-surface IUV estimation), a
  configuration-driven `PoseManager`/`pose_templates`/`pose_utils` pose
  catalogue (Standing, Walking, Sitting, Hands In Pocket, Crossed Arms,
  Left/Right Profile, Custom), and `PoseTransferService`, which composes
  InsightFace → DWPose → PoseManager → InstantID → DensePose into the
  end-to-end pose-transfer pipeline.

Still out of scope (future work): IDM-VTON (garment warping/try-on
compositing) and SAM2 (promptable segmentation).

## Design principles

- **SOLID**, especially Open/Closed: new models/wrappers are added by
  creating new files and calling `registry.register(...)` — nothing in
  `core/`, `config/`, `utils/`, `orchestrator/`, or `api/` needs to change.
- **No global mutable state.** Every component is constructed explicitly in
  `api/dependencies.py::build_container()` (the composition root) and
  passed via constructor injection.
- **No hardcoded paths.** All filesystem access goes through `PathManager`,
  built from `PathSettings`.
- **Typed everywhere.** Dataclasses + type hints throughout; `Settings` is
  immutable (`frozen=True`).
- **CPU fallback by default.** `DeviceManager` resolves `"auto"/"cuda"/"cpu"/"mps"`
  preferences against real hardware detection, falling back to CPU when
  configured to do so.

## Project layout

```
vton_project/
├── requirements.txt
├── pyproject.toml
├── pytest.ini
├── .env.example
├── .gitignore
└── vton_backend/
    ├── main.py                  # uvicorn entrypoint
    ├── core/
    │   ├── constants.py         # ModelName, DeviceType, static values
    │   ├── exceptions.py        # VTONBaseException hierarchy
    │   └── logger.py            # loguru-based logging system
    ├── config/
    │   ├── default.yaml         # all default configuration
    │   ├── settings.py          # typed dataclass schema
    │   └── config.py            # ConfigLoader (YAML + env var merge)
    ├── utils/
    │   ├── gpu_detector.py
    │   ├── device_manager.py
    │   ├── path_manager.py
    │   ├── file_validator.py
    │   ├── image_validator.py
    │   ├── request_validator.py
    │   ├── dependency_checker.py
    │   ├── download_manager.py
    │   ├── checkpoint_manager.py
    │   └── common.py
    ├── models/
    │   ├── base_model.py         # BaseModel ABC (load/predict/unload)
    │   ├── registry.py           # ModelRegistry
    │   ├── insightface_model.py  # Phase 2
    │   ├── dwpose_model.py       # Phase 2
    │   ├── schp_model.py         # Phase 2
    │   ├── birefnet_model.py     # Phase 2
    │   ├── instantid_model.py    # Phase 3
    │   └── densepose_model.py    # Phase 3
    ├── wrappers/
    │   ├── base_wrapper.py       # BaseWrapper ABC (pre/postprocess)
    │   ├── registry.py           # WrapperRegistry
    │   ├── insightface_wrapper.py
    │   ├── dwpose_wrapper.py
    │   ├── schp_wrapper.py
    │   ├── birefnet_wrapper.py
    │   ├── instantid_wrapper.py  # Phase 3
    │   └── densepose_wrapper.py  # Phase 3
    ├── services/
    │   ├── base_service.py       # BaseService scaffold
    │   ├── pose_templates.py     # Phase 3: predefined pose catalogue
    │   ├── pose_utils.py         # Phase 3: keypoint/landmark geometry helpers
    │   ├── pose_manager.py       # Phase 3: resolves pose requests -> templates
    │   └── pose_transfer_service.py  # Phase 3: end-to-end pose transfer
    ├── orchestrator/
    │   ├── pipeline_context.py  # per-request shared state
    │   ├── model_manager.py     # lazy-loading model cache
    │   └── pipeline_orchestrator.py
    ├── api/
    │   ├── app.py                # FastAPI app factory
    │   ├── dependencies.py       # composition root (build_container)
    │   ├── error_handlers.py
    │   ├── schemas.py
    │   └── routes/health.py
    └── tests/
        ├── conftest.py
        ├── test_config.py
        ├── test_utils.py
        ├── test_registry.py
        ├── test_instantid.py     # Phase 3
        ├── test_densepose.py     # Phase 3
        └── test_pose_transfer.py # Phase 3
```

## Installing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-models.txt -r requirements-phase3.txt
```

Detectron2 + the `densepose` project (required for the Phase 3 `densepose`
stage) are not regular PyPI wheels — install them per platform/CUDA per
https://detectron2.readthedocs.io/en/latest/tutorials/install.html before
installing `requirements-phase3.txt`.

## Running

```bash
uvicorn vton_backend.main:app --reload
# or
python -m vton_backend.main
```

Endpoints available today (foundation only):
- `GET /api/v1/health`
- `GET /api/v1/health/device`
- `GET /api/v1/health/ready`
- `GET /api/v1/models`

## Testing

```bash
pytest
```

## Configuration

Configuration is layered, lowest to highest precedence:

1. `vton_backend/config/default.yaml`
2. `vton_backend/config/{environment}.yaml` (optional)
3. Environment variables, prefixed `VTON_`, nested via `__`
   (e.g. `VTON_APP__PORT=9000`, `VTON_MODELS__INSIGHTFACE__CHECKPOINT_URL=...`)
4. Explicit `overrides=` dict passed to `ConfigLoader.load()` (tests only)

Copy `.env.example` to `.env` and adjust as needed.

### Phase 3 configuration notes

- `models.instantid.extra_params.sdxl_base_model` / `controlnet_repo`
  default to public HuggingFace Hub repo ids (auto-downloaded/cached by
  `diffusers`/`huggingface_hub` on first load) — override with a local
  path to avoid network access at load time.
- `models.densepose.extra_params.config_yaml_path` has **no default** and
  must be set to a local DensePose Detectron2 YAML config path before the
  `densepose` model can load; `DensePoseModel` raises `ModelLoadError`
  with an actionable message otherwise.
- `models.instantid.checkpoint_filename` / `models.densepose.checkpoint_filename`
  follow the same `CheckpointManager`-driven auto-download flow (via
  `checkpoint_url`) as every Phase 1/2 model.

## Adding a new model (future work — no scaffolding changes required)

1. Create `vton_backend/models/<model>_model.py` implementing `BaseModel`.
2. Create `vton_backend/wrappers/<model>_wrapper.py` implementing `BaseWrapper`.
3. In `api/dependencies.py::build_container()`, add:
   ```python
   model_registry.register("your_model", YourModel)
   wrapper_registry.register("your_model", YourWrapper)
   ```
4. Add the model's config block under `models:` in `default.yaml` and its
   name to `pipeline.stage_order` if it belongs in the default pipeline.
5. Register a stage input adapter with the orchestrator describing how to
   derive that model's input from the shared `PipelineContext`.

No other file changes are required — this is the Open/Closed Principle
enforced structurally.
