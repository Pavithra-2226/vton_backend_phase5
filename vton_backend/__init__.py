"""AI Virtual Try-On Backend.

Production-ready foundation supporting a modular pipeline of AI models:
InsightFace, DWPose (ControlNet OpenPose), InstantID, SCHP Human Parsing,
DensePose, BiRefNet, IDM-VTON and SAM2.

This package intentionally exposes NO model implementations. It exposes the
architectural scaffolding (config, logging, registries, base classes, utils,
API layer, orchestrator) that all future model integrations plug into
without requiring changes to existing code (Open/Closed Principle).
"""

__version__ = "0.1.0"
