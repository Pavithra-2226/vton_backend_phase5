"""InsightFace model integration: face detection + face embeddings.

Architecture notes
-------------------
InsightFace's public "buffalo_l" model pack bundles several ONNX
sub-networks (detection, recognition, landmark, gender/age). This
integration uses the two that matter for virtual try-on face-identity
preservation:

    * Detection:  SCRFD (10GF)  — `det_10g.onnx`   (9 ONNX outputs, keypoints)
    * Recognition: ArcFace (w600k_r50) — `w600k_r50.onnx` (512-d embedding)

`ModelConfig.checkpoint_filename` (from `config/default.yaml` ->
`models.insightface.checkpoint_filename`) points at the SCRFD detection
network — the primary checkpoint resolved by the shared `BaseModel.load()`
lifecycle. The ArcFace recognition network is a *secondary* checkpoint,
declared via `extra_params.rec_checkpoint_filename` (+ optional
`rec_checkpoint_url` / `rec_checkpoint_sha256`) and resolved through the
same `CheckpointManager` via `resolve_extra_checkpoint`.

Both networks run as ONNX Runtime sessions so CPU/GPU selection is handled
uniformly by `utils/onnx_session_factory.py` + the existing `DeviceManager`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vton_backend.core.exceptions import ModelLoadError
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice
from vton_backend.utils.onnx_session_factory import (
    create_onnx_session,
    resolve_extra_checkpoint,
)

logger = get_logger(__name__)

# ARCFACE reference landmarks for a 112x112 aligned crop (5 points: left eye,
# right eye, nose, left mouth corner, right mouth corner). This is the same
# canonical template used by the original InsightFace project.
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

_DET_INPUT_SIZE = (640, 640)  # (width, height)
_REC_INPUT_SIZE = (112, 112)
_DET_SCORE_THRESHOLD_DEFAULT = 0.5
_DET_NMS_THRESHOLD_DEFAULT = 0.4


@dataclass(slots=True)
class RawFaceDetection:
    """A single detected face, prior to any domain-level wrapping."""

    bbox: np.ndarray  # (4,) float32: x1, y1, x2, y2 in original image coords
    score: float
    landmark_5: np.ndarray  # (5, 2) float32, original image coords
    embedding: np.ndarray  # (512,) float32, L2-normalized


@dataclass(slots=True)
class InsightFaceHandle:
    """Loaded model handle: the two ONNX Runtime sessions plus their static
    I/O metadata, cached once at load time.
    """

    det_session: object
    det_input_name: str
    det_output_names: list[str]
    rec_session: object
    rec_input_name: str
    rec_output_name: str


class InsightFaceModel(BaseModel[np.ndarray, list[RawFaceDetection]]):
    """Face detection + embedding extraction via SCRFD + ArcFace ONNX models.

    `predict()` input: a single BGR `np.ndarray` image (H, W, 3), uint8.
    `predict()` output: a list of `RawFaceDetection`, one per detected face,
    sorted by detection score descending.
    """

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="insightface",
            version="buffalo_l",
            task="face_analysis",
            description=(
                "SCRFD face detection + ArcFace face embedding extraction."
            ),
            tags=("face", "detection", "embedding", "onnx"),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        return [
            DependencySpec(import_name="onnxruntime", min_version="1.15.0"),
            DependencySpec(import_name="cv2", package_name="opencv-python-headless"),
            DependencySpec(import_name="numpy"),
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> InsightFaceHandle:
        det_session = create_onnx_session(checkpoint_info.path, device)
        det_outputs = det_session.get_outputs()
        if len(det_outputs) != 9:
            raise ModelLoadError(
                "Expected a 9-output SCRFD detection ONNX graph (3 scales x "
                "[scores, bboxes, keypoints]) but got "
                f"{len(det_outputs)} outputs from {checkpoint_info.path}",
                details={
                    "checkpoint_path": str(checkpoint_info.path),
                    "output_count": len(det_outputs),
                },
            )

        rec_checkpoint = resolve_extra_checkpoint(
            self._config,
            self._checkpoint_manager,
            filename_key="rec_checkpoint_filename",
            url_key="rec_checkpoint_url",
            sha256_key="rec_checkpoint_sha256",
        )
        if rec_checkpoint is None:
            raise ModelLoadError(
                "InsightFace requires a recognition checkpoint configured via "
                "models.insightface.extra_params.rec_checkpoint_filename "
                "(e.g. 'w600k_r50.onnx')",
                details={"model_name": self._config.name},
            )
        rec_session = create_onnx_session(rec_checkpoint.path, device)

        handle = InsightFaceHandle(
            det_session=det_session,
            det_input_name=det_session.get_inputs()[0].name,
            det_output_names=[o.name for o in det_outputs],
            rec_session=rec_session,
            rec_input_name=rec_session.get_inputs()[0].name,
            rec_output_name=rec_session.get_outputs()[0].name,
        )
        logger.info(
            "InsightFace loaded (detection={}, recognition={}).",
            checkpoint_info.path.name,
            rec_checkpoint.path.name,
        )
        return handle

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: InsightFaceHandle, inputs: np.ndarray
    ) -> list[RawFaceDetection]:
        import cv2

        image = inputs
        score_thresh = float(
            self._config.extra_params.get(
                "det_score_threshold", _DET_SCORE_THRESHOLD_DEFAULT
            )
        )
        nms_thresh = float(
            self._config.extra_params.get(
                "det_nms_threshold", _DET_NMS_THRESHOLD_DEFAULT
            )
        )

        det_boxes, det_scores, det_kpss = self._detect(
            model_handle, image, score_thresh, nms_thresh, cv2
        )

        results: list[RawFaceDetection] = []
        for bbox, score, kps in zip(det_boxes, det_scores, det_kpss):
            aligned = self._align_face(image, kps, cv2)
            embedding = self._embed(model_handle, aligned, cv2)
            results.append(
                RawFaceDetection(
                    bbox=bbox.astype(np.float32),
                    score=float(score),
                    landmark_5=kps.astype(np.float32),
                    embedding=embedding.astype(np.float32),
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # SCRFD detection + decode
    # ------------------------------------------------------------------
    def _detect(
        self,
        handle: InsightFaceHandle,
        image: np.ndarray,
        score_thresh: float,
        nms_thresh: float,
        cv2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        img_h, img_w = image.shape[:2]
        target_w, target_h = _DET_INPUT_SIZE
        scale = min(target_w / img_w, target_h / img_h)
        resized_w, resized_h = int(img_w * scale), int(img_h * scale)
        resized = cv2.resize(image, (resized_w, resized_h))
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        canvas[:resized_h, :resized_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            1.0 / 128.0,
            (target_w, target_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = handle.det_session.run(
            handle.det_output_names, {handle.det_input_name: blob}
        )

        feat_strides = (8, 16, 32)
        num_anchors = 2
        fmc = 3  # feature-map count (number of pyramid levels)

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []

        for idx, stride in enumerate(feat_strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride

            height = target_h // stride
            width = target_w // stride
            anchor_centers = np.stack(
                np.mgrid[:height, :width][::-1], axis=-1
            ).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            if num_anchors > 1:
                anchor_centers = np.stack(
                    [anchor_centers] * num_anchors, axis=1
                ).reshape((-1, 2))

            pos_inds = np.where(scores >= score_thresh)[0]
            if pos_inds.size == 0:
                continue

            bboxes = self._distance2bbox(anchor_centers, bbox_preds)
            kpss = self._distance2kps(anchor_centers, kps_preds)

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds].reshape(-1, 5, 2))

        if not scores_list:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 5, 2), dtype=np.float32),
            )

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list) / scale
        kpss = np.concatenate(kpss_list) / scale

        keep = self._nms(bboxes, scores, nms_thresh)
        return bboxes[keep], scores[keep], kpss[keep]

    @staticmethod
    def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    @staticmethod
    def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, i % 2] + distance[:, i]
            py = points[:, i % 2 + 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    @staticmethod
    def _nms(bboxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
        x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep: list[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            remaining = np.where(iou <= thresh)[0]
            order = order[remaining + 1]
        return keep

    # ------------------------------------------------------------------
    # Alignment + embedding
    # ------------------------------------------------------------------
    def _align_face(self, image: np.ndarray, landmark_5: np.ndarray, cv2) -> np.ndarray:
        transform, _ = cv2.estimateAffinePartial2D(
            landmark_5.astype(np.float32), _ARCFACE_DST, method=cv2.LMEDS
        )
        if transform is None:
            # Degenerate landmarks (rare, e.g. extreme profile faces): fall
            # back to a plain resize of the detected region rather than
            # failing the whole prediction.
            return cv2.resize(image, _REC_INPUT_SIZE)
        return cv2.warpAffine(image, transform, _REC_INPUT_SIZE, borderValue=0.0)

    def _embed(
        self, handle: InsightFaceHandle, aligned_face_bgr: np.ndarray, cv2
    ) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_face_bgr,
            1.0 / 127.5,
            _REC_INPUT_SIZE,
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        embedding = handle.rec_session.run(
            [handle.rec_output_name], {handle.rec_input_name: blob}
        )[0].reshape(-1)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _unload_impl(self, model_handle: InsightFaceHandle) -> None:
        # onnxruntime sessions have no explicit close(); dropping the
        # reference (handled by the base class setting _model_handle=None)
        # is sufficient for the underlying native resources to be freed.
        return None
