"""DWPose model integration: whole-body pose estimation (body + feet + face
+ hands, 133 keypoints, COCO-WholeBody layout).

Architecture notes
-------------------
DWPose is a top-down pose pipeline: a person detector locates each person,
then a pose network runs on a crop around each detected person. This
integration uses:

    * Detector: YOLOX (person class only)      — e.g. `yolox_l.onnx`
    * Pose net: RTMPose whole-body (SimCC head) — e.g. `dw-ll_ucoco_384.onnx`

`ModelConfig.checkpoint_filename` (from `config/default.yaml` ->
`models.dwpose.checkpoint_filename`) points at the RTMPose whole-body ONNX
graph — the primary checkpoint. The YOLOX detector is a secondary
checkpoint declared via `extra_params.detector_checkpoint_filename`.

COCO-WholeBody keypoint layout (133 points, 0-indexed):
    0-16    body (17, standard COCO body order)
    17-22   feet (6: L/R big toe, small toe, heel)
    23-90   face (68, standard 68-point face landmark order)
    91-111  left hand (21)
    112-132 right hand (21)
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

_DET_INPUT_SIZE = (640, 640)  # (width, height), YOLOX
_DET_STRIDES = (8, 16, 32)
_PERSON_CLASS_INDEX = 0
_DET_SCORE_THRESHOLD_DEFAULT = 0.5
_DET_NMS_THRESHOLD_DEFAULT = 0.45

_POSE_INPUT_SIZE = (288, 384)  # (width, height), RTMPose ucoco_384
_SIMCC_SPLIT_RATIO = 2.0
_NUM_KEYPOINTS = 133

BODY_SLICE = slice(0, 17)
FEET_SLICE = slice(17, 23)
FACE_SLICE = slice(23, 91)
LEFT_HAND_SLICE = slice(91, 112)
RIGHT_HAND_SLICE = slice(112, 133)


@dataclass(slots=True)
class DWPoseHandle:
    det_session: object
    det_input_name: str
    det_output_names: list[str]
    pose_session: object
    pose_input_name: str
    pose_output_names: list[str]


@dataclass(slots=True)
class RawPersonPose:
    """A single person's detection box + decoded whole-body keypoints."""

    bbox_xyxy: np.ndarray  # (4,) float32, original image coords
    det_score: float
    keypoints: np.ndarray  # (133, 3) float32: x, y, confidence (image coords)


class DWPoseModel(BaseModel[np.ndarray, list[RawPersonPose]]):
    """Whole-body pose estimation via a YOLOX detector + RTMPose SimCC head."""

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="dwpose",
            version="ucoco_384",
            task="pose_estimation",
            description=(
                "Top-down whole-body pose estimation: person detection + "
                "133-keypoint (body/feet/face/hands) SimCC pose decoding."
            ),
            tags=("pose", "keypoints", "whole-body", "onnx"),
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
    ) -> DWPoseHandle:
        pose_session = create_onnx_session(checkpoint_info.path, device)
        pose_outputs = pose_session.get_outputs()
        if len(pose_outputs) != 2:
            raise ModelLoadError(
                "Expected a 2-output RTMPose SimCC ONNX graph "
                f"(simcc_x, simcc_y) but got {len(pose_outputs)} outputs "
                f"from {checkpoint_info.path}",
                details={"checkpoint_path": str(checkpoint_info.path)},
            )

        det_checkpoint = resolve_extra_checkpoint(
            self._config,
            self._checkpoint_manager,
            filename_key="detector_checkpoint_filename",
            url_key="detector_checkpoint_url",
            sha256_key="detector_checkpoint_sha256",
        )
        if det_checkpoint is None:
            raise ModelLoadError(
                "DWPose requires a person-detector checkpoint configured via "
                "models.dwpose.extra_params.detector_checkpoint_filename "
                "(e.g. 'yolox_l.onnx')",
                details={"model_name": self._config.name},
            )
        det_session = create_onnx_session(det_checkpoint.path, device)

        handle = DWPoseHandle(
            det_session=det_session,
            det_input_name=det_session.get_inputs()[0].name,
            det_output_names=[o.name for o in det_session.get_outputs()],
            pose_session=pose_session,
            pose_input_name=pose_session.get_inputs()[0].name,
            pose_output_names=[o.name for o in pose_outputs],
        )
        logger.info(
            "DWPose loaded (pose={}, detector={}).",
            checkpoint_info.path.name,
            det_checkpoint.path.name,
        )
        return handle

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_impl(
        self, model_handle: DWPoseHandle, inputs: np.ndarray
    ) -> list[RawPersonPose]:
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

        boxes, scores = self._detect_persons(
            model_handle, image, score_thresh, nms_thresh, cv2
        )

        results: list[RawPersonPose] = []
        for bbox, det_score in zip(boxes, scores):
            keypoints = self._estimate_pose(model_handle, image, bbox, cv2)
            results.append(
                RawPersonPose(
                    bbox_xyxy=bbox.astype(np.float32),
                    det_score=float(det_score),
                    keypoints=keypoints.astype(np.float32),
                )
            )
        results.sort(key=lambda r: r.det_score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # YOLOX person detection
    # ------------------------------------------------------------------
    def _detect_persons(
        self,
        handle: DWPoseHandle,
        image: np.ndarray,
        score_thresh: float,
        nms_thresh: float,
        cv2,
    ) -> tuple[np.ndarray, np.ndarray]:
        img_h, img_w = image.shape[:2]
        target_w, target_h = _DET_INPUT_SIZE
        scale = min(target_w / img_w, target_h / img_h)
        resized_w, resized_h = int(img_w * scale), int(img_h * scale)
        resized = cv2.resize(
            image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
        )
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[:resized_h, :resized_w, :] = resized

        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        raw = handle.det_session.run(
            handle.det_output_names, {handle.det_input_name: blob}
        )[0]
        if raw.ndim == 3:
            raw = raw[0]

        decoded = self._yolox_decode_grid(raw, target_w, target_h)

        boxes_cxcywh = decoded[:, :4]
        objectness = decoded[:, 4]
        class_scores = decoded[:, 5:]
        person_scores = objectness * class_scores[:, _PERSON_CLASS_INDEX]

        keep_mask = person_scores >= score_thresh
        if not np.any(keep_mask):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        boxes_cxcywh = boxes_cxcywh[keep_mask]
        person_scores = person_scores[keep_mask]

        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
        x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
        y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=-1) / scale

        keep = self._nms(boxes_xyxy, person_scores, nms_thresh)
        boxes_xyxy = boxes_xyxy[keep]
        person_scores = person_scores[keep]

        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, img_w - 1)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, img_h - 1)
        return boxes_xyxy, person_scores

    @staticmethod
    def _yolox_decode_grid(raw: np.ndarray, input_w: int, input_h: int) -> np.ndarray:
        """Anchor-free YOLOX grid decode: converts raw per-grid-cell
        predictions into absolute-pixel [cx, cy, w, h, obj, cls...] rows.
        """
        grids = []
        strides_expanded = []
        for stride in _DET_STRIDES:
            h, w = input_h // stride, input_w // stride
            xv, yv = np.meshgrid(np.arange(w), np.arange(h))
            grid = np.stack((xv, yv), axis=-1).reshape(-1, 2)
            grids.append(grid)
            strides_expanded.append(np.full((grid.shape[0], 1), stride))

        grids = np.concatenate(grids, axis=0).astype(np.float32)
        strides_expanded = np.concatenate(strides_expanded, axis=0).astype(np.float32)

        decoded = raw.copy()
        decoded[:, :2] = (decoded[:, :2] + grids) * strides_expanded
        decoded[:, 2:4] = np.exp(decoded[:, 2:4]) * strides_expanded
        return decoded

    @staticmethod
    def _nms(bboxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
        x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]

        keep: list[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

            remaining = np.where(iou <= thresh)[0]
            order = order[remaining + 1]
        return keep

    # ------------------------------------------------------------------
    # RTMPose whole-body SimCC pose estimation
    # ------------------------------------------------------------------
    def _estimate_pose(
        self,
        handle: DWPoseHandle,
        image: np.ndarray,
        bbox_xyxy: np.ndarray,
        cv2,
    ) -> np.ndarray:
        crop, affine_inv = self._crop_and_resize(image, bbox_xyxy, cv2)

        blob = crop.astype(np.float32).transpose(2, 0, 1)[None]
        simcc_x, simcc_y = handle.pose_session.run(
            handle.pose_output_names, {handle.pose_input_name: blob}
        )

        locs, vals = self._decode_simcc(simcc_x, simcc_y)
        keypoints_crop = locs / _SIMCC_SPLIT_RATIO  # (K, 2) in crop-pixel space

        ones = np.ones((keypoints_crop.shape[0], 1), dtype=np.float32)
        homogeneous = np.concatenate([keypoints_crop, ones], axis=1)  # (K, 3)
        keypoints_image = homogeneous @ affine_inv.T  # (K, 2)

        keypoints = np.concatenate(
            [keypoints_image, vals.reshape(-1, 1)], axis=1
        )  # (K, 3)
        return keypoints

    @staticmethod
    def _crop_and_resize(image: np.ndarray, bbox_xyxy: np.ndarray, cv2):
        """Crop the person bbox (with padding) and resize to the pose net's
        fixed input size using an affine transform, returning the crop and
        the inverse affine matrix (2x3) to map crop-space points back to the
        original image.
        """
        x1, y1, x2, y2 = bbox_xyxy
        box_w, box_h = x2 - x1, y2 - y1
        cx, cy = x1 + box_w / 2.0, y1 + box_h / 2.0

        # Pad the box slightly and match the pose net's aspect ratio so the
        # resize doesn't distort the subject.
        aspect_ratio = _POSE_INPUT_SIZE[0] / _POSE_INPUT_SIZE[1]  # w / h
        if box_w > box_h * aspect_ratio:
            box_h = box_w / aspect_ratio
        else:
            box_w = box_h * aspect_ratio
        box_w *= 1.25
        box_h *= 1.25

        src_top_left = (cx - box_w / 2.0, cy - box_h / 2.0)
        dst_w, dst_h = _POSE_INPUT_SIZE

        src_pts = np.array(
            [
                [src_top_left[0], src_top_left[1]],
                [src_top_left[0] + box_w, src_top_left[1]],
                [src_top_left[0], src_top_left[1] + box_h],
            ],
            dtype=np.float32,
        )
        dst_pts = np.array(
            [[0, 0], [dst_w, 0], [0, dst_h]],
            dtype=np.float32,
        )

        affine = cv2.getAffineTransform(src_pts, dst_pts)
        crop = cv2.warpAffine(
            image, affine, (dst_w, dst_h), flags=cv2.INTER_LINEAR
        )

        affine_3x3 = np.vstack([affine, [0, 0, 1]]).astype(np.float32)
        affine_inv = np.linalg.inv(affine_3x3)[:2, :]
        return crop, affine_inv

    @staticmethod
    def _decode_simcc(
        simcc_x: np.ndarray, simcc_y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode SimCC classification heads into (K, 2) pixel locations and
        (K,) confidence values. Called once per person crop, so the batch
        dimension `n` is always 1 here.
        """
        _, k, _ = simcc_x.shape
        flat_x = simcc_x.reshape(k, -1)
        flat_y = simcc_y.reshape(k, -1)

        x_locs = np.argmax(flat_x, axis=1)
        y_locs = np.argmax(flat_y, axis=1)
        max_x = np.amax(flat_x, axis=1)
        max_y = np.amax(flat_y, axis=1)

        vals = 0.5 * (max_x + max_y)
        locs = np.stack([x_locs, y_locs], axis=-1).astype(np.float32)
        locs[vals <= 0.0] = -1.0
        return locs, vals

    def _unload_impl(self, model_handle: DWPoseHandle) -> None:
        return None
