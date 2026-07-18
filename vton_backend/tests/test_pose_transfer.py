"""Tests for `pose_templates`, `pose_utils`, `PoseManager`, and
`PoseTransferService`.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from vton_backend.core.exceptions import PipelineStageError, ValidationError
from vton_backend.services import pose_utils
from vton_backend.services.pose_manager import PoseManager
from vton_backend.services.pose_templates import (
    NUM_BODY_KEYPOINTS,
    FaceOrientation,
    PoseName,
)
from vton_backend.services.pose_transfer_service import (
    PoseTransferRequest,
    PoseTransferService,
)
from vton_backend.wrappers.densepose_wrapper import DensePoseResult
from vton_backend.wrappers.dwpose_wrapper import PersonPose, PoseEstimationResult
from vton_backend.wrappers.insightface_wrapper import FaceAnalysisResult, FaceDetection
from vton_backend.wrappers.instantid_wrapper import IdentityPreservedResult


# --------------------------------------------------------------------------
# pose_utils
# --------------------------------------------------------------------------
class TestPoseUtils:
    def test_rescale_normalized_keypoints(self) -> None:
        points = ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0))
        scaled = pose_utils.rescale_normalized_keypoints(points, width=200, height=100)
        assert scaled.shape == (3, 2)
        np.testing.assert_allclose(scaled[1], [100.0, 50.0])

    def test_rescale_rejects_non_positive_canvas(self) -> None:
        with pytest.raises(ValidationError):
            pose_utils.rescale_normalized_keypoints(((0.0, 0.0),), width=0, height=10)

    def test_validate_custom_body_keypoints_wrong_count(self) -> None:
        with pytest.raises(ValidationError):
            pose_utils.validate_custom_body_keypoints(((0.1, 0.1),))

    def test_validate_custom_body_keypoints_out_of_range(self) -> None:
        keypoints = tuple((0.5, 0.5) for _ in range(NUM_BODY_KEYPOINTS))
        keypoints = (( -0.2, 0.5),) + keypoints[1:]
        with pytest.raises(ValidationError):
            pose_utils.validate_custom_body_keypoints(keypoints)

    def test_validate_face_orientation_out_of_range(self) -> None:
        with pytest.raises(ValidationError):
            pose_utils.validate_face_orientation(FaceOrientation(yaw=180.0))

    def test_project_face_landmarks_shape_and_topology(self) -> None:
        source = np.array(
            [[30.0, 40.0], [70.0, 40.0], [50.0, 60.0], [35.0, 80.0], [65.0, 80.0]],
            dtype=np.float32,
        )
        projected = pose_utils.project_face_landmarks(
            source, FaceOrientation(yaw=20.0, pitch=0.0, roll=0.0), (512, 512)
        )
        assert projected.shape == (5, 2)
        # Points should land within the canvas.
        assert np.all(projected[:, 0] >= 0) and np.all(projected[:, 0] <= 512)
        assert np.all(projected[:, 1] >= 0) and np.all(projected[:, 1] <= 512)

    def test_draw_body_skeleton_output_shape(self) -> None:
        cv2 = pytest.importorskip("cv2")
        points = np.tile(np.array([[100.0, 100.0]], dtype=np.float32), (NUM_BODY_KEYPOINTS, 1))
        canvas = pose_utils.draw_body_skeleton(points, canvas_size=(256, 256))
        assert canvas.shape == (256, 256, 3)
        assert canvas.dtype == np.uint8

    def test_body_keypoints_bbox(self) -> None:
        points = np.array([[10.0, 20.0], [30.0, 5.0], [15.0, 50.0]], dtype=np.float32)
        bbox = pose_utils.body_keypoints_bbox(points)
        assert bbox == (10.0, 5.0, 30.0, 50.0)


# --------------------------------------------------------------------------
# PoseManager
# --------------------------------------------------------------------------
class TestPoseManager:
    def test_list_available_poses_includes_custom(self) -> None:
        manager = PoseManager()
        names = manager.list_available_poses()
        assert PoseName.STANDING in names
        assert PoseName.CUSTOM in names
        assert len(names) == 8

    def test_get_template_returns_expected_template(self) -> None:
        manager = PoseManager()
        template = manager.get_template(PoseName.CROSSED_ARMS)
        assert template.name == PoseName.CROSSED_ARMS
        assert len(template.body_keypoints_normalized) == NUM_BODY_KEYPOINTS

    def test_get_template_rejects_custom(self) -> None:
        manager = PoseManager()
        with pytest.raises(ValidationError):
            manager.get_template(PoseName.CUSTOM)

    def test_get_template_rejects_unknown_name(self) -> None:
        manager = PoseManager()
        with pytest.raises(ValidationError):
            manager.get_template("not_a_real_pose")  # type: ignore[arg-type]

    def test_build_custom_template_validates_input(self) -> None:
        manager = PoseManager()
        keypoints = tuple((0.5, 0.5) for _ in range(NUM_BODY_KEYPOINTS))
        template = manager.build_custom_template(keypoints, FaceOrientation(yaw=10))
        assert template.name == PoseName.CUSTOM
        assert template.face_orientation.yaw == 10

    def test_resolve_predefined_pose_scales_onto_canvas(self) -> None:
        manager = PoseManager()
        resolved = manager.resolve(PoseName.STANDING, canvas_size=(1000, 2000))
        assert resolved.canvas_width == 1000
        assert resolved.canvas_height == 2000
        assert resolved.body_keypoints_xy.shape == (NUM_BODY_KEYPOINTS, 2)
        assert resolved.body_keypoints_xy[:, 0].max() <= 1000
        assert resolved.body_keypoints_xy[:, 1].max() <= 2000

    def test_resolve_custom_requires_keypoints(self) -> None:
        manager = PoseManager()
        with pytest.raises(ValidationError):
            manager.resolve(PoseName.CUSTOM, canvas_size=(512, 512))

    def test_resolve_custom_pose(self) -> None:
        manager = PoseManager()
        keypoints = tuple((0.5, 0.5) for _ in range(NUM_BODY_KEYPOINTS))
        resolved = manager.resolve(
            PoseName.CUSTOM,
            canvas_size=(400, 400),
            custom_body_keypoints_normalized=keypoints,
        )
        np.testing.assert_allclose(resolved.body_keypoints_xy[0], [200.0, 200.0])

    def test_target_face_landmarks_delegates_to_pose_utils(self) -> None:
        manager = PoseManager()
        resolved = manager.resolve(PoseName.STANDING, canvas_size=(512, 512))
        source_landmarks = np.array(
            [[30.0, 40.0], [70.0, 40.0], [50.0, 60.0], [35.0, 80.0], [65.0, 80.0]],
            dtype=np.float32,
        )
        target = resolved.target_face_landmarks(source_landmarks)
        assert target.shape == (5, 2)


# --------------------------------------------------------------------------
# PoseTransferService
# --------------------------------------------------------------------------
def _face_detection() -> FaceDetection:
    return FaceDetection(
        bbox_xyxy=(10.0, 10.0, 90.0, 110.0),
        score=0.95,
        landmarks_5=[[30.0, 40.0], [70.0, 40.0], [50.0, 60.0], [35.0, 80.0], [65.0, 80.0]],
        embedding=[0.1] * 512,
    )


def _person_pose() -> PersonPose:
    return PersonPose(
        bbox_xyxy=(10.0, 10.0, 90.0, 200.0),
        det_score=0.9,
        body=[[float(i), float(i), 1.0] for i in range(17)],
        feet=[[0.0, 0.0, 0.0]] * 6,
        face=[[0.0, 0.0, 0.0]] * 68,
        left_hand=[[0.0, 0.0, 0.0]] * 21,
        right_hand=[[0.0, 0.0, 0.0]] * 21,
    )


class TestPoseTransferService:
    def _build_service(self, *, with_densepose: bool = True):
        model_manager = MagicMock()
        wrapper_registry = MagicMock()
        pose_manager = PoseManager()

        insightface_wrapper = MagicMock()
        insightface_wrapper.run.return_value = FaceAnalysisResult(
            faces=[_face_detection()]
        )

        dwpose_wrapper = MagicMock()
        dwpose_wrapper.run.return_value = PoseEstimationResult(
            image_width=100, image_height=120, persons=[_person_pose()]
        )

        instantid_wrapper = MagicMock()
        instantid_wrapper.run.return_value = IdentityPreservedResult(
            image=np.zeros((1024, 1024, 3), dtype=np.uint8),
            seed_used=42,
            width=1024,
            height=1024,
        )

        densepose_wrapper = MagicMock()
        densepose_wrapper.run.return_value = DensePoseResult(
            image_height=1024, image_width=1024, instances=[]
        )

        def create_side_effect(name: str, model):
            return {
                "insightface": insightface_wrapper,
                "dwpose": dwpose_wrapper,
                "instantid": instantid_wrapper,
                "densepose": densepose_wrapper,
            }[name]

        wrapper_registry.create.side_effect = create_side_effect

        service = PoseTransferService(
            model_manager=model_manager,
            wrapper_registry=wrapper_registry,
            pose_manager=pose_manager,
        )
        return service, {
            "insightface": insightface_wrapper,
            "dwpose": dwpose_wrapper,
            "instantid": instantid_wrapper,
            "densepose": densepose_wrapper,
        }

    def test_transfer_pose_happy_path(self) -> None:
        service, wrappers = self._build_service()
        request = PoseTransferRequest(
            request_id="req-1",
            person_image=np.zeros((120, 100, 3), dtype=np.uint8),
            target_pose=PoseName.STANDING,
            prompt="a person in a red jacket",
        )

        result = service.transfer_pose(request)

        assert result.request_id == "req-1"
        assert result.reposed_image.shape == (1024, 1024, 3)
        assert result.seed_used == 42
        assert result.pose_used == PoseName.STANDING
        assert result.source_face_score == pytest.approx(0.95)
        assert result.source_person_count == 1
        assert set(result.stage_durations_seconds) == {
            "insightface", "dwpose", "target_pose", "instantid", "densepose",
        }
        wrappers["instantid"].run.assert_called_once()

    def test_transfer_pose_skips_densepose_when_disabled(self) -> None:
        service, wrappers = self._build_service()
        request = PoseTransferRequest(
            request_id="req-2",
            person_image=np.zeros((120, 100, 3), dtype=np.uint8),
            run_densepose_on_result=False,
        )
        result = service.transfer_pose(request)
        assert result.densepose_instance_count == 0
        wrappers["densepose"].run.assert_not_called()

    def test_transfer_pose_raises_when_no_face_detected(self) -> None:
        service, wrappers = self._build_service()
        wrappers["insightface"].run.return_value = FaceAnalysisResult(faces=[])
        request = PoseTransferRequest(
            request_id="req-3", person_image=np.zeros((120, 100, 3), dtype=np.uint8)
        )
        with pytest.raises(ValidationError):
            service.transfer_pose(request)

    def test_transfer_pose_rejects_invalid_image(self) -> None:
        service, _ = self._build_service()
        request = PoseTransferRequest(
            request_id="req-4", person_image=np.zeros((120, 100), dtype=np.uint8)
        )
        with pytest.raises(ValidationError):
            service.transfer_pose(request)

    def test_transfer_pose_rejects_custom_pose_without_keypoints(self) -> None:
        service, _ = self._build_service()
        request = PoseTransferRequest(
            request_id="req-5",
            person_image=np.zeros((120, 100, 3), dtype=np.uint8),
            target_pose=PoseName.CUSTOM,
        )
        with pytest.raises(ValidationError):
            service.transfer_pose(request)

    def test_stage_failure_wrapped_in_pipeline_stage_error(self) -> None:
        service, wrappers = self._build_service()
        wrappers["instantid"].run.side_effect = RuntimeError("GPU OOM")
        request = PoseTransferRequest(
            request_id="req-6", person_image=np.zeros((120, 100, 3), dtype=np.uint8)
        )
        with pytest.raises(PipelineStageError, match="instantid"):
            service.transfer_pose(request)
