import unittest
import json
import threading
from tempfile import TemporaryDirectory
from http.server import ThreadingHTTPServer
from urllib.request import urlopen


_DEPENDENCY_ERROR = None
try:
    import math

    import numpy as np
    from scipy.spatial.transform import Rotation
except Exception as exc:  # pragma: no cover - exercised only on minimal envs
    _DEPENDENCY_ERROR = exc


def _transform(rotvec, translation):
    from global_camera_calibration.geometry import make_transform

    return make_transform(Rotation.from_rotvec(rotvec).as_matrix(), translation)


@unittest.skipIf(_DEPENDENCY_ERROR is not None, "Calibration math dependencies are not installed")
class GlobalCameraCalibrationTests(unittest.TestCase):
    def test_profiles_match_expected_board_sizes(self):
        from global_camera_calibration.profiles import get_board_profile

        standard = get_board_profile("standard")
        near = get_board_profile("near")
        self.assertAlmostEqual(standard.board_width_m, 0.210)
        self.assertAlmostEqual(standard.board_height_m, 0.300)
        self.assertAlmostEqual(near.board_width_m, 0.140)
        self.assertAlmostEqual(near.board_height_m, 0.200)
        self.assertEqual(standard.accept_reprojection_rmse_px, 0.6)
        self.assertEqual(standard.warn_reprojection_rmse_px, 0.8)
        self.assertEqual(near.accept_reprojection_rmse_px, 1.2)
        self.assertEqual(near.warn_reprojection_rmse_px, 1.8)

    def test_cli_resolves_intrinsics_from_camera_driver(self):
        from global_camera_calibration.cli import _resolve_intrinsics, build_parser
        from global_camera_calibration.interfaces import CameraIntrinsics

        expected = CameraIntrinsics(
            camera_matrix=[[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(640, 480),
            camera_frame="test_optical_frame",
            distortion_model="none",
        )

        class FakeCamera:
            def get_intrinsics(self):
                return expected

        actual = _resolve_intrinsics(None, FakeCamera(), "全局相机", build_parser())

        self.assertEqual(actual.camera_matrix, expected.camera_matrix)
        self.assertEqual(actual.image_size, expected.image_size)
        self.assertEqual(actual.distortion_model, "none")

    def test_realsense_driver_can_be_constructed_without_sdk_import(self):
        from global_camera_calibration.cli import _load_driver
        from global_camera_calibration.realsense import RealSenseCamera

        camera = RealSenseCamera(camera_id="123456789", warmup_frames=0)
        alias_camera = _load_driver("realsense", "987654321")

        self.assertEqual(camera.camera_id, "123456789")
        self.assertEqual(camera.width, 1280)
        self.assertIsInstance(alias_camera, RealSenseCamera)
        self.assertEqual(alias_camera.camera_id, "987654321")

    def test_synthetic_solver_recovers_eye_to_hand_transforms(self):
        from global_camera_calibration.geometry import (
            invert_transform,
            rotation_error_deg,
            translation_error_m,
        )
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.session import CalibrationSample, CalibrationSession
        from global_camera_calibration.solver import SolveConfig, solve_extrinsics

        rng = np.random.default_rng(7)
        true_base_T_camera = _transform([0.4, -0.2, 0.15], [0.45, -0.25, 0.85])
        true_gripper_T_board = _transform([0.15, 0.05, -0.2], [0.08, 0.02, 0.12])
        samples = []
        for i in range(28):
            rotvec = rng.normal(0.0, 0.45, size=3)
            translation = np.array(
                [
                    0.25 + 0.25 * rng.random(),
                    -0.20 + 0.40 * rng.random(),
                    0.15 + 0.35 * rng.random(),
                ]
            )
            base_T_gripper = _transform(rotvec, translation)
            camera_T_board = invert_transform(true_base_T_camera) @ base_T_gripper @ true_gripper_T_board
            camera_T_board = camera_T_board @ _transform(
                rng.normal(0.0, math.radians(0.02), size=3),
                rng.normal(0.0, 0.00015, size=3),
            )
            samples.append(
                CalibrationSample(
                    index=i,
                    image_path=f"samples/{i:04d}.png",
                    base_T_gripper=base_T_gripper.tolist(),
                    camera_T_board=camera_T_board.tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                )
            )

        session = CalibrationSession(
            profile="standard",
            board=get_board_profile("standard").to_dict(),
            intrinsics=CameraIntrinsics(
                camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
                dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
                image_size=(1280, 720),
            ),
            samples=samples,
        )
        initial_base_T_camera = true_base_T_camera @ _transform([0.01, -0.01, 0.005], [0.002, -0.003, 0.001])
        initial_gripper_T_board = true_gripper_T_board @ _transform([-0.005, 0.004, 0.003], [0.001, 0.001, -0.002])
        result, report = solve_extrinsics(
            session,
            config=SolveConfig(min_samples=20, max_outlier_fraction=0.0),
            initial_base_T_camera=initial_base_T_camera,
            initial_gripper_T_board=initial_gripper_T_board,
        )

        estimated_base_T_camera = np.asarray(result.base_T_camera)
        estimated_gripper_T_board = np.asarray(result.gripper_T_board)
        self.assertLess(translation_error_m(estimated_base_T_camera, true_base_T_camera), 0.001)
        self.assertLess(rotation_error_deg(estimated_base_T_camera, true_base_T_camera), 0.2)
        self.assertLess(translation_error_m(estimated_gripper_T_board, true_gripper_T_board), 0.001)
        self.assertLess(rotation_error_deg(estimated_gripper_T_board, true_gripper_T_board), 0.2)
        self.assertLess(report["solver"]["median_translation_error_mm"], 1.0)

    def test_generated_charuco_board_is_detectable(self):
        from global_camera_calibration.charuco import detect_charuco, draw_detection, generate_board_image
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=300)
        intrinsics = CameraIntrinsics(
            camera_matrix=[
                [900.0, 0.0, image.shape[1] / 2.0],
                [0.0, 900.0, image.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(image.shape[1], image.shape[0]),
        )

        detection = detect_charuco(image, intrinsics, profile)

        self.assertTrue(detection.accepted)
        self.assertGreaterEqual(detection.corner_count, profile.min_charuco_corners)
        self.assertIsNotNone(detection.camera_T_board)

        overlay = draw_detection(
            image,
            detection,
            intrinsics=intrinsics,
            axis_length_m=profile.square_length_m * 2.0,
        )
        color_pixels = np.count_nonzero(
            (overlay[:, :, 0] != overlay[:, :, 1]) | (overlay[:, :, 1] != overlay[:, :, 2])
        )
        self.assertGreater(color_pixels, 500)

    def test_charuco_detector_uses_wider_adaptive_threshold_windows(self):
        import cv2

        from global_camera_calibration.charuco import _detector_parameters

        params = _detector_parameters(cv2)

        self.assertEqual(params.adaptiveThreshWinSizeMin, 3)
        self.assertEqual(params.adaptiveThreshWinSizeMax, 53)
        self.assertEqual(params.adaptiveThreshWinSizeStep, 4)

    def test_web_runtime_preview_and_capture_with_fake_hardware(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.geometry import make_transform
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.session import CalibrationSample
        from global_camera_calibration.web import CalibrationWebRuntime

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=300)
        intrinsics = CameraIntrinsics(
            camera_matrix=[
                [900.0, 0.0, image.shape[1] / 2.0],
                [0.0, 900.0, image.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(image.shape[1], image.shape[0]),
        )

        class FakeCamera:
            def open(self):
                self.opened = True

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full(image.shape[:2], 0.50, dtype=float)

            def close(self):
                self.opened = False

        class FakeRobot:
            moved_xyz = None

            def connect(self):
                self.connected = True

            def get_base_T_gripper(self):
                return make_transform(np.eye(3), [0.0, 0.0, 0.0])

            def is_ready(self):
                raise AssertionError("capture should read pose directly")

            def move_to_base_xyz(self, xyz):
                self.moved_xyz = xyz

            def close(self):
                self.connected = False

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            runtime.open()
            try:
                jpeg = runtime.preview_jpeg()
                capture = runtime.capture("calibration")
                state = runtime.state()
                deleted = runtime.delete_samples({"split": "calibration", "scope": "last"})
            finally:
                runtime.close()

            self.assertGreater(len(jpeg), 1000)
            self.assertTrue(capture["saved"])
            self.assertEqual(state["calibration_count"], 1)
            self.assertEqual(state["validation_count"], 0)
            self.assertEqual(deleted["state"]["calibration_count"], 0)
            self.assertTrue(runtime._active_context().board_pdf_path.exists())

    def test_runtime_enables_only_serial_configured_cameras(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.web import CalibrationWebRuntime

        image = generate_board_image(get_board_profile("near"), dpi=120)
        intrinsics = CameraIntrinsics(
            camera_matrix=[
                [900.0, 0.0, image.shape[1] / 2.0],
                [0.0, 900.0, image.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(image.shape[1], image.shape[0]),
        )

        class FakeCamera:
            def open(self):
                pass

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full(image.shape[:2], 0.50, dtype=float)

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                return True

            def move_to_base_xyz(self, xyz):
                pass

            def close(self):
                pass

        with TemporaryDirectory() as tmp_dir:
            wrist_only = CalibrationWebRuntime(
                camera=None,
                robot=FakeRobot(),
                intrinsics=None,
                profile="near",
                out_dir=tmp_dir,
                wrist_camera=FakeCamera(),
                wrist_intrinsics=intrinsics,
                wrist_camera_id="W123",
                initial_mode="wrist",
            )
            self.assertEqual(wrist_only.state()["mode"], "wrist")
            self.assertTrue(wrist_only.state()["out_dir"].endswith("/wrist/W123"))
            self.assertFalse(wrist_only.state()["modes"][0]["available"])
            self.assertEqual(wrist_only.state()["modes"][0]["unavailable_reason"], "未传入全局相机序列号。")

            both = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
                global_camera_id="G123",
                wrist_camera=FakeCamera(),
                wrist_intrinsics=intrinsics,
                wrist_camera_id="W123",
            )
            self.assertEqual(both.state()["mode"], "global")
            self.assertTrue(both.state()["out_dir"].endswith("/global/G123"))

    def test_web_runtime_switches_profile_before_capture_only(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.session import CalibrationSample
        from global_camera_calibration.web import CalibrationWebRuntime

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=120)
        intrinsics = CameraIntrinsics(
            camera_matrix=[
                [900.0, 0.0, image.shape[1] / 2.0],
                [0.0, 900.0, image.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(image.shape[1], image.shape[0]),
        )

        class FakeCamera:
            def open(self):
                pass

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full(image.shape[:2], 0.50, dtype=float)

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                raise AssertionError("capture should read pose directly")

            def move_to_base_xyz(self, xyz):
                self.moved_xyz = xyz

            def close(self):
                pass

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            self.assertEqual(runtime.state()["profile"], "near")
            self.assertTrue(runtime.state()["can_switch_profile"])

            switched = runtime.switch_profile("standard")

            self.assertEqual(switched["state"]["profile"], "standard")
            self.assertTrue(runtime.board_path.name.endswith("standard.png"))
            self.assertEqual(runtime.session.board["square_length_m"], 0.030)

            runtime.session.samples.append(
                CalibrationSample(
                    index=0,
                    image_path="samples/0000.png",
                    base_T_gripper=np.eye(4).tolist(),
                    camera_T_board=np.eye(4).tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                )
            )
            runtime.session.save(f"{tmp_dir}/session.yaml")

            with self.assertRaises(ValueError):
                runtime.switch_profile("near")

    def test_web_runtime_solves_and_verifies_synthetic_session(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.geometry import invert_transform
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.session import CalibrationSample
        from global_camera_calibration.web import CalibrationWebRuntime

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=120)
        intrinsics = CameraIntrinsics(
            camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(1280, 720),
        )

        class FakeCamera:
            def open(self):
                pass

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full((720, 1280), 0.65, dtype=float)

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                raise AssertionError("move_hover should delegate to move_to_base_xyz")

            def move_to_base_xyz(self, xyz):
                self.moved_xyz = xyz

            def close(self):
                pass

        rng = np.random.default_rng(12)
        true_base_T_camera = _transform([0.25, -0.15, 0.20], [0.50, -0.20, 0.90])
        true_gripper_T_board = _transform([0.05, 0.10, -0.15], [0.06, 0.03, 0.10])
        samples = []
        for i in range(30):
            base_T_gripper = _transform(
                rng.normal(0.0, 0.40, size=3),
                [
                    0.25 + 0.25 * rng.random(),
                    -0.20 + 0.40 * rng.random(),
                    0.18 + 0.35 * rng.random(),
                ],
            )
            camera_T_board = invert_transform(true_base_T_camera) @ base_T_gripper @ true_gripper_T_board
            samples.append(
                CalibrationSample(
                    index=i,
                    image_path=f"samples/{i:04d}.png",
                    base_T_gripper=base_T_gripper.tolist(),
                    camera_T_board=camera_T_board.tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                    split="validation" if i >= 25 else "calibration",
                )
            )

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            runtime.session.samples = samples
            runtime.session.save(f"{tmp_dir}/session.yaml")
            solved = runtime.solve()
            saved = runtime.save_result()
            verified = runtime.verify()
            click = runtime.click_to_point({"u": 640, "v": 360, "window": 7, "hover_offset_m": 0.05})
            move = runtime.move_hover({"hover_xyz_m": click["click"]["hover_xyz_m"]})

            self.assertFalse(solved["state"]["has_result"])
            self.assertTrue(solved["state"]["has_pending_result"])
            self.assertTrue(saved["state"]["has_result"])
            self.assertFalse(saved["state"]["has_pending_result"])
            self.assertLess(solved["state"]["result"]["median_translation_error_mm"], 1.0)
            self.assertEqual(verified["report"]["sample_count"], 5)
            self.assertLess(verified["report"]["median_translation_error_mm"], 1.0)
            self.assertAlmostEqual(click["click"]["depth_m"], 0.65)
            self.assertIn("已发送悬停移动命令", move["message"])
            runtime.session.samples.append(
                CalibrationSample(
                    index=30,
                    image_path="samples/0030.png",
                    base_T_gripper=samples[25].base_T_gripper,
                    camera_T_board=samples[25].camera_T_board,
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                    split="validation",
                )
            )
            self.assertTrue(runtime.state()["verification_report_stale"])
            runtime.session.samples.append(
                CalibrationSample(
                    index=31,
                    image_path="samples/0031.png",
                    base_T_gripper=samples[0].base_T_gripper,
                    camera_T_board=samples[0].camera_T_board,
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                    split="calibration",
                )
            )
            stale_state = runtime.state()
            self.assertTrue(stale_state["result_is_stale"])
            self.assertTrue(stale_state["has_extra_calibration_samples"])
            with self.assertRaises(ValueError):
                runtime.verify()
            with self.assertRaises(ValueError):
                runtime.click_to_point({"u": 640, "v": 360, "window": 7, "hover_offset_m": 0.05})
            removed_extra = runtime.delete_samples({"split": "calibration", "scope": "last"})
            self.assertFalse(removed_extra["state"]["result_is_stale"])
            self.assertFalse(removed_extra["state"]["has_extra_calibration_samples"])
            deleted = runtime.delete_result()
            self.assertFalse(deleted["state"]["has_result"])
            self.assertFalse(deleted["state"]["has_pending_result"])

    def test_web_solve_error_adds_operator_guidance(self):
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.session import CalibrationSample
        from global_camera_calibration.web import CalibrationWebRuntime

        intrinsics = CameraIntrinsics(
            camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(1280, 720),
        )

        class FakeCamera:
            def open(self):
                pass

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def close(self):
                pass

        class FailingCalibrator:
            def solve_unsaved(self, out_dir):
                raise ValueError("transform 的最后一行必须是齐次坐标 [0, 0, 0, 1]")

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            context = runtime.modes["global"]
            context.calibrator = FailingCalibrator()
            context.session.samples = [
                CalibrationSample(
                    index=i,
                    image_path=f"samples/{i:04d}.png",
                    base_T_gripper=np.eye(4).tolist(),
                    camera_T_board=_transform([0.0, 0.0, 0.01 * i], [0.0, 0.0, 0.5]).tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                    split="calibration",
                )
                for i in range(20)
            ]

            with self.assertRaises(ValueError) as caught:
                runtime.solve()

            message = str(caught.exception)
            self.assertIn("transform 的最后一行必须是齐次坐标 [0, 0, 0, 1]", message)
            self.assertIn("操作提示", message)
            self.assertIn("最大位置变化约 0.0 mm", message)
            self.assertIn("分布在不同机械臂位姿", message)
            self.assertIn("建议 20-30 个分散姿态", message)
            self.assertLessEqual(message.count("- "), 3)

    def test_unified_runtime_supports_wrist_mode_and_click_to_point(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.geometry import invert_transform
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.web import CalibrationWebRuntime
        from wrist_camera_calibration.session import WristCalibrationSample

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=120)
        intrinsics = CameraIntrinsics(
            camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(1280, 720),
        )

        class FakeCamera:
            def __init__(self, depth_m):
                self.depth_m = depth_m

            def open(self):
                pass

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full((720, 1280), self.depth_m, dtype=float)

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                return True

            def move_to_base_xyz(self, xyz):
                self.moved_xyz = xyz

            def close(self):
                pass

        rng = np.random.default_rng(52)
        true_gripper_T_camera = np.eye(4)
        true_base_T_board = _transform([-0.08, 0.12, 0.05], [0.50, -0.12, 0.22])
        samples = []
        for i in range(30):
            base_T_gripper = _transform(
                rng.normal(0.0, 0.40, size=3),
                [
                    0.25 + 0.25 * rng.random(),
                    -0.20 + 0.40 * rng.random(),
                    0.18 + 0.35 * rng.random(),
                ],
            )
            camera_T_board = invert_transform(true_gripper_T_camera) @ invert_transform(base_T_gripper) @ true_base_T_board
            samples.append(
                WristCalibrationSample(
                    index=i,
                    image_path=f"samples/{i:04d}.png",
                    base_T_gripper=base_T_gripper.tolist(),
                    camera_T_board=camera_T_board.tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                    split="validation" if i >= 25 else "calibration",
                )
            )

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(0.50),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
                wrist_camera=FakeCamera(0.65),
                wrist_intrinsics=intrinsics,
            )
            switched = runtime.switch_mode("wrist")
            self.assertEqual(switched["state"]["mode"], "wrist")
            self.assertTrue(switched["state"]["out_dir"].endswith("/wrist/manual"))

            runtime.switch_profile("standard")
            self.assertEqual(runtime.state()["profile"], "standard")
            runtime.session.samples = samples
            with self.assertRaises(ValueError):
                runtime.switch_profile("near")

            solved = runtime.solve()
            saved = runtime.save_result()
            verified = runtime.verify()
            click = runtime.click_to_point({"u": 640, "v": 360, "window": 7, "hover_offset_m": 0.05})
            runtime.switch_mode("global")

            self.assertFalse(solved["state"]["has_result"])
            self.assertTrue(solved["state"]["has_pending_result"])
            self.assertTrue(saved["state"]["has_result"])
            self.assertTrue(saved["state"]["saved_result_path"].endswith("/wrist/manual/result.yaml"))
            self.assertEqual(saved["state"]["result"]["matrix_name"], "gripper_T_camera")
            self.assertEqual(verified["report"]["sample_count"], 5)
            self.assertLess(verified["report"]["median_translation_error_mm"], 1.0)
            self.assertEqual(click["click"]["mode"], "wrist")
            self.assertAlmostEqual(click["click"]["base_xyz_m"][0], 0.0, places=3)
            self.assertAlmostEqual(click["click"]["base_xyz_m"][1], 0.0, places=3)
            self.assertAlmostEqual(click["click"]["base_xyz_m"][2], 0.65, places=3)
            self.assertEqual(runtime.state()["mode"], "global")
            self.assertTrue(runtime.state()["out_dir"].endswith("/global/manual"))

    def test_web_http_state_and_preview_endpoints_with_fake_hardware(self):
        from global_camera_calibration.charuco import generate_board_image
        from global_camera_calibration.interfaces import CameraIntrinsics
        from global_camera_calibration.profiles import get_board_profile
        from global_camera_calibration.web import CalibrationRequestHandler, CalibrationWebRuntime

        profile = get_board_profile("near")
        image = generate_board_image(profile, dpi=120)
        intrinsics = CameraIntrinsics(
            camera_matrix=[
                [900.0, 0.0, image.shape[1] / 2.0],
                [0.0, 900.0, image.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            image_size=(image.shape[1], image.shape[0]),
        )

        class FakeCamera:
            def open(self):
                pass

            def capture_color(self):
                return image

            def capture_depth(self):
                return np.full(image.shape[:2], 0.50, dtype=float)

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                return True

            def move_to_base_xyz(self, xyz):
                self.moved_xyz = xyz

            def close(self):
                pass

        with TemporaryDirectory() as tmp_dir:
            runtime = CalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            runtime.open()

            class Handler(CalibrationRequestHandler):
                app_runtime = runtime

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                host, port = server.server_address[:2]
                state = json.loads(urlopen(f"http://{host}:{port}/api/state", timeout=5).read())
                preview = urlopen(f"http://{host}:{port}/api/preview.jpg", timeout=5).read()
                board_pdf_response = urlopen(f"http://{host}:{port}/api/board.pdf", timeout=5)
                board_pdf = board_pdf_response.read()
            finally:
                server.shutdown()
                server.server_close()
                runtime.close()

            self.assertEqual(state["profile"], "near")
            self.assertEqual([item["name"] for item in state["profiles"]], ["near", "standard"])
            self.assertEqual(state["mode"], "global")
            self.assertEqual([item["name"] for item in state["modes"]], ["global", "wrist"])
            self.assertFalse(state["modes"][1]["available"])
            self.assertEqual(state["modes"][1]["unavailable_reason"], "未传入腕部相机序列号。")
            self.assertGreater(len(preview), 1000)
            self.assertTrue(board_pdf.startswith(b"%PDF"))
            self.assertIn("attachment", board_pdf_response.headers.get("Content-Disposition", ""))


if __name__ == "__main__":
    unittest.main()
