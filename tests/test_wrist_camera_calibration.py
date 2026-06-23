import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from scipy.spatial.transform import Rotation

from global_camera_calibration.geometry import (
    invert_transform,
    make_transform,
    rotation_error_deg,
    translation_error_m,
)
from global_camera_calibration.interfaces import CameraIntrinsics
from global_camera_calibration.profiles import get_board_profile

from wrist_camera_calibration.session import WristCalibrationSample, WristCalibrationSession
from wrist_camera_calibration.solver import WristSolveConfig, solve_wrist_extrinsics


def _transform(rotvec, translation):
    return make_transform(Rotation.from_rotvec(rotvec).as_matrix(), translation)


class WristCameraCalibrationTests(unittest.TestCase):
    def test_synthetic_solver_recovers_eye_in_hand_transforms(self):
        rng = np.random.default_rng(31)
        true_gripper_T_camera = _transform([0.18, -0.08, 0.12], [0.04, -0.02, 0.09])
        true_base_T_board = _transform([-0.10, 0.15, 0.05], [0.55, -0.10, 0.25])
        samples = []
        for i in range(30):
            base_T_gripper = _transform(
                rng.normal(0.0, 0.45, size=3),
                [
                    0.25 + 0.30 * rng.random(),
                    -0.25 + 0.50 * rng.random(),
                    0.18 + 0.35 * rng.random(),
                ],
            )
            camera_T_board = invert_transform(true_gripper_T_camera) @ invert_transform(base_T_gripper) @ true_base_T_board
            camera_T_board = camera_T_board @ _transform(
                rng.normal(0.0, np.deg2rad(0.02), size=3),
                rng.normal(0.0, 0.00015, size=3),
            )
            samples.append(
                WristCalibrationSample(
                    index=i,
                    image_path=f"samples/{i:04d}.png",
                    base_T_gripper=base_T_gripper.tolist(),
                    camera_T_board=camera_T_board.tolist(),
                    corner_count=40,
                    reprojection_rmse_px=0.2,
                )
            )

        session = WristCalibrationSession(
            profile="standard",
            board=get_board_profile("standard").to_dict(),
            intrinsics=CameraIntrinsics(
                camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
                dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
                image_size=(1280, 720),
            ),
            samples=samples,
        )
        result, report = solve_wrist_extrinsics(
            session,
            config=WristSolveConfig(min_samples=20, max_outlier_fraction=0.0),
        )

        estimated_gripper_T_camera = np.asarray(result.gripper_T_camera)
        estimated_base_T_board = np.asarray(result.base_T_board)
        self.assertLess(translation_error_m(estimated_gripper_T_camera, true_gripper_T_camera), 0.001)
        self.assertLess(rotation_error_deg(estimated_gripper_T_camera, true_gripper_T_camera), 0.2)
        self.assertLess(translation_error_m(estimated_base_T_board, true_base_T_board), 0.001)
        self.assertLess(rotation_error_deg(estimated_base_T_board, true_base_T_board), 0.2)
        self.assertLess(report["solver"]["median_translation_error_mm"], 1.0)

    def test_web_runtime_preview_and_capture_with_fake_hardware(self):
        from global_camera_calibration.charuco import generate_board_image
        from wrist_camera_calibration.web import WristCalibrationWebRuntime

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
                pass

            def capture_color(self):
                return image

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                raise AssertionError("capture should read pose directly")

            def close(self):
                pass

        with TemporaryDirectory() as tmp_dir:
            runtime = WristCalibrationWebRuntime(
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
            finally:
                runtime.close()

            self.assertGreater(len(jpeg), 1000)
            self.assertTrue(capture["saved"])
            self.assertEqual(state["calibration_count"], 1)

    def test_web_runtime_solves_and_verifies_synthetic_session(self):
        from global_camera_calibration.charuco import generate_board_image
        from wrist_camera_calibration.web import WristCalibrationWebRuntime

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

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                return True

            def close(self):
                pass

        rng = np.random.default_rng(41)
        true_gripper_T_camera = _transform([0.12, -0.05, 0.10], [0.03, -0.01, 0.08])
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
            runtime = WristCalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            runtime.session.samples = samples
            runtime.session.save(f"{tmp_dir}/session.yaml")
            solved = runtime.solve()
            verified = runtime.verify()

            self.assertTrue(solved["state"]["has_result"])
            self.assertLess(solved["state"]["result"]["median_translation_error_mm"], 1.0)
            self.assertEqual(verified["report"]["sample_count"], 5)
            self.assertLess(verified["report"]["median_translation_error_mm"], 1.0)

    def test_web_http_state_and_preview_endpoints_with_fake_hardware(self):
        from global_camera_calibration.charuco import generate_board_image
        from wrist_camera_calibration.web import WristCalibrationRequestHandler, WristCalibrationWebRuntime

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

            def close(self):
                pass

        class FakeRobot:
            def connect(self):
                pass

            def get_base_T_gripper(self):
                return np.eye(4)

            def is_ready(self):
                return True

            def close(self):
                pass

        with TemporaryDirectory() as tmp_dir:
            runtime = WristCalibrationWebRuntime(
                camera=FakeCamera(),
                robot=FakeRobot(),
                intrinsics=intrinsics,
                profile="near",
                out_dir=tmp_dir,
            )
            runtime.open()

            class Handler(WristCalibrationRequestHandler):
                app_runtime = runtime

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                host, port = server.server_address[:2]
                state = json.loads(urlopen(f"http://{host}:{port}/api/state", timeout=5).read())
                preview = urlopen(f"http://{host}:{port}/api/preview.jpg", timeout=5).read()
            finally:
                server.shutdown()
                server.server_close()
                runtime.close()

            self.assertEqual(state["profile"], "near")
            self.assertGreater(len(preview), 1000)


if __name__ == "__main__":
    unittest.main()
