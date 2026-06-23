import unittest
from types import SimpleNamespace

import numpy as np

from global_camera_calibration.robot import RobotController, xarm_pose_to_base_T_gripper


class RobotControllerTests(unittest.TestCase):
    def test_xarm_pose_to_transform_converts_mm_to_m(self):
        transform = xarm_pose_to_base_T_gripper([100.0, -200.0, 300.0, 0.0, 0.0, 0.0])

        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(transform[:3, 3], [0.1, -0.2, 0.3], atol=1e-9)
        np.testing.assert_allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9)

    def test_xarm_pose_to_transform_uses_xyz_euler_order(self):
        transform = xarm_pose_to_base_T_gripper([0.0, 0.0, 0.0, 0.0, 0.0, 90.0])

        expected_rotation = np.array(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        np.testing.assert_allclose(transform[:3, :3], expected_rotation, atol=1e-9)

    def test_move_to_base_xyz_preserves_current_orientation(self):
        class FakeController:
            def __init__(self):
                self.config = SimpleNamespace(robot=SimpleNamespace(is_radian=False))
                self.state = SimpleNamespace(
                    connected=True,
                    mode=0,
                    state=2,
                    error_code=0,
                    warn_code=0,
                    position=np.asarray([500.0, 0.0, 200.0, 10.0, 20.0, 30.0], dtype=float),
                    angles=np.zeros(7),
                )
                self.move_calls = []

            def get_state(self):
                return self.state

            def move_pose(self, pose, *, wait=True):
                self.move_calls.append((np.asarray(pose, dtype=float), wait))

            def disconnect(self):
                pass

        fake = FakeController()
        robot = RobotController(move_wait=False)
        robot._controller = fake
        robot._connected = True

        robot.move_to_base_xyz([0.1, 0.2, 0.3])

        self.assertEqual(len(fake.move_calls), 1)
        target_pose, wait = fake.move_calls[0]
        np.testing.assert_allclose(target_pose, [100.0, 200.0, 300.0, 10.0, 20.0, 30.0], atol=1e-9)
        self.assertFalse(wait)

    def test_move_to_base_xyz_allows_recoverable_stopped_state(self):
        move_calls = []
        fake = SimpleNamespace(
            config=SimpleNamespace(robot=SimpleNamespace(is_radian=False)),
            get_state=lambda: SimpleNamespace(
                connected=True,
                mode=0,
                state=4,
                error_code=0,
                warn_code=0,
                position=np.asarray([500.0, 0.0, 200.0, 10.0, 20.0, 30.0], dtype=float),
                angles=np.zeros(7),
            ),
            move_pose=lambda pose, wait=True: move_calls.append((np.asarray(pose, dtype=float), wait)),
        )
        robot = RobotController(move_wait=False)
        robot._controller = fake
        robot._connected = True

        robot.move_to_base_xyz([0.1, 0.2, 0.3])

        self.assertEqual(len(move_calls), 1)

    def test_is_ready_accepts_xarm_sleeping_state(self):
        fake = SimpleNamespace(
            get_state=lambda: SimpleNamespace(
                connected=True,
                mode=0,
                state=2,
                error_code=0,
                warn_code=0,
            )
        )
        robot = RobotController()
        robot._controller = fake
        robot._connected = True

        self.assertTrue(robot.is_ready())

    def test_is_ready_rejects_xarm_stopped_state(self):
        fake = SimpleNamespace(
            get_state=lambda: SimpleNamespace(
                connected=True,
                mode=0,
                state=4,
                error_code=0,
                warn_code=0,
            )
        )
        robot = RobotController()
        robot._controller = fake
        robot._connected = True

        self.assertFalse(robot.is_ready())


if __name__ == "__main__":
    unittest.main()
