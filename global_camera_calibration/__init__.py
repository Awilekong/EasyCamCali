"""全局固定相机到机械臂基座的标定工具。"""

__all__ = [
    "BoardProfile",
    "CalibrationResult",
    "CalibrationSample",
    "CalibrationSession",
    "CameraInterface",
    "CameraIntrinsics",
    "GlobalCameraCalibrator",
    "RealSenseCamera",
    "RobotController",
    "RobotInterface",
    "get_board_profile",
    "list_board_profiles",
]


def __getattr__(name: str):
    if name == "GlobalCameraCalibrator":
        from .calibrator import GlobalCameraCalibrator

        return GlobalCameraCalibrator
    if name == "RealSenseCamera":
        from .realsense import RealSenseCamera

        return RealSenseCamera
    if name == "RobotController":
        from .robot import RobotController

        return RobotController
    if name in {"CameraInterface", "CameraIntrinsics", "RobotInterface"}:
        from .interfaces import CameraInterface, CameraIntrinsics, RobotInterface

        return {
            "CameraInterface": CameraInterface,
            "CameraIntrinsics": CameraIntrinsics,
            "RobotInterface": RobotInterface,
        }[name]
    if name in {"BoardProfile", "get_board_profile", "list_board_profiles"}:
        from .profiles import BoardProfile, get_board_profile, list_board_profiles

        return {
            "BoardProfile": BoardProfile,
            "get_board_profile": get_board_profile,
            "list_board_profiles": list_board_profiles,
        }[name]
    if name in {"CalibrationResult", "CalibrationSample", "CalibrationSession"}:
        from .session import CalibrationResult, CalibrationSample, CalibrationSession

        return {
            "CalibrationResult": CalibrationResult,
            "CalibrationSample": CalibrationSample,
            "CalibrationSession": CalibrationSession,
        }[name]
    raise AttributeError(name)
