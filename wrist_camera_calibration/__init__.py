"""腕部相机到机械臂末端的标定工具。"""

__all__ = [
    "WristCameraCalibrator",
    "WristCalibrationResult",
    "WristCalibrationSample",
    "WristCalibrationSession",
]


def __getattr__(name: str):
    if name == "WristCameraCalibrator":
        from .calibrator import WristCameraCalibrator

        return WristCameraCalibrator
    if name in {"WristCalibrationResult", "WristCalibrationSample", "WristCalibrationSession"}:
        from .session import WristCalibrationResult, WristCalibrationSample, WristCalibrationSession

        return {
            "WristCalibrationResult": WristCalibrationResult,
            "WristCalibrationSample": WristCalibrationSample,
            "WristCalibrationSession": WristCalibrationSession,
        }[name]
    raise AttributeError(name)
