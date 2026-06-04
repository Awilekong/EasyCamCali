from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass
class CameraIntrinsics:
    camera_matrix: list[list[float]]
    dist_coeffs: list[float]
    image_size: tuple[int, int] | None = None
    camera_frame: str = "opencv_optical_frame"
    distortion_model: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.image_size is not None:
            data["image_size"] = list(self.image_size)
        else:
            data.pop("image_size", None)
        if self.distortion_model is None:
            data.pop("distortion_model", None)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        image_size = data.get("image_size")
        return cls(
            camera_matrix=data["camera_matrix"],
            dist_coeffs=list(data.get("dist_coeffs", [])),
            image_size=tuple(image_size) if image_size is not None else None,
            camera_frame=data.get("camera_frame", "opencv_optical_frame"),
            distortion_model=data.get("distortion_model"),
        )

    def matrix_np(self) -> Any:
        import numpy as np

        return np.asarray(self.camera_matrix, dtype=float)

    def dist_np(self) -> Any:
        import numpy as np

        return np.asarray(self.dist_coeffs, dtype=float).reshape(-1, 1)


class CameraInterface(Protocol):
    def open(self) -> None:
        ...

    def get_intrinsics(self) -> CameraIntrinsics:
        ...

    def capture_color(self) -> Any:
        ...

    def capture_depth(self) -> Any:
        ...

    def close(self) -> None:
        ...


class RobotInterface(Protocol):
    def connect(self) -> None:
        ...

    def get_base_T_gripper(self) -> Any:
        ...

    def is_ready(self) -> bool:
        ...

    def move_to_base_xyz(self, xyz: Any) -> None:
        ...

    def close(self) -> None:
        ...


class UnimplementedCamera:
    def __init__(self, camera_id: str | None = None) -> None:
        self.camera_id = camera_id

    def open(self) -> None:
        raise NotImplementedError(
            "尚未实现 CameraInterface。请通过 --camera-driver module:Class 传入相机驱动，"
            "或在 Python 中传入你自己的相机对象。"
        )

    def get_intrinsics(self) -> CameraIntrinsics:
        raise NotImplementedError("尚未实现 CameraInterface.get_intrinsics()。")

    def capture_color(self) -> Any:
        raise NotImplementedError("尚未实现 CameraInterface.capture_color()。")

    def capture_depth(self) -> Any:
        raise NotImplementedError("尚未实现 CameraInterface.capture_depth()。")

    def close(self) -> None:
        return None


class UnimplementedRobot:
    def connect(self) -> None:
        raise NotImplementedError(
            "尚未实现 RobotInterface。请在 global_camera_calibration/robot.py 中填写 RobotController，"
            "或通过高级参数 --robot-driver module:Class 传入外部机械臂类。"
        )

    def get_base_T_gripper(self) -> Any:
        raise NotImplementedError("尚未实现 RobotInterface.get_base_T_gripper()。")

    def is_ready(self) -> bool:
        return False

    def move_to_base_xyz(self, xyz: Any) -> None:
        raise NotImplementedError("尚未实现 RobotInterface.move_to_base_xyz()。")

    def close(self) -> None:
        return None
