from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .interfaces import CameraIntrinsics
from .io_utils import read_data, write_data


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CalibrationSample:
    index: int
    image_path: str
    base_T_gripper: list[list[float]]
    camera_T_board: list[list[float]]
    corner_count: int
    reprojection_rmse_px: float
    accepted: bool = True
    split: str = "calibration"
    debug_image_path: str | None = None
    quality: str = "accepted"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationSample":
        return cls(
            index=int(data["index"]),
            image_path=data["image_path"],
            base_T_gripper=data["base_T_gripper"],
            camera_T_board=data["camera_T_board"],
            corner_count=int(data["corner_count"]),
            reprojection_rmse_px=float(data["reprojection_rmse_px"]),
            accepted=bool(data.get("accepted", True)),
            split=data.get("split", "calibration"),
            debug_image_path=data.get("debug_image_path"),
            quality=data.get("quality", "accepted"),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class CalibrationSession:
    profile: str
    board: dict
    intrinsics: CameraIntrinsics
    samples: list[CalibrationSample] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    units: str = "meter"

    def to_dict(self) -> dict:
        return {
            "profile": self.profile,
            "board": self.board,
            "intrinsics": self.intrinsics.to_dict(),
            "samples": [sample.to_dict() for sample in self.samples],
            "created_at": self.created_at,
            "units": self.units,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationSession":
        return cls(
            profile=data["profile"],
            board=data["board"],
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            samples=[CalibrationSample.from_dict(item) for item in data.get("samples", [])],
            created_at=data.get("created_at", utc_now_iso()),
            units=data.get("units", "meter"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationSession":
        return cls.from_dict(read_data(path))

    def save(self, path: str | Path) -> None:
        write_data(path, self.to_dict())


@dataclass
class CalibrationResult:
    base_T_camera: list[list[float]]
    camera_T_base: list[list[float]]
    gripper_T_board: list[list[float]]
    intrinsics: CameraIntrinsics
    profile: str
    units: str
    solver: dict[str, Any]
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return {
            "base_T_camera": self.base_T_camera,
            "camera_T_base": self.camera_T_base,
            "gripper_T_board": self.gripper_T_board,
            "intrinsics": self.intrinsics.to_dict(),
            "profile": self.profile,
            "units": self.units,
            "solver": self.solver,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationResult":
        return cls(
            base_T_camera=data["base_T_camera"],
            camera_T_base=data["camera_T_base"],
            gripper_T_board=data["gripper_T_board"],
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            profile=data["profile"],
            units=data.get("units", "meter"),
            solver=data.get("solver", {}),
            created_at=data.get("created_at", utc_now_iso()),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationResult":
        return cls.from_dict(read_data(path))

    def save(self, path: str | Path) -> None:
        write_data(path, self.to_dict())
