from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from global_camera_calibration.charuco import detect_charuco, draw_detection, save_board_image
from global_camera_calibration.geometry import as_transform
from global_camera_calibration.interfaces import CameraInterface, CameraIntrinsics, RobotInterface
from global_camera_calibration.io_utils import read_data, write_data
from global_camera_calibration.profiles import get_board_profile

from .session import WristCalibrationResult, WristCalibrationSample, WristCalibrationSession
from .solver import WristSolveConfig, compute_sample_errors, solve_wrist_extrinsics


@dataclass
class CaptureOneResult:
    saved: bool
    message: str
    detection: dict
    sample: WristCalibrationSample | None = None


def load_intrinsics(path: str | Path) -> CameraIntrinsics:
    return CameraIntrinsics.from_dict(read_data(path))


def _session_file(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir() or path.suffix == "":
        return path / "session.yaml"
    return path


def _image_to_bgr(image: np.ndarray, color_order: str) -> np.ndarray:
    import cv2

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if color_order.lower() == "bgr":
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


class WristCameraCalibrator:
    def generate_board(self, profile: str, out_path: str | Path, dpi: int = 300) -> Path:
        board_profile = get_board_profile(profile)
        out_path = Path(out_path)
        if out_path.suffix == "":
            out_path.mkdir(parents=True, exist_ok=True)
            image_path = out_path / f"charuco_{profile}.png"
        else:
            image_path = out_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
        save_board_image(board_profile, image_path, dpi=dpi)
        write_data(
            image_path.with_suffix(".yaml"),
            {
                "profile": board_profile.to_dict(),
                "print_dpi": dpi,
                "print_width_m": board_profile.board_width_m,
                "print_height_m": board_profile.board_height_m,
                "note": "请按 100% 比例打印，并将标定板固定在桌面、墙面或刚性支架上。",
            },
        )
        return image_path

    def create_session(
        self,
        profile: str,
        intrinsics: CameraIntrinsics,
        out_dir: str | Path,
        overwrite: bool = False,
    ) -> WristCalibrationSession:
        board_profile = get_board_profile(profile)
        session_path = Path(out_dir) / "session.yaml"
        if session_path.exists() and not overwrite:
            return WristCalibrationSession.load(session_path)
        session = WristCalibrationSession(
            profile=board_profile.name,
            board=board_profile.to_dict(),
            intrinsics=intrinsics,
        )
        session.save(session_path)
        return session

    def detect_preview(
        self,
        camera: CameraInterface,
        intrinsics: CameraIntrinsics,
        profile: str,
        color_order: str = "rgb",
    ) -> tuple[np.ndarray, dict]:
        board_profile = get_board_profile(profile)
        frame = camera.capture_color()
        detection = detect_charuco(
            frame,
            intrinsics=intrinsics,
            profile=board_profile,
            color_order=color_order,
        )
        overlay = draw_detection(
            frame,
            detection,
            intrinsics=intrinsics,
            axis_length_m=board_profile.square_length_m * 1.2,
            color_order=color_order,
        )
        return overlay, _detection_summary(detection)

    def capture_one(
        self,
        camera: CameraInterface,
        robot: RobotInterface,
        session: WristCalibrationSession,
        out_dir: str | Path,
        split: str,
        color_order: str = "rgb",
    ) -> CaptureOneResult:
        board_profile = get_board_profile(session.profile)
        out_dir = Path(out_dir)
        sample_dir = out_dir / "samples"
        debug_dir = out_dir / "debug"
        sample_dir.mkdir(parents=True, exist_ok=True)
        debug_dir.mkdir(parents=True, exist_ok=True)

        frame = camera.capture_color()
        detection = detect_charuco(
            frame,
            intrinsics=session.intrinsics,
            profile=board_profile,
            color_order=color_order,
        )
        summary = _detection_summary(detection)
        if split not in {"calibration", "validation"}:
            return CaptureOneResult(False, "样本类型无效，只能是 calibration 或 validation。", summary)
        if not detection.accepted:
            return CaptureOneResult(False, "当前画面未达到保存标准：" + "；".join(detection.warnings), summary)
        try:
            base_T_gripper = as_transform(robot.get_base_T_gripper()).tolist()
        except Exception as exc:
            return CaptureOneResult(False, f"无法读取机械臂当前位姿，未保存样本：{exc}", summary)
        assert detection.camera_T_board is not None

        overlay = draw_detection(
            frame,
            detection,
            intrinsics=session.intrinsics,
            axis_length_m=board_profile.square_length_m * 1.2,
            color_order=color_order,
        )
        sample_index = _next_sample_index(session.samples)
        image_rel = f"samples/{sample_index:04d}.png"
        debug_rel = f"debug/{sample_index:04d}.png"
        import cv2

        cv2.imwrite(str(out_dir / image_rel), _image_to_bgr(frame, color_order))
        cv2.imwrite(str(out_dir / debug_rel), overlay)
        sample = WristCalibrationSample(
            index=sample_index,
            image_path=image_rel,
            debug_image_path=debug_rel,
            base_T_gripper=base_T_gripper,
            camera_T_board=detection.camera_T_board.tolist(),
            corner_count=detection.corner_count,
            reprojection_rmse_px=float(detection.reprojection_rmse_px or 0.0),
            accepted=True,
            split=split,
            quality=detection.quality,
            warnings=detection.warnings,
        )
        session.samples.append(sample)
        session.save(out_dir / "session.yaml")
        return CaptureOneResult(
            True,
            f"已保存{_split_label(split)}样本 {sample_index:04d}。",
            summary,
            sample,
        )

    def solve(
        self,
        session_path: str | Path,
        result_path: str | Path | None = None,
        report_path: str | Path | None = None,
        config: WristSolveConfig | None = None,
    ) -> WristCalibrationResult:
        session_file = _session_file(session_path)
        session = WristCalibrationSession.load(session_file)
        result, report = solve_wrist_extrinsics(session, config=config)
        result_path = Path(result_path) if result_path is not None else session_file.parent / "result.yaml"
        report_path = Path(report_path) if report_path is not None else session_file.parent / "report.json"
        result.save(result_path)
        write_data(report_path, report)
        return result

    def solve_unsaved(
        self,
        session_path: str | Path,
        config: WristSolveConfig | None = None,
    ) -> tuple[WristCalibrationResult, dict]:
        session_file = _session_file(session_path)
        session = WristCalibrationSession.load(session_file)
        return solve_wrist_extrinsics(session, config=config)

    def verify(
        self,
        session_path: str | Path,
        result_path: str | Path,
        report_path: str | Path | None = None,
        config: WristSolveConfig | None = None,
    ) -> dict:
        config = config or WristSolveConfig(min_samples=1)
        session = WristCalibrationSession.load(_session_file(session_path))
        result = WristCalibrationResult.load(result_path)
        samples = [sample for sample in session.samples if sample.accepted and sample.split == "validation"]
        split = "validation"
        if not samples:
            samples = [sample for sample in session.samples if sample.accepted]
            split = "all_accepted"
        base_T_gripper = [as_transform(sample.base_T_gripper) for sample in samples]
        camera_T_board = [as_transform(sample.camera_T_board) for sample in samples]
        errors = compute_sample_errors(
            base_T_gripper,
            camera_T_board,
            as_transform(result.gripper_T_camera),
            as_transform(result.base_T_board),
            config,
            sample_indices=[sample.index for sample in samples],
        )
        translation = np.asarray([row["translation_error_mm"] for row in errors], dtype=float)
        rotation = np.asarray([row["rotation_error_deg"] for row in errors], dtype=float)
        report = {
            "split": split,
            "sample_count": len(samples),
            "median_translation_error_mm": float(np.median(translation)) if len(translation) else None,
            "max_translation_error_mm": float(np.max(translation)) if len(translation) else None,
            "median_rotation_error_deg": float(np.median(rotation)) if len(rotation) else None,
            "max_rotation_error_deg": float(np.max(rotation)) if len(rotation) else None,
            "samples": errors,
        }
        if report_path is None:
            report_path = Path(result_path).parent / "verification_report.json"
        write_data(report_path, report)
        return report


def _split_label(split: str) -> str:
    return "验证" if split == "validation" else "标定"


def _next_sample_index(samples: list[WristCalibrationSample]) -> int:
    if not samples:
        return 0
    return max(int(sample.index) for sample in samples) + 1


def _detection_summary(detection) -> dict:
    return {
        "accepted": bool(detection.accepted),
        "quality": detection.quality,
        "quality_label": {"accepted": "通过", "warning": "警告", "rejected": "拒绝"}.get(
            detection.quality,
            detection.quality,
        ),
        "marker_count": int(detection.marker_count),
        "corner_count": int(detection.corner_count),
        "reprojection_rmse_px": detection.reprojection_rmse_px,
        "warnings": detection.warnings,
    }
