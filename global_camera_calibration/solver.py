from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares

from .geometry import (
    as_transform,
    average_transforms,
    invert_transform,
    make_transform,
    pose_residual,
    rotation_error_deg,
    transform_from_vector,
    translation_error_m,
    vector_from_transform,
)
from .session import CalibrationResult, CalibrationSample, CalibrationSession


@dataclass
class SolveConfig:
    min_samples: int = 18
    max_outlier_fraction: float = 0.20
    translation_sigma_m: float = 0.005
    rotation_sigma_deg: float = 1.0
    loss: str = "soft_l1"
    max_nfev: int = 2000


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "手眼标定初值需要 OpenCV。Linux 推荐安装 opencv-contrib-python-headless。"
        ) from exc
    return cv2


def _accepted_calibration_samples(session: CalibrationSession) -> list[CalibrationSample]:
    return [
        sample
        for sample in session.samples
        if sample.accepted and sample.split == "calibration"
    ]


def _matrices(samples: Iterable[CalibrationSample]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    base_T_gripper = []
    camera_T_board = []
    for sample in samples:
        base_T_gripper.append(as_transform(sample.base_T_gripper, f"sample {sample.index} base_T_gripper"))
        camera_T_board.append(as_transform(sample.camera_T_board, f"sample {sample.index} camera_T_board"))
    return base_T_gripper, camera_T_board


def _initial_from_opencv(
    base_T_gripper: list[np.ndarray],
    camera_T_board: list[np.ndarray],
    config: SolveConfig,
) -> tuple[np.ndarray, np.ndarray, dict]:
    cv2 = _cv2()
    base_T_gripper_inv = [invert_transform(item) for item in base_T_gripper]
    methods = [
        getattr(cv2, "CALIB_HAND_EYE_PARK", None),
        getattr(cv2, "CALIB_HAND_EYE_TSAI", None),
        getattr(cv2, "CALIB_HAND_EYE_HORAUD", None),
        getattr(cv2, "CALIB_HAND_EYE_DANIILIDIS", None),
        getattr(cv2, "CALIB_HAND_EYE_ANDREFF", None),
    ]
    methods = [method for method in methods if method is not None]
    candidates = []
    for method in methods:
        try:
            rotation, translation = cv2.calibrateHandEye(
                [item[:3, :3] for item in base_T_gripper_inv],
                [item[:3, 3].reshape(3, 1) for item in base_T_gripper_inv],
                [item[:3, :3] for item in camera_T_board],
                [item[:3, 3].reshape(3, 1) for item in camera_T_board],
                method=method,
            )
        except Exception:
            continue
        base_T_camera = make_transform(rotation, np.asarray(translation, dtype=float).reshape(3))
        gripper_T_board = _estimate_gripper_T_board(base_T_gripper, camera_T_board, base_T_camera)
        errors = compute_sample_errors(base_T_gripper, camera_T_board, base_T_camera, gripper_T_board, config)
        score = float(np.median([item["combined_score"] for item in errors]))
        candidates.append((score, method, base_T_camera, gripper_T_board))
    if not candidates:
        raise RuntimeError("OpenCV 手眼标定初值求解失败，所有可用方法都未成功。")
    candidates.sort(key=lambda item: item[0])
    score, method, base_T_camera, gripper_T_board = candidates[0]
    return base_T_camera, gripper_T_board, {"method": int(method), "median_combined_score": score}


def _estimate_gripper_T_board(
    base_T_gripper: list[np.ndarray],
    camera_T_board: list[np.ndarray],
    base_T_camera: np.ndarray,
) -> np.ndarray:
    candidates = [
        invert_transform(base_T_gripper_i) @ base_T_camera @ camera_T_board_i
        for base_T_gripper_i, camera_T_board_i in zip(base_T_gripper, camera_T_board)
    ]
    return average_transforms(candidates)


def _pack(base_T_camera: np.ndarray, gripper_T_board: np.ndarray) -> np.ndarray:
    return np.concatenate([vector_from_transform(base_T_camera), vector_from_transform(gripper_T_board)])


def _unpack(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vector = np.asarray(vector, dtype=float).reshape(12)
    return transform_from_vector(vector[:6]), transform_from_vector(vector[6:])


def _residual_vector(
    vector: np.ndarray,
    base_T_gripper: list[np.ndarray],
    camera_T_board: list[np.ndarray],
    config: SolveConfig,
) -> np.ndarray:
    base_T_camera, gripper_T_board = _unpack(vector)
    residuals = []
    for base_T_gripper_i, camera_T_board_i in zip(base_T_gripper, camera_T_board):
        left = base_T_gripper_i @ gripper_T_board
        right = base_T_camera @ camera_T_board_i
        residuals.append(
            pose_residual(
                left,
                right,
                translation_sigma_m=config.translation_sigma_m,
                rotation_sigma_deg=config.rotation_sigma_deg,
            )
        )
    return np.concatenate(residuals)


def _optimize(
    base_T_gripper: list[np.ndarray],
    camera_T_board: list[np.ndarray],
    initial_base_T_camera: np.ndarray,
    initial_gripper_T_board: np.ndarray,
    config: SolveConfig,
):
    result = least_squares(
        _residual_vector,
        _pack(initial_base_T_camera, initial_gripper_T_board),
        args=(base_T_gripper, camera_T_board, config),
        loss=config.loss,
        f_scale=1.0,
        max_nfev=config.max_nfev,
    )
    base_T_camera, gripper_T_board = _unpack(result.x)
    return base_T_camera, gripper_T_board, result


def compute_sample_errors(
    base_T_gripper: list[np.ndarray],
    camera_T_board: list[np.ndarray],
    base_T_camera: np.ndarray,
    gripper_T_board: np.ndarray,
    config: SolveConfig,
    sample_indices: list[int] | None = None,
) -> list[dict]:
    rows = []
    if sample_indices is None:
        sample_indices = list(range(len(base_T_gripper)))
    for sample_index, base_T_gripper_i, camera_T_board_i in zip(sample_indices, base_T_gripper, camera_T_board):
        left = base_T_gripper_i @ gripper_T_board
        right = base_T_camera @ camera_T_board_i
        t_err = translation_error_m(left, right)
        r_err = rotation_error_deg(left, right)
        combined = float(
            np.sqrt((t_err / config.translation_sigma_m) ** 2 + (r_err / config.rotation_sigma_deg) ** 2)
        )
        rows.append(
            {
                "sample_index": int(sample_index),
                "translation_error_m": float(t_err),
                "translation_error_mm": float(t_err * 1000.0),
                "rotation_error_deg": float(r_err),
                "combined_score": combined,
            }
        )
    return rows


def _select_inliers(errors: list[dict], sample_count: int, config: SolveConfig) -> tuple[list[int], list[int], float]:
    scores = np.asarray([item["combined_score"] for item in errors], dtype=float)
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    threshold = max(3.0, median + 3.0 * 1.4826 * mad)
    max_remove = int(np.floor(sample_count * config.max_outlier_fraction))
    max_remove = min(max_remove, max(0, sample_count - config.min_samples))
    candidates = [i for i, score in enumerate(scores) if score > threshold]
    candidates.sort(key=lambda i: scores[i], reverse=True)
    outlier_positions = candidates[:max_remove]
    outlier_set = set(outlier_positions)
    inlier_positions = [i for i in range(sample_count) if i not in outlier_set]
    return inlier_positions, outlier_positions, threshold


def solve_extrinsics(
    session: CalibrationSession,
    config: SolveConfig | None = None,
    initial_base_T_camera: np.ndarray | None = None,
    initial_gripper_T_board: np.ndarray | None = None,
) -> tuple[CalibrationResult, dict]:
    config = config or SolveConfig()
    samples = _accepted_calibration_samples(session)
    if len(samples) < config.min_samples:
        raise ValueError(f"至少需要 {config.min_samples} 个有效标定样本，当前为 {len(samples)} 个")

    base_T_gripper, camera_T_board = _matrices(samples)
    init_info = {"source": "provided"}
    if initial_base_T_camera is None:
        initial_base_T_camera, initial_gripper_T_board, init_info = _initial_from_opencv(
            base_T_gripper,
            camera_T_board,
            config,
        )
        init_info["source"] = "opencv_calibrateHandEye_eye_to_hand"
    elif initial_gripper_T_board is None:
        initial_gripper_T_board = _estimate_gripper_T_board(
            base_T_gripper,
            camera_T_board,
            initial_base_T_camera,
        )

    assert initial_gripper_T_board is not None
    base_T_camera, gripper_T_board, first_result = _optimize(
        base_T_gripper,
        camera_T_board,
        initial_base_T_camera,
        initial_gripper_T_board,
        config,
    )
    first_errors = compute_sample_errors(
        base_T_gripper,
        camera_T_board,
        base_T_camera,
        gripper_T_board,
        config,
        sample_indices=[sample.index for sample in samples],
    )
    inlier_positions, outlier_positions, outlier_threshold = _select_inliers(
        first_errors,
        len(samples),
        config,
    )

    final_base_T_camera = base_T_camera
    final_gripper_T_board = gripper_T_board
    final_result = first_result
    if outlier_positions:
        inlier_bg = [base_T_gripper[i] for i in inlier_positions]
        inlier_cb = [camera_T_board[i] for i in inlier_positions]
        final_base_T_camera, final_gripper_T_board, final_result = _optimize(
            inlier_bg,
            inlier_cb,
            base_T_camera,
            gripper_T_board,
            config,
        )

    final_errors = compute_sample_errors(
        base_T_gripper,
        camera_T_board,
        final_base_T_camera,
        final_gripper_T_board,
        config,
        sample_indices=[sample.index for sample in samples],
    )
    outlier_sample_indices = {samples[i].index for i in outlier_positions}
    for row in final_errors:
        row["outlier"] = row["sample_index"] in outlier_sample_indices

    inlier_errors = [row for row in final_errors if not row["outlier"]]
    translation_errors = np.asarray([row["translation_error_mm"] for row in inlier_errors], dtype=float)
    rotation_errors = np.asarray([row["rotation_error_deg"] for row in inlier_errors], dtype=float)
    solver_info = {
        "config": asdict(config),
        "initialization": init_info,
        "sample_count": len(samples),
        "inlier_count": len(inlier_errors),
        "outlier_count": len(outlier_positions),
        "outlier_threshold_combined_score": float(outlier_threshold),
        "least_squares_success": bool(final_result.success),
        "least_squares_message": str(final_result.message),
        "least_squares_cost": float(final_result.cost),
        "median_translation_error_mm": float(np.median(translation_errors)) if len(translation_errors) else None,
        "max_translation_error_mm": float(np.max(translation_errors)) if len(translation_errors) else None,
        "median_rotation_error_deg": float(np.median(rotation_errors)) if len(rotation_errors) else None,
        "max_rotation_error_deg": float(np.max(rotation_errors)) if len(rotation_errors) else None,
    }
    result = CalibrationResult(
        base_T_camera=final_base_T_camera.tolist(),
        camera_T_base=invert_transform(final_base_T_camera).tolist(),
        gripper_T_board=final_gripper_T_board.tolist(),
        intrinsics=session.intrinsics,
        profile=session.profile,
        units=session.units,
        solver=solver_info,
    )
    report = {
        "solver": solver_info,
        "samples": final_errors,
    }
    return result, report
