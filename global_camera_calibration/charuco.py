from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import make_transform
from .interfaces import CameraIntrinsics
from .profiles import BoardProfile


@dataclass
class CharucoDetection:
    accepted: bool
    quality: str
    warnings: list[str]
    marker_count: int
    corner_count: int
    reprojection_rmse_px: float | None = None
    camera_T_board: np.ndarray | None = None
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    charuco_corners: np.ndarray | None = None
    charuco_ids: np.ndarray | None = None
    marker_corners: list[np.ndarray] = field(default_factory=list)
    marker_ids: np.ndarray | None = None


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "需要带 aruco 模块的 OpenCV。Linux 推荐安装 opencv-contrib-python-headless。"
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("当前 OpenCV 不包含 cv2.aruco，请安装 contrib 版本。")
    return cv2


@lru_cache(maxsize=16)
def _dictionary_by_name(dictionary_name: str):
    cv2 = _cv2()
    dictionary_id = getattr(cv2.aruco, dictionary_name)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dictionary_id)
    return cv2.aruco.Dictionary_get(dictionary_id)


def _dictionary(cv2, profile: BoardProfile):
    return _dictionary_by_name(profile.dictionary_name)


def _detector_parameters(cv2):
    if hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    return params


@lru_cache(maxsize=8)
def create_board(profile: BoardProfile):
    cv2 = _cv2()
    dictionary = _dictionary(cv2, profile)
    size = (profile.squares_x, profile.squares_y)
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            return cv2.aruco.CharucoBoard(
                size,
                profile.square_length_m,
                profile.marker_length_m,
                dictionary,
            )
        except TypeError:
            pass
    return cv2.aruco.CharucoBoard_create(
        profile.squares_x,
        profile.squares_y,
        profile.square_length_m,
        profile.marker_length_m,
        dictionary,
    )


def generate_board_image(profile: BoardProfile, dpi: int = 300, margin_fraction: float = 0.08) -> np.ndarray:
    board = create_board(profile)
    width_px = max(1, round(profile.board_width_m / 0.0254 * dpi))
    height_px = max(1, round(profile.board_height_m / 0.0254 * dpi))
    margin_px = round(min(width_px, height_px) * margin_fraction)
    image_size = (width_px, height_px)
    if hasattr(board, "generateImage"):
        return board.generateImage(image_size, marginSize=margin_px, borderBits=1)
    return board.draw(image_size, marginSize=margin_px, borderBits=1)


def save_board_image(profile: BoardProfile, out_path: str | Path, dpi: int = 300) -> Path:
    cv2 = _cv2()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image = generate_board_image(profile, dpi=dpi)
    if not cv2.imwrite(str(out_path), image):
        raise RuntimeError(f"写入标定板图片失败：{out_path}")
    return out_path


def _to_gray(image: np.ndarray, color_order: str):
    cv2 = _cv2()
    if image.ndim == 2:
        return image
    if color_order.lower() == "bgr":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _to_bgr(image: np.ndarray, color_order: str) -> np.ndarray:
    cv2 = _cv2()
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if color_order.lower() == "bgr":
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _detect_board(gray: np.ndarray, profile: BoardProfile, intrinsics: CameraIntrinsics):
    cv2 = _cv2()
    board = create_board(profile)
    dictionary = _dictionary(cv2, profile)
    camera_matrix = intrinsics.matrix_np()
    dist_coeffs = intrinsics.dist_np()
    if hasattr(cv2.aruco, "CharucoDetector"):
        charuco_params = None
        detector_params = _detector_parameters(cv2)
        try:
            charuco_params = cv2.aruco.CharucoParameters()
            charuco_params.cameraMatrix = camera_matrix
            charuco_params.distCoeffs = dist_coeffs
            if hasattr(cv2.aruco, "RefineParameters"):
                detector = cv2.aruco.CharucoDetector(
                    board,
                    charuco_params,
                    detector_params,
                    cv2.aruco.RefineParameters(),
                )
            else:
                detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)
        except Exception:
            detector = cv2.aruco.CharucoDetector(board)
            if charuco_params is not None and hasattr(detector, "setCharucoParameters"):
                detector.setCharucoParameters(charuco_params)
            if hasattr(detector, "setDetectorParameters"):
                detector.setDetectorParameters(detector_params)
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
        return board, charuco_corners, charuco_ids, marker_corners, marker_ids

    params = _detector_parameters(cv2)
    marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    if marker_ids is None or len(marker_ids) == 0:
        return board, None, None, marker_corners, marker_ids
    _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board,
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
    )
    return board, charuco_corners, charuco_ids, marker_corners, marker_ids


def _match_points(board, charuco_corners: np.ndarray, charuco_ids: np.ndarray):
    if hasattr(board, "matchImagePoints"):
        obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)
        return np.asarray(obj_points, dtype=float), np.asarray(img_points, dtype=float)
    if hasattr(board, "getChessboardCorners"):
        all_corners = np.asarray(board.getChessboardCorners(), dtype=float)
    else:
        all_corners = np.asarray(board.chessboardCorners, dtype=float)
    ids = np.asarray(charuco_ids, dtype=int).reshape(-1)
    obj_points = all_corners[ids].reshape(-1, 1, 3)
    img_points = np.asarray(charuco_corners, dtype=float).reshape(-1, 1, 2)
    return obj_points, img_points


def detect_charuco(
    image: np.ndarray,
    intrinsics: CameraIntrinsics,
    profile: BoardProfile,
    color_order: str = "rgb",
) -> CharucoDetection:
    cv2 = _cv2()
    gray = _to_gray(image, color_order=color_order)
    board, charuco_corners, charuco_ids, marker_corners, marker_ids = _detect_board(
        gray,
        profile,
        intrinsics,
    )
    marker_count = 0 if marker_ids is None else int(len(marker_ids))
    corner_count = 0 if charuco_ids is None else int(len(charuco_ids))
    warnings: list[str] = []

    if corner_count < profile.min_charuco_corners:
        return CharucoDetection(
            accepted=False,
            quality="rejected",
            warnings=[f"至少需要 {profile.min_charuco_corners} 个 ChArUco 角点，当前为 {corner_count} 个"],
            marker_count=marker_count,
            corner_count=corner_count,
            charuco_corners=charuco_corners,
            charuco_ids=charuco_ids,
            marker_corners=marker_corners or [],
            marker_ids=marker_ids,
        )

    obj_points, img_points = _match_points(board, charuco_corners, charuco_ids)
    ok, rvec, tvec = cv2.solvePnP(
        obj_points,
        img_points,
        intrinsics.matrix_np(),
        intrinsics.dist_np(),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return CharucoDetection(
            accepted=False,
            quality="rejected",
            warnings=["solvePnP 位姿估计失败"],
            marker_count=marker_count,
            corner_count=corner_count,
            charuco_corners=charuco_corners,
            charuco_ids=charuco_ids,
            marker_corners=marker_corners or [],
            marker_ids=marker_ids,
        )

    projected, _ = cv2.projectPoints(obj_points, rvec, tvec, intrinsics.matrix_np(), intrinsics.dist_np())
    diff = projected.reshape(-1, 2) - img_points.reshape(-1, 2)
    rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    img_h, img_w = gray.shape[:2]
    margin_px = min(img_w, img_h) * profile.edge_margin_fraction
    corners_2d = img_points.reshape(-1, 2)
    if (
        np.min(corners_2d[:, 0]) < margin_px
        or np.max(corners_2d[:, 0]) > img_w - margin_px
        or np.min(corners_2d[:, 1]) < margin_px
        or np.max(corners_2d[:, 1]) > img_h - margin_px
    ):
        warnings.append("标定板太靠近图像边缘")

    dark_fraction = float(np.mean(gray < 5))
    saturated_fraction = float(np.mean(gray > 250))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if dark_fraction > 0.60:
        warnings.append("图像严重欠曝")
    if saturated_fraction > 0.60:
        warnings.append("图像严重过曝")
    if laplacian_var < 20.0:
        warnings.append("图像可能严重模糊")

    accepted = rmse <= profile.warn_reprojection_rmse_px and not any(
        warning.startswith("图像严重") or warning == "标定板太靠近图像边缘"
        for warning in warnings
    )
    quality = "accepted" if rmse <= profile.accept_reprojection_rmse_px and accepted else "warning"
    if not accepted:
        quality = "rejected"
    if rmse > profile.warn_reprojection_rmse_px:
        warnings.append(f"重投影 RMSE {rmse:.3f}px 超过 {profile.warn_reprojection_rmse_px:.3f}px")
    elif rmse > profile.accept_reprojection_rmse_px:
        warnings.append(f"重投影 RMSE {rmse:.3f}px 高于理想阈值")

    rotation, _ = cv2.Rodrigues(rvec)
    camera_T_board = make_transform(rotation, tvec.reshape(3))
    return CharucoDetection(
        accepted=accepted,
        quality=quality,
        warnings=warnings,
        marker_count=marker_count,
        corner_count=corner_count,
        reprojection_rmse_px=rmse,
        camera_T_board=camera_T_board,
        rvec=rvec,
        tvec=tvec,
        charuco_corners=charuco_corners,
        charuco_ids=charuco_ids,
        marker_corners=marker_corners or [],
        marker_ids=marker_ids,
    )


def draw_detection(
    image: np.ndarray,
    detection: CharucoDetection,
    intrinsics: CameraIntrinsics,
    axis_length_m: float,
    color_order: str = "rgb",
    show_marker_ids: bool = False,
) -> np.ndarray:
    cv2 = _cv2()
    canvas = _to_bgr(image, color_order=color_order)
    img_h, img_w = canvas.shape[:2]
    scale = max(1.0, min(img_h, img_w) / 720.0)
    line_thickness = max(3, int(round(3 * scale)))
    point_radius = max(5, int(round(5 * scale)))
    quality_color = _quality_color_bgr(detection.quality)

    if detection.marker_ids is not None and detection.marker_corners:
        marker_ids = detection.marker_ids.reshape(-1)
        for corners, marker_id in zip(detection.marker_corners, marker_ids):
            points = np.asarray(corners, dtype=float).reshape(-1, 2).round().astype(int)
            cv2.polylines(canvas, [points], True, (0, 185, 255), line_thickness, cv2.LINE_AA)
            if show_marker_ids:
                center = points.mean(axis=0).round().astype(int)
                cv2.circle(canvas, tuple(center), point_radius + 3, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(int(marker_id)),
                    (int(center[0]) - 10, int(center[1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * scale,
                    (255, 255, 255),
                    max(1, int(round(1.5 * scale))),
                    cv2.LINE_AA,
                )
    if detection.charuco_ids is not None and detection.charuco_corners is not None:
        points = np.asarray(detection.charuco_corners, dtype=float).reshape(-1, 2)
        if len(points) >= 3:
            hull = cv2.convexHull(points.round().astype(int))
            cv2.polylines(canvas, [hull], True, quality_color, line_thickness + 2, cv2.LINE_AA)
        for point in points:
            center = tuple(point.round().astype(int))
            cv2.circle(canvas, center, point_radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, center, point_radius, quality_color, -1, cv2.LINE_AA)
    if detection.rvec is not None and detection.tvec is not None:
        cv2.drawFrameAxes(
            canvas,
            intrinsics.matrix_np(),
            intrinsics.dist_np(),
            detection.rvec,
            detection.tvec,
            axis_length_m,
            line_thickness,
        )
    status_map = {"accepted": "通过", "warning": "警告", "rejected": "拒绝"}
    fallback_status_map = {"accepted": "OK", "warning": "WARNING", "rejected": "REJECT"}
    status = status_map.get(detection.quality, detection.quality)
    fallback_status = fallback_status_map.get(detection.quality, detection.quality.upper())
    rmse = "无" if detection.reprojection_rmse_px is None else f"{detection.reprojection_rmse_px:.3f}px"
    fallback_rmse = "none" if detection.reprojection_rmse_px is None else f"{detection.reprojection_rmse_px:.3f}px"
    lines = [
        f"{status} | ArUco={detection.marker_count} | ChArUco={detection.corner_count} | RMSE={rmse}",
    ]
    fallback_lines = [
        f"{fallback_status} | ArUco={detection.marker_count} | ChArUco={detection.corner_count} | RMSE={fallback_rmse}",
    ]
    if detection.warnings:
        lines.append(detection.warnings[0])
        fallback_lines.append("请查看网页状态栏的中文提示")
    elif detection.corner_count == 0:
        lines.append("未检测到标定板，请调整距离、光照或朝向")
        fallback_lines.append("Board not detected")
    _draw_status_panel(cv2, canvas, lines, fallback_lines, quality_color, scale)
    return canvas


def _quality_color_bgr(quality: str) -> tuple[int, int, int]:
    if quality == "accepted":
        return (80, 220, 120)
    if quality == "warning":
        return (0, 190, 255)
    return (60, 90, 255)


def _draw_status_panel(
    cv2,
    canvas: np.ndarray,
    lines: list[str],
    fallback_lines: list[str],
    color: tuple[int, int, int],
    scale: float,
) -> None:
    if _draw_status_panel_pillow(cv2, canvas, lines, color, scale):
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62 * scale
    thickness = max(2, int(round(2 * scale)))
    padding = max(10, int(round(10 * scale)))
    gap = max(8, int(round(8 * scale)))
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in fallback_lines]
    width = max(size[0] for size in sizes) + padding * 2
    line_height = max(size[1] for size in sizes) + gap
    height = line_height * len(fallback_lines) + padding

    panel = canvas.copy()
    cv2.rectangle(panel, (12, 12), (12 + width, 12 + height), (15, 23, 42), -1)
    cv2.rectangle(panel, (12, 12), (12 + width, 12 + height), color, max(2, int(round(2 * scale))))
    cv2.addWeighted(panel, 0.78, canvas, 0.22, 0, canvas)

    y = 12 + padding + sizes[0][1]
    for line in fallback_lines:
        cv2.putText(canvas, line, (12 + padding, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height


def _draw_status_panel_pillow(
    cv2,
    canvas: np.ndarray,
    lines: list[str],
    color: tuple[int, int, int],
    scale: float,
) -> bool:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    font = _load_chinese_font(max(16, int(round(19 * scale))))
    if font is None:
        return False

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    padding = max(10, int(round(10 * scale)))
    gap = max(6, int(round(6 * scale)))
    x0 = y0 = 12
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    text_width = max(box[2] - box[0] for box in boxes)
    text_heights = [box[3] - box[1] for box in boxes]
    line_height = max(text_heights) + gap
    width = text_width + padding * 2
    height = line_height * len(lines) + padding
    rgb_color = (int(color[2]), int(color[1]), int(color[0]))

    draw.rounded_rectangle(
        (x0, y0, x0 + width, y0 + height),
        radius=max(4, int(round(5 * scale))),
        fill=(15, 23, 42, 210),
        outline=rgb_color + (255,),
        width=max(2, int(round(2 * scale))),
    )

    y = y0 + padding
    for line, box, text_height in zip(lines, boxes, text_heights):
        draw.text((x0 + padding, y - box[1]), line, font=font, fill=(255, 255, 255, 255))
        y += max(text_height, line_height - gap) + gap

    image = Image.alpha_composite(image, overlay).convert("RGB")
    canvas[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return True


@lru_cache(maxsize=16)
def _load_chinese_font(size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None

    for font_path in _chinese_font_candidates():
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size)
            except OSError:
                continue
    return None


def _chinese_font_candidates() -> list[Path]:
    return [
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
    ]
