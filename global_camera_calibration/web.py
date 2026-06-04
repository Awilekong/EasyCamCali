from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from wrist_camera_calibration.calibrator import WristCameraCalibrator
from wrist_camera_calibration.session import WristCalibrationResult

from .calibrator import GlobalCameraCalibrator
from .geometry import as_transform
from .interfaces import CameraInterface, CameraIntrinsics, RobotInterface
from .io_utils import read_data
from .profiles import get_board_profile, list_board_profiles
from .session import CalibrationResult


@dataclass
class _ModeContext:
    mode: str
    label: str
    camera: CameraInterface | None
    intrinsics: CameraIntrinsics | None
    calibrator: Any
    result_type: Any
    out_dir: Path
    color_order: str
    profile: str
    available: bool = True
    unavailable_reason: str | None = None
    session: Any = None
    latest_detection: dict | None = None
    pending_result: Any | None = None
    pending_report: dict | None = None
    board_path: Path | None = None

    @property
    def result_path(self) -> Path:
        return self.out_dir / "result.yaml"

    @property
    def report_path(self) -> Path:
        return self.out_dir / "report.json"

    @property
    def verify_report_path(self) -> Path:
        return self.out_dir / "verification_report.json"

    @property
    def click_report_path(self) -> Path:
        return self.out_dir / "click_to_point_report.json"


class CalibrationWebRuntime:
    def __init__(
        self,
        camera: CameraInterface,
        robot: RobotInterface,
        intrinsics: CameraIntrinsics,
        profile: str,
        out_dir: str | Path,
        color_order: str = "rgb",
        wrist_camera: CameraInterface | None = None,
        wrist_intrinsics: CameraIntrinsics | None = None,
        initial_mode: str = "global",
    ) -> None:
        self.root_out_dir = Path(out_dir)
        self.robot = robot
        self.lock = threading.Lock()
        self.modes = {
            "global": _ModeContext(
                mode="global",
                label="全局相机",
                camera=camera,
                intrinsics=intrinsics,
                calibrator=GlobalCameraCalibrator(),
                result_type=CalibrationResult,
                out_dir=self.root_out_dir / "global",
                color_order=color_order,
                profile=profile,
            ),
            "wrist": _ModeContext(
                mode="wrist",
                label="腕部相机",
                camera=wrist_camera,
                intrinsics=wrist_intrinsics,
                calibrator=WristCameraCalibrator(),
                result_type=WristCalibrationResult,
                out_dir=self.root_out_dir / "wrist",
                color_order=color_order,
                profile=profile,
                available=wrist_camera is not None and wrist_intrinsics is not None,
                unavailable_reason="未提供腕部相机驱动或内参。" if wrist_camera is None or wrist_intrinsics is None else None,
            ),
        }
        if initial_mode not in self.modes:
            raise ValueError("初始标定类型只能是 global 或 wrist。")
        if not self.modes[initial_mode].available:
            initial_mode = "global"
        self.active_mode = initial_mode
        for context in self.modes.values():
            if context.available:
                self._load_profile(context, context.profile, overwrite_session=False)

    @property
    def session(self):
        return self._active_context().session

    @property
    def out_dir(self) -> Path:
        return self._active_context().out_dir

    @property
    def result_path(self) -> Path:
        return self._active_context().result_path

    @property
    def report_path(self) -> Path:
        return self._active_context().report_path

    @property
    def verify_report_path(self) -> Path:
        return self._active_context().verify_report_path

    @property
    def click_report_path(self) -> Path:
        return self._active_context().click_report_path

    @property
    def board_path(self) -> Path | None:
        return self._active_context().board_path

    def open(self) -> None:
        self.root_out_dir.mkdir(parents=True, exist_ok=True)
        opened: set[int] = set()
        for context in self.modes.values():
            if context.available and context.camera is not None and id(context.camera) not in opened:
                context.camera.open()
                opened.add(id(context.camera))
        self.robot.connect()

    def close(self) -> None:
        closed: set[int] = set()
        for context in self.modes.values():
            if context.available and context.camera is not None and id(context.camera) not in closed:
                context.camera.close()
                closed.add(id(context.camera))
        self.robot.close()

    def state(self) -> dict:
        context = self._active_context()
        calibration_count = len([s for s in context.session.samples if s.accepted and s.split == "calibration"])
        validation_count = len([s for s in context.session.samples if s.accepted and s.split == "validation"])
        saved_result = None
        if context.result_path.exists():
            loaded = context.result_type.load(context.result_path)
            saved_result = _result_summary(context.mode, loaded)
        pending_result = _result_summary(context.mode, context.pending_result) if context.pending_result is not None else None
        display_result = pending_result or saved_result
        return {
            "mode": context.mode,
            "modes": self._mode_summaries(),
            "mode_label": context.label,
            "mode_available": context.available,
            "profile": context.profile,
            "profiles": [_profile_summary(name) for name in list_board_profiles()],
            "can_switch_profile": len(_profile_switch_blockers(context)) == 0,
            "out_dir": str(context.out_dir),
            "calibration_count": calibration_count,
            "validation_count": validation_count,
            "target_count": 30,
            "min_calibration_count": 20,
            "recommended_validation_count": 5,
            "latest_detection": context.latest_detection,
            "has_result": context.result_path.exists(),
            "has_pending_result": pending_result is not None,
            "result_is_saved": display_result is not None and pending_result is None and saved_result is not None,
            "result": display_result,
            "saved_result_path": str(context.result_path),
            "ui": _mode_ui(context.mode),
        }

    def switch_mode(self, mode: str) -> dict:
        if mode not in self.modes:
            raise ValueError("未知标定类型。")
        context = self.modes[mode]
        if not context.available:
            raise ValueError(context.unavailable_reason or "该标定类型不可用。")
        self.active_mode = mode
        return {"message": f"已切换到{context.label}标定。", "state": self.state()}

    def switch_profile(self, profile: str) -> dict:
        context = self._active_context()
        get_board_profile(profile)
        if profile == context.profile:
            return {"message": f"当前已经是 {profile} 配置。", "state": self.state()}
        blockers = _profile_switch_blockers(context)
        if blockers:
            raise ValueError("当前不能切换标定板配置：" + "；".join(blockers))
        self._load_profile(context, profile, overwrite_session=True)
        context.latest_detection = None
        context.pending_result = None
        context.pending_report = None
        return {
            "message": f"已切换到 {profile} 配置，请下载并使用对应尺寸的 ChArUco 标定板。",
            "state": self.state(),
        }

    def preview_jpeg(self) -> bytes:
        import cv2

        context = self._active_context()
        with self.lock:
            overlay, detection = context.calibrator.detect_preview(
                context.camera,
                context.intrinsics,
                context.profile,
                color_order=context.color_order,
            )
            context.latest_detection = detection
        ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("预览图编码失败。")
        return encoded.tobytes()

    def capture(self, split: str) -> dict:
        context = self._active_context()
        with self.lock:
            result = context.calibrator.capture_one(
                context.camera,
                self.robot,
                context.session,
                context.out_dir,
                split,
                color_order=context.color_order,
            )
        return {
            "saved": result.saved,
            "message": result.message,
            "detection": result.detection,
            "sample": result.sample.to_dict() if result.sample is not None else None,
            "state": self.state(),
        }

    def solve(self) -> dict:
        context = self._active_context()
        context.session.save(context.out_dir / "session.yaml")
        result, report = context.calibrator.solve_unsaved(context.out_dir)
        context.pending_result = result
        context.pending_report = report
        return {
            "message": "外参求解完成，尚未保存。确认结果后请点击“保存外参”。",
            "result": result.to_dict(),
            "state": self.state(),
        }

    def save_result(self) -> dict:
        context = self._active_context()
        if context.pending_result is None:
            raise ValueError("当前没有待保存的外参，请先求解外参。")
        context.pending_result.save(context.result_path)
        context.report_path.write_text(
            json.dumps(context.pending_report or {}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        context.pending_result = None
        context.pending_report = None
        return {"message": f"外参已保存到 {context.result_path}。", "state": self.state()}

    def delete_result(self) -> dict:
        context = self._active_context()
        deleted: list[str] = []
        for path in [context.result_path, context.report_path, context.verify_report_path, context.click_report_path]:
            if path.exists():
                path.unlink()
                deleted.append(path.name)
        context.pending_result = None
        context.pending_report = None
        if deleted:
            message = "已删除外参结果和相关报告；采集样本已保留。"
        else:
            message = "当前没有已保存外参；待保存结果已丢弃。"
        return {"message": message, "deleted": deleted, "state": self.state()}

    def verify(self) -> dict:
        context = self._active_context()
        if context.pending_result is not None:
            raise ValueError("当前有待保存外参，请先保存或删除后再验证。")
        context.session.save(context.out_dir / "session.yaml")
        report = context.calibrator.verify(context.out_dir, context.result_path, context.verify_report_path)
        return {"message": "验证完成。", "report": report, "state": self.state()}

    def click_to_point(self, payload: dict) -> dict:
        context = self._active_context()
        if context.pending_result is not None:
            raise ValueError("当前有待保存外参，请先保存或删除后再进行点击到点验证。")
        if not context.result_path.exists():
            raise ValueError("请先完成外参求解，再进行点击到点验证。")
        u = int(payload["u"])
        v = int(payload["v"])
        window = int(payload.get("window", 7))
        hover_offset_m = float(payload.get("hover_offset_m", 0.05))
        depth = np.asarray(context.camera.capture_depth(), dtype=float)
        z_m, valid_ratio = _median_depth_m(depth, u, v, window)
        if z_m <= 0:
            raise ValueError("点击位置附近没有有效深度，请点击方块顶面中央等深度稳定区域。")
        camera_matrix = context.intrinsics.matrix_np()
        x_m = (u - camera_matrix[0, 2]) * z_m / camera_matrix[0, 0]
        y_m = (v - camera_matrix[1, 2]) * z_m / camera_matrix[1, 1]
        p_camera = np.asarray([x_m, y_m, z_m, 1.0], dtype=float)
        result = context.result_type.load(context.result_path)
        if context.mode == "wrist":
            base_T_gripper = as_transform(self.robot.get_base_T_gripper(), "base_T_gripper")
            gripper_T_camera = as_transform(result.gripper_T_camera, "gripper_T_camera")
            p_base = base_T_gripper @ gripper_T_camera @ p_camera
        else:
            base_T_camera = as_transform(result.base_T_camera, "base_T_camera")
            p_base = base_T_camera @ p_camera
        hover_base = p_base.copy()
        hover_base[2] += hover_offset_m
        report = {
            "mode": context.mode,
            "pixel": [u, v],
            "depth_m": float(z_m),
            "depth_window": window,
            "depth_valid_ratio": float(valid_ratio),
            "camera_xyz_m": p_camera[:3].tolist(),
            "base_xyz_m": p_base[:3].tolist(),
            "hover_xyz_m": hover_base[:3].tolist(),
            "hover_offset_m": hover_offset_m,
        }
        context.click_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "message": "点击点已转换为机械臂基座坐标。建议先移动到悬停点人工检查 XY 是否对准。",
            "click": report,
            "state": self.state(),
        }

    def move_hover(self, payload: dict) -> dict:
        hover_xyz = payload.get("hover_xyz_m")
        if hover_xyz is None:
            raise ValueError("缺少 hover_xyz_m。")
        if not self.robot.is_ready():
            raise ValueError("机械臂未就绪，不能移动。")
        self.robot.move_to_base_xyz(hover_xyz)
        return {"message": "已发送悬停移动命令。请人工确认末端是否对准点击点。"}

    def _active_context(self) -> _ModeContext:
        context = self.modes[self.active_mode]
        if not context.available:
            raise ValueError(context.unavailable_reason or "当前标定类型不可用。")
        return context

    def _mode_summaries(self) -> list[dict]:
        return [
            {
                "name": context.mode,
                "label": context.label,
                "available": bool(context.available),
                "unavailable_reason": context.unavailable_reason,
                "out_dir": str(context.out_dir),
            }
            for context in self.modes.values()
        ]

    def _load_profile(self, context: _ModeContext, profile: str, overwrite_session: bool) -> None:
        if context.intrinsics is None:
            return
        context.session = context.calibrator.create_session(
            profile,
            context.intrinsics,
            context.out_dir,
            overwrite=overwrite_session,
        )
        context.profile = context.session.profile
        context.board_path = context.out_dir / "board" / f"charuco_{context.profile}.png"
        context.calibrator.generate_board(context.profile, context.board_path)


def run_web_server(
    runtime: CalibrationWebRuntime,
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = True,
) -> None:
    class Handler(CalibrationRequestHandler):
        app_runtime = runtime

    runtime.open()
    server = ThreadingHTTPServer((host, port), Handler)
    actual_host, actual_port = server.server_address[:2]
    browser_host = "127.0.0.1" if actual_host in {"0.0.0.0", ""} else actual_host
    url = f"http://{browser_host}:{actual_port}"
    print(f"标定网页已启动：{url}")
    print("按 Ctrl+C 退出。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("标定网页已停止。")
    finally:
        server.server_close()
        runtime.close()


class CalibrationRequestHandler(BaseHTTPRequestHandler):
    app_runtime: CalibrationWebRuntime

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/":
                self._send_text(INDEX_HTML, "text/html; charset=utf-8")
            elif path == "/static/styles.css":
                self._send_text(STYLES_CSS, "text/css; charset=utf-8")
            elif path == "/static/app.js":
                self._send_text(APP_JS, "application/javascript; charset=utf-8")
            elif path == "/api/state":
                self._send_json(self.app_runtime.state())
            elif path == "/api/preview.jpg":
                self._send_bytes(self.app_runtime.preview_jpeg(), "image/jpeg")
            elif path == "/api/board.png":
                self._send_file(self.app_runtime._active_context().board_path, "image/png")
            elif path == "/api/report":
                self._send_json(_read_optional_json(self.app_runtime._active_context().report_path))
            elif path == "/api/verification-report":
                self._send_json(_read_optional_json(self.app_runtime._active_context().verify_report_path))
            else:
                self._send_json({"error": "路径不存在。"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/capture":
                split = payload.get("split", "calibration")
                self._send_json(self.app_runtime.capture(split))
            elif path == "/api/mode":
                self._send_json(self.app_runtime.switch_mode(payload.get("mode", "")))
            elif path == "/api/profile":
                self._send_json(self.app_runtime.switch_profile(payload.get("profile", "")))
            elif path == "/api/solve":
                self._send_json(self.app_runtime.solve())
            elif path == "/api/save-result":
                self._send_json(self.app_runtime.save_result())
            elif path == "/api/delete-result":
                self._send_json(self.app_runtime.delete_result())
            elif path == "/api/verify":
                self._send_json(self.app_runtime.verify())
            elif path == "/api/click-to-point":
                self._send_json(self.app_runtime.click_to_point(payload))
            elif path == "/api/move-hover":
                self._send_json(self.app_runtime.move_hover(payload))
            else:
                self._send_json({"error": "路径不存在。"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args) -> None:
        return None

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_text(self, text: str, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send_bytes(text.encode("utf-8"), content_type, status)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self._send_json({"error": "文件不存在。"}, HTTPStatus.NOT_FOUND)
            return
        self._send_bytes(path.read_bytes(), content_type)

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _read_optional_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return read_data(path)


def _result_summary(mode: str, result: Any) -> dict:
    if mode == "wrist":
        return {
            "matrix": result.gripper_T_camera,
            "matrix_name": "gripper_T_camera",
            "gripper_T_camera": result.gripper_T_camera,
            "base_T_board": result.base_T_board,
            "median_translation_error_mm": result.solver.get("median_translation_error_mm"),
            "max_translation_error_mm": result.solver.get("max_translation_error_mm"),
            "median_rotation_error_deg": result.solver.get("median_rotation_error_deg"),
        }
    return {
        "matrix": result.base_T_camera,
        "matrix_name": "base_T_camera",
        "base_T_camera": result.base_T_camera,
        "median_translation_error_mm": result.solver.get("median_translation_error_mm"),
        "max_translation_error_mm": result.solver.get("max_translation_error_mm"),
        "median_rotation_error_deg": result.solver.get("median_rotation_error_deg"),
    }


def _profile_summary(name: str) -> dict:
    profile = get_board_profile(name)
    return {
        "name": profile.name,
        "description": profile.description,
        "distance": profile.description.replace("相机到标定板距离", "").strip(),
        "board_size_mm": [
            int(round(profile.board_width_m * 1000)),
            int(round(profile.board_height_m * 1000)),
        ],
        "square_length_mm": int(round(profile.square_length_m * 1000)),
        "marker_length_mm": int(round(profile.marker_length_m * 1000)),
    }


def _profile_switch_blockers(context: _ModeContext) -> list[str]:
    blockers: list[str] = []
    if context.session is not None and context.session.samples:
        blockers.append("当前会话已有采集样本")
    if context.pending_result is not None:
        blockers.append("当前有待保存外参")
    if context.result_path.exists():
        blockers.append("当前已有已保存外参")
    if context.report_path.exists() or context.verify_report_path.exists() or context.click_report_path.exists():
        blockers.append("当前已有结果报告")
    return blockers


def _mode_ui(mode: str) -> dict:
    if mode == "wrist":
        return {
            "page_title": "腕部相机标定",
            "prepare_title": "准备固定标定板和腕部相机",
            "prepare_text": "下载当前 profile 对应的 ChArUco 标定板，按 100% 比例打印，并固定到桌面、墙面或稳定支架上。",
            "checklist": [
                "标定板固定在环境中，标定过程中不能移动",
                "腕部相机刚性安装在机械臂末端",
                "机器人位姿接口返回 base_T_gripper，单位为米",
                "移动过程不会碰撞标定板、桌面或支架",
            ],
            "capture_title": "采集腕部标定样本",
            "capture_text": "移动机械臂末端，让腕部相机从不同位置和不同姿态观察固定标定板。每次状态显示“通过”后再保存样本。",
            "sample_rules": [
                "标定板必须固定不动：不能拿在手上，也不能装在末端。",
                "相机位置要分散：画面左/中/右、近/远、上/下都要覆盖。",
                "末端姿态要变化：包含不同 roll/pitch/yaw，不要只平移或只绕单轴转。",
                "角度要适中：侧视不要过大，标定板仍需完整、清晰、角点稳定。",
                "避免重复：不要连续保存几乎相同的位置和姿态。",
            ],
            "sample_mix": "正对、左右倾斜、上下倾斜都要有；同时混合不同距离和画面位置。",
            "solve_title": "求解腕部外参",
            "solve_text": "标定样本至少 20 个后可以求解。求解只生成一版待保存结果；确认后点击“保存外参”才会写入 wrist/result.yaml。",
            "solve_button": "求解腕部外参",
            "result_name": "gripper_T_camera",
            "matrix_help": [
                "gripper_T_camera 表示相机坐标系到末端 gripper 坐标系的刚体变换。",
                "例 1，坐标点转换：若点在相机系为 p_camera，则 p_gripper = gripper_T_camera @ p_camera。",
                "例 2，物体位姿转换：若视觉算法得到 camera_T_object，则 base_T_object = base_T_gripper_current @ gripper_T_camera @ camera_T_object。",
                "标准性：这是 eye-in-hand 手眼标定常用外参；若某库使用 camera_T_gripper，则是它的逆，本程序两者都保存。",
            ],
            "validation_title": "采集验证样本并验证",
            "validation_text": "验证样本必须来自未参与求解的新姿态，且标定板仍保持固定。建议保存 5 个，然后点击验证结果。",
            "click_title": "点击到点验证",
            "click_text": "点击左侧腕部相机画面后，程序读取局部深度中位数，并用当前 base_T_gripper 和 gripper_T_camera 转换到机械臂基座坐标。实机检查时先移动到悬停点。",
        }
    return {
        "page_title": "全局相机标定",
        "prepare_title": "准备标定板和硬件",
        "prepare_text": "下载当前 profile 对应的 ChArUco 标定板，按 100% 比例打印，并固定到平整刚性板上。",
        "checklist": [
            "标定板刚性安装在末端法兰或夹具上",
            "相机内参文件已经加载",
            "机器人位姿接口返回 base_T_gripper，单位为米",
            "移动过程不会碰撞相机、桌面或标定板",
        ],
        "capture_title": "采集标定样本",
        "capture_text": "移动机械臂，让标定板覆盖操作空间。每次状态显示“通过”后再保存样本。",
        "sample_rules": [
            "位置要分散：画面左/中/右、近/远、上/下都要覆盖。",
            "距离要变化：不要始终在同一个深度平面，至少包含近、中、远三档。",
            "姿态要变化：包含正对相机，也包含向左/右/上/下倾斜的侧视姿态。",
            "角度要适中：侧视不要过大，标定板仍需完整、清晰、角点稳定。",
            "避免重复：不要连续保存几乎相同的位置和姿态。",
        ],
        "sample_mix": "约 1/3 正对相机，1/3 左右倾斜，1/3 上下倾斜；同时混合不同距离和画面位置。",
        "solve_title": "求解外参",
        "solve_text": "标定样本至少 20 个后可以求解。求解只生成一版待保存结果；确认后点击“保存外参”才会写入 global/result.yaml。",
        "solve_button": "求解外参",
        "result_name": "base_T_camera",
        "matrix_help": [
            "base_T_camera 表示相机坐标系到机械臂基坐标系的刚体变换，也就是把相机系里的坐标表达转换到基坐标系表达。",
            "例 1，坐标点转换：若点击点在相机系为 p_camera，则 p_base = base_T_camera @ p_camera。",
            "例 2，物体位姿转换：若视觉算法得到 camera_T_object，则 base_T_object = base_T_camera @ camera_T_object。",
            "标准性：这是机器人里常用的“相机在基坐标系下的位姿”。OpenCV 投影模型里常说的外参通常是 camera_T_world；当 world 是 robot base 时，它对应这里保存的 camera_T_base = inv(base_T_camera)。",
        ],
        "validation_title": "采集验证样本并验证",
        "validation_text": "验证样本必须来自未参与求解的新姿态。建议保存 5 个，然后点击验证结果。",
        "click_title": "点击到点验证",
        "click_text": "点击左侧画面后，程序读取局部深度中位数，并用 base_T_camera 转换到机械臂基座坐标。实机检查时先移动到悬停点。",
    }


def _median_depth_m(depth: np.ndarray, u: int, v: int, window: int) -> tuple[float, float]:
    if depth.ndim != 2:
        raise ValueError("深度图必须是二维数组。")
    if window < 1:
        raise ValueError("深度窗口必须大于等于 1。")
    if window % 2 == 0:
        window += 1
    height, width = depth.shape
    if u < 0 or u >= width or v < 0 or v >= height:
        raise ValueError("点击位置超出深度图范围。")
    radius = window // 2
    x0 = max(0, u - radius)
    x1 = min(width, u + radius + 1)
    y0 = max(0, v - radius)
    y1 = min(height, v + radius + 1)
    patch = depth[y0:y1, x0:x1].astype(float)
    valid = np.isfinite(patch) & (patch > 0)
    if not np.any(valid):
        return 0.0, 0.0
    values = patch[valid]
    if np.nanmedian(values) > 10.0:
        values = values / 1000.0
    return float(np.nanmedian(values)), float(np.count_nonzero(valid) / patch.size)


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>全局相机标定</title>
  <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
  <main class="app-shell">
    <header class="topbar">
      <div class="title-area">
        <h1 id="pageTitle">全局相机标定</h1>
        <div class="profile-compact">
          <label for="modeSelect">类型</label>
          <select id="modeSelect" aria-label="标定类型"></select>
          <label for="profileSelect">配置</label>
          <select id="profileSelect" aria-label="标定板配置"></select>
          <span id="profileMeta">正在读取配置</span>
        </div>
        <p id="sessionLine">正在连接本地标定服务</p>
        <p class="profile-status" id="profileStatus">开始采集前可以切换配置。</p>
      </div>
    </header>

    <nav class="step-nav" aria-label="标定步骤">
      <button class="step-tab active" data-step="prepare">1 准备</button>
      <button class="step-tab" data-step="capture">2 采集</button>
      <button class="step-tab" data-step="solve">3 求解</button>
      <button class="step-tab" data-step="validate">4 验证</button>
      <button class="step-tab" data-step="click">5 到点</button>
    </nav>

    <div class="message-box" id="message">按顶部步骤从左到右完成标定。</div>

    <section class="step-panel active" id="step-prepare">
      <div class="page-grid narrow">
        <div class="work-card">
          <h2 id="prepareTitle">准备标定板和硬件</h2>
          <p id="prepareText">下载当前 profile 对应的 ChArUco 标定板，按 100% 比例打印，并固定到平整刚性板上。</p>
          <a class="primary-link" href="/api/board.png" target="_blank">下载标定板图片</a>
        </div>
        <div class="work-card">
          <h2>现场检查</h2>
          <div class="checklist" id="checklist">
            <div>标定板刚性安装在末端法兰或夹具上</div>
            <div>相机内参文件已经加载</div>
            <div>机器人位姿接口返回 base_T_gripper，单位为米</div>
            <div>移动过程不会碰撞相机、桌面或标定板</div>
          </div>
        </div>
      </div>
    </section>

    <section class="step-panel" id="step-capture">
      <div class="page-grid">
        <div class="preview-panel">
          <img class="preview-image" id="capturePreview" alt="采集预览" src="/api/preview.jpg">
          <div class="status-row">
            <span id="quality" class="badge">等待画面</span>
            <span id="detectInfo">标记 0 · 角点 0 · 重投影 无</span>
          </div>
        </div>
        <div class="work-card">
          <h2 id="captureTitle">采集标定样本</h2>
          <p id="captureText">移动机械臂，让标定板覆盖操作空间。每次状态显示“通过”后再保存样本。</p>
          <div class="hint-box">
            <strong>采样原则</strong>
            <ul id="sampleRules">
              <li>位置要分散：画面左/中/右、近/远、上/下都要覆盖。</li>
              <li>距离要变化：不要始终在同一个深度平面，至少包含近、中、远三档。</li>
              <li>姿态要变化：包含正对相机，也包含向左/右/上/下倾斜的侧视姿态。</li>
              <li>角度要适中：侧视不要过大，标定板仍需完整、清晰、角点稳定。</li>
              <li>避免重复：不要连续保存几乎相同的位置和姿态。</li>
            </ul>
          </div>
          <div class="hint-box compact">
            <strong>推荐采集构成</strong>
            <p id="sampleMix">约 1/3 正对相机，1/3 左右倾斜，1/3 上下倾斜；同时混合不同距离和画面位置。</p>
          </div>
          <div class="metric-row">
            <div><strong id="calibrationCount">0</strong><span>标定样本</span></div>
            <div><strong>20</strong><span>最低数量</span></div>
            <div><strong>30</strong><span>推荐数量</span></div>
          </div>
          <button id="saveCalibration">保存标定样本</button>
        </div>
      </div>
    </section>

    <section class="step-panel" id="step-solve">
      <div class="page-grid narrow">
        <div class="work-card">
          <h2 id="solveTitle">求解外参</h2>
          <p id="solveText">标定样本至少 20 个后可以求解。求解只生成一版待保存结果；确认后点击“保存外参”才会写入 result.yaml。</p>
          <div class="button-stack">
            <button id="solve">求解外参</button>
            <button id="saveResult" class="secondary">保存外参</button>
            <button id="deleteResult" class="secondary danger">删除/丢弃外参</button>
          </div>
          <div class="small" id="resultStatus">暂无已保存外参。</div>
        </div>
        <div class="work-card">
          <h2 id="resultName">base_T_camera</h2>
          <pre id="matrix">暂无结果</pre>
          <div class="small" id="errorLine"></div>
          <div class="matrix-help" id="matrixHelp">
            <strong>含义</strong>
            <p><code>base_T_camera</code> 表示相机坐标系到机械臂基坐标系的刚体变换，也就是把相机系里的坐标表达转换到基坐标系表达。</p>
            <p>例 1，坐标点转换：若点击点在相机系为 <code>p_camera</code>，则 <code>p_base = base_T_camera @ p_camera</code>。</p>
            <p>例 2，物体位姿转换：若视觉算法得到 <code>camera_T_object</code>，则 <code>base_T_object = base_T_camera @ camera_T_object</code>。</p>
            <p>标准性：这是机器人里常用的“相机在基坐标系下的位姿”。OpenCV 投影模型里常说的外参通常是 <code>camera_T_world</code>；当 world 是 robot base 时，它对应这里保存的 <code>camera_T_base = inv(base_T_camera)</code>。</p>
          </div>
        </div>
      </div>
    </section>

    <section class="step-panel" id="step-validate">
      <div class="page-grid">
        <div class="preview-panel">
          <img class="preview-image" id="validationPreview" alt="验证预览" src="/api/preview.jpg">
          <div class="status-row">
            <span id="validationQuality" class="badge">等待画面</span>
            <span id="validationDetectInfo">标记 0 · 角点 0 · 重投影 无</span>
          </div>
        </div>
        <div class="work-card">
          <h2 id="validationTitle">采集验证样本并验证</h2>
          <p id="validationText">验证样本必须来自未参与求解的新姿态。建议保存 5 个，然后点击验证结果。</p>
          <div class="metric-row">
            <div><strong id="validationCount">0</strong><span>验证样本</span></div>
            <div><strong>5</strong><span>建议数量</span></div>
          </div>
          <button id="saveValidation">保存验证样本</button>
          <button id="verify" class="secondary">验证结果</button>
          <pre id="validationResult">暂无验证结果</pre>
        </div>
      </div>
    </section>

    <section class="step-panel" id="step-click">
      <div class="page-grid">
        <div class="preview-panel">
          <div class="click-preview-wrap">
            <img class="preview-image clickable" id="clickPreview" alt="点击到点预览" src="/api/preview.jpg">
            <div id="clickMarker" class="click-marker" aria-hidden="true"></div>
          </div>
          <div class="status-row">
            <span class="badge ok">点击图像中的目标点</span>
            <span>建议点方块顶面中央，避免边缘和反光区域</span>
          </div>
        </div>
        <div class="work-card">
          <h2 id="clickTitle">点击到点验证</h2>
          <p id="clickText">点击左侧画面后，程序读取局部深度中位数，并用 base_T_camera 转换到机械臂基座坐标。实机检查时先移动到悬停点。</p>
          <pre id="clickResult">暂无点击点</pre>
          <button id="moveHover" class="secondary">移动到悬停点</button>
        </div>
      </div>
    </section>
  </main>
  <script src="/static/app.js"></script>
</body>
</html>
"""


STYLES_CSS = """
:root {
  color-scheme: light;
  --bg: #f6f7f9;
  --panel: #ffffff;
  --line: #d8dee7;
  --text: #18202a;
  --muted: #667085;
  --primary: #1f5eff;
  --primary-dark: #1747c9;
  --ok: #147c4f;
  --warn: #9a5b00;
  --bad: #ad2f2f;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans SC", sans-serif;
}

.app-shell {
  width: min(1440px, 100%);
  margin: 0 auto;
  padding: 20px;
}

.topbar {
  margin-bottom: 16px;
}

h1 {
  margin: 0 0 4px;
  font-size: 24px;
  font-weight: 700;
}

.profile-compact {
  display: flex;
  align-items: center;
  gap: 7px;
  min-height: 28px;
  margin-top: 2px;
  color: var(--muted);
  font-size: 12px;
}

.profile-compact label {
  font-weight: 650;
}

.profile-compact select {
  min-height: 26px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--panel);
  color: var(--text);
  font-size: 12px;
  font-weight: 650;
  padding: 2px 24px 2px 8px;
}

.profile-compact select:disabled {
  opacity: 0.65;
}

#profileMeta {
  color: var(--muted);
}

.profile-status {
  min-height: 16px;
  margin: 1px 0 0;
  color: var(--muted);
  font-size: 11px;
}

h2 {
  margin: 0 0 10px;
  font-size: 15px;
}

p {
  margin: 0;
  color: var(--muted);
  font-size: 14px;
}

.step-nav {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 14px;
}

.step-tab {
  width: 100%;
  min-height: 44px;
  border-color: var(--line);
  background: var(--panel);
  color: var(--text);
}

.step-tab.active {
  border-color: var(--primary);
  background: var(--primary);
  color: #fff;
}

.step-panel {
  display: none;
}

.step-panel.active {
  display: block;
}

.page-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 380px;
  gap: 16px;
  align-items: start;
}

.page-grid.narrow {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.work-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px;
}

.work-card p {
  margin-bottom: 14px;
  line-height: 1.55;
}

.hint-box {
  margin: 14px 0;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfcfe;
}

.hint-box strong {
  display: block;
  margin-bottom: 8px;
  font-size: 14px;
}

.hint-box ul {
  margin: 0;
  padding-left: 18px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
}

.hint-box.compact p {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}

.primary-link {
  width: auto;
  min-height: 42px;
  padding: 0 14px;
  border: 1px solid var(--primary);
  border-radius: 8px;
  background: var(--primary);
  color: #fff;
  font-size: 15px;
  font-weight: 650;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.metric-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 14px 0;
}

.metric-row > div {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 12px;
}

.metric-row strong {
  display: block;
  font-size: 26px;
  line-height: 1;
}

.metric-row span {
  display: block;
  margin-top: 6px;
  color: var(--muted);
  font-size: 13px;
}

.preview-image.clickable {
  cursor: crosshair;
}

.click-preview-wrap {
  position: relative;
  background: #111827;
}

.click-marker {
  position: absolute;
  display: none;
  width: 28px;
  height: 28px;
  border: 2px solid #ffdd3b;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  pointer-events: none;
  box-shadow: 0 0 0 2px rgba(0, 0, 0, 0.45);
}

.click-marker::before,
.click-marker::after {
  content: "";
  position: absolute;
  background: #ffdd3b;
  left: 50%;
  top: 50%;
  transform: translate(-50%, -50%);
}

.click-marker::before {
  width: 38px;
  height: 2px;
}

.click-marker::after {
  width: 2px;
  height: 38px;
}

.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 360px;
  gap: 16px;
  align-items: start;
}

.preview-panel,
.control-panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

.preview-panel {
  overflow: hidden;
}

.preview-image,
#preview {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: contain;
  background: #111827;
}

.status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 12px 14px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 14px;
}

.badge {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 0 10px;
  border-radius: 999px;
  background: #edf2ff;
  color: var(--primary-dark);
  font-weight: 650;
}

.badge.ok { background: #eaf7f0; color: var(--ok); }
.badge.warn { background: #fff5df; color: var(--warn); }
.badge.bad { background: #fff0f0; color: var(--bad); }

.control-panel {
  padding: 14px;
}

.guide-card {
  margin-bottom: 14px;
  padding: 13px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfcfe;
}

.guide-label {
  color: var(--muted);
  font-size: 12px;
  font-weight: 650;
}

.guide-title {
  margin-top: 4px;
  font-size: 18px;
  font-weight: 750;
}

.guide-text {
  margin-top: 6px;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.45;
}

.metrics {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin-bottom: 14px;
}

.metrics > div {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 12px;
}

.metric-value {
  display: block;
  font-size: 26px;
  line-height: 1;
  font-weight: 750;
}

.metric-label {
  display: block;
  margin-top: 6px;
  color: var(--muted);
  font-size: 13px;
}

.checklist {
  display: grid;
  gap: 8px;
  margin-bottom: 14px;
}

.checklist > div {
  min-height: 34px;
  display: flex;
  align-items: center;
  padding: 0 10px;
  border: 1px solid var(--line);
  border-radius: 8px;
  color: var(--muted);
  font-size: 13px;
}

.checklist > div::before {
  content: "";
  width: 9px;
  height: 9px;
  margin-right: 8px;
  border-radius: 50%;
  background: #b5bdc9;
}

.checklist > div.done {
  color: var(--ok);
  border-color: #bfe8d1;
  background: #f5fbf8;
}

.checklist > div.done::before {
  background: var(--ok);
}

.checklist > div.warn {
  color: var(--warn);
  border-color: #f0d49a;
  background: #fffaf0;
}

.checklist > div.warn::before {
  background: var(--warn);
}

.button-stack {
  display: grid;
  gap: 10px;
}

button,
.secondary {
  width: 100%;
  min-height: 42px;
  border: 1px solid var(--primary);
  border-radius: 8px;
  background: var(--primary);
  color: #fff;
  font-size: 15px;
  font-weight: 650;
  cursor: pointer;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.topbar a.secondary {
  width: auto;
  padding: 0 14px;
  white-space: nowrap;
}

button:hover { background: var(--primary-dark); }

button.secondary,
a.secondary {
  border-color: var(--line);
  background: var(--panel);
  color: var(--text);
}

button.danger {
  border-color: #f0c4c4;
  color: var(--bad);
}

button.danger:hover {
  border-color: var(--bad);
  background: #fff5f5;
}

button.accent {
  margin-top: 6px;
}

button:disabled {
  opacity: 0.55;
  cursor: wait;
}

.message-box {
  min-height: 56px;
  margin: 14px 0;
  padding: 12px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: #fbfcfe;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.45;
}

.result-box {
  border-top: 1px solid var(--line);
  padding-top: 14px;
}

.matrix-help {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
  line-height: 1.55;
}

.matrix-help strong {
  display: block;
  margin-bottom: 5px;
  color: var(--text);
  font-size: 13px;
}

.matrix-help p {
  margin: 0 0 6px;
  font-size: 12px;
}

.matrix-help p:last-child {
  margin-bottom: 0;
}

.matrix-help code {
  padding: 1px 4px;
  border-radius: 4px;
  background: #eef1f5;
  color: var(--text);
}

.click-box {
  margin-top: 14px;
  border-top: 1px solid var(--line);
  padding-top: 14px;
}

.click-box p {
  margin-bottom: 10px;
  line-height: 1.45;
}

pre {
  margin: 0;
  overflow: auto;
  padding: 10px;
  border-radius: 8px;
  background: #111827;
  color: #e5e7eb;
  font-size: 12px;
  line-height: 1.5;
}

.small {
  min-height: 20px;
  margin-top: 10px;
  color: var(--muted);
  font-size: 13px;
}

@media (max-width: 920px) {
  .step-nav,
  .page-grid,
  .page-grid.narrow {
    grid-template-columns: 1fr;
  }

  .layout {
    grid-template-columns: 1fr;
  }

  .profile-compact {
    align-items: flex-start;
    flex-wrap: wrap;
  }
}
"""


APP_JS = """
const els = {
  pageTitle: document.getElementById("pageTitle"),
  sessionLine: document.getElementById("sessionLine"),
  message: document.getElementById("message"),
  modeSelect: document.getElementById("modeSelect"),
  profileSelect: document.getElementById("profileSelect"),
  profileMeta: document.getElementById("profileMeta"),
  profileStatus: document.getElementById("profileStatus"),
  prepareTitle: document.getElementById("prepareTitle"),
  prepareText: document.getElementById("prepareText"),
  checklist: document.getElementById("checklist"),
  captureTitle: document.getElementById("captureTitle"),
  captureText: document.getElementById("captureText"),
  sampleRules: document.getElementById("sampleRules"),
  sampleMix: document.getElementById("sampleMix"),
  solveTitle: document.getElementById("solveTitle"),
  solveText: document.getElementById("solveText"),
  resultName: document.getElementById("resultName"),
  matrixHelp: document.getElementById("matrixHelp"),
  validationTitle: document.getElementById("validationTitle"),
  validationText: document.getElementById("validationText"),
  clickTitle: document.getElementById("clickTitle"),
  clickText: document.getElementById("clickText"),
  tabs: Array.from(document.querySelectorAll(".step-tab")),
  panels: Array.from(document.querySelectorAll(".step-panel")),
  previews: Array.from(document.querySelectorAll(".preview-image")),
  quality: document.getElementById("quality"),
  detectInfo: document.getElementById("detectInfo"),
  validationQuality: document.getElementById("validationQuality"),
  validationDetectInfo: document.getElementById("validationDetectInfo"),
  calibrationCount: document.getElementById("calibrationCount"),
  validationCount: document.getElementById("validationCount"),
  saveCalibration: document.getElementById("saveCalibration"),
  saveValidation: document.getElementById("saveValidation"),
  solve: document.getElementById("solve"),
  saveResult: document.getElementById("saveResult"),
  deleteResult: document.getElementById("deleteResult"),
  verify: document.getElementById("verify"),
  matrix: document.getElementById("matrix"),
  errorLine: document.getElementById("errorLine"),
  resultStatus: document.getElementById("resultStatus"),
  validationResult: document.getElementById("validationResult"),
  clickPreview: document.getElementById("clickPreview"),
  clickMarker: document.getElementById("clickMarker"),
  clickResult: document.getElementById("clickResult"),
  moveHover: document.getElementById("moveHover"),
};

let currentStep = "prepare";
let latestState = null;
let lastClick = null;

function fmt(value, digits = 3) {
  if (value === null || value === undefined) return "无";
  return Number(value).toFixed(digits);
}

function setMessage(text) {
  els.message.textContent = text;
}

function actionButtons() {
  return [els.saveCalibration, els.saveValidation, els.solve, els.saveResult, els.deleteResult, els.verify, els.moveHover];
}

function setBusy(busy) {
  actionButtons().forEach((button) => { button.disabled = busy; });
  els.modeSelect.disabled = busy;
  els.profileSelect.disabled = busy || Boolean(latestState && !latestState.can_switch_profile);
  if (!busy && latestState) renderState(latestState);
}

function setActiveStep(step) {
  currentStep = step;
  els.tabs.forEach((tab) => tab.classList.toggle("active", tab.dataset.step === step));
  els.panels.forEach((panel) => panel.classList.toggle("active", panel.id === `step-${step}`));
  refreshActivePreview();
  if (latestState) renderState(latestState);
}

function activePreviewImages() {
  return els.previews.filter((image) => image.closest(".step-panel").classList.contains("active"));
}

function refreshActivePreview() {
  activePreviewImages().forEach((image) => {
    image.src = "/api/preview.jpg?t=" + Date.now();
  });
}

function applyDetection(element, infoElement, detection) {
  if (!detection) {
    element.textContent = "等待画面";
    element.className = "badge";
    infoElement.textContent = "标记 0 · 角点 0 · 重投影 无";
    return;
  }
  element.textContent = detection.quality_label;
  element.className = "badge " + (
    detection.quality === "accepted" ? "ok" : detection.quality === "warning" ? "warn" : "bad"
  );
  let line = `标记 ${detection.marker_count} · 角点 ${detection.corner_count} · 重投影 ${fmt(detection.reprojection_rmse_px)} px`;
  if (detection.warnings && detection.warnings.length > 0) {
    line += ` · ${detection.warnings[0]}`;
  }
  infoElement.textContent = line;
}

function renderProfiles(state) {
  const currentValue = els.profileSelect.value;
  els.profileSelect.innerHTML = "";
  state.profiles.forEach((profile) => {
    const option = document.createElement("option");
    option.value = profile.name;
    option.textContent = `${profile.name} · ${profile.distance}`;
    els.profileSelect.appendChild(option);
  });
  els.profileSelect.value = state.profile || currentValue;
  els.profileSelect.disabled = !state.can_switch_profile;
  const activeProfile = state.profiles.find((profile) => profile.name === state.profile);
  if (activeProfile) {
    const sizeText = `${activeProfile.board_size_mm[0]} x ${activeProfile.board_size_mm[1]} mm`;
    els.profileMeta.textContent = `${activeProfile.distance} · 标定板 ${sizeText}`;
  } else {
    els.profileMeta.textContent = "";
  }
  if (state.can_switch_profile) {
    els.profileStatus.textContent = "开始采集前可切换；切换后请重新下载标定板。";
  } else {
    els.profileStatus.textContent = "已有样本或结果，配置已锁定。";
  }
}

function renderModes(state) {
  els.modeSelect.innerHTML = "";
  state.modes.forEach((mode) => {
    const option = document.createElement("option");
    option.value = mode.name;
    option.textContent = mode.available ? mode.label : `${mode.label}（未配置）`;
    option.disabled = !mode.available;
    els.modeSelect.appendChild(option);
  });
  els.modeSelect.value = state.mode;
}

function renderList(container, items, tagName = "div") {
  container.innerHTML = "";
  items.forEach((text) => {
    const element = document.createElement(tagName);
    element.textContent = text;
    container.appendChild(element);
  });
}

function renderModeText(state) {
  const ui = state.ui;
  els.pageTitle.textContent = ui.page_title;
  els.prepareTitle.textContent = ui.prepare_title;
  els.prepareText.textContent = ui.prepare_text;
  els.captureTitle.textContent = ui.capture_title;
  els.captureText.textContent = ui.capture_text;
  els.sampleMix.textContent = ui.sample_mix;
  els.solveTitle.textContent = ui.solve_title;
  els.solveText.textContent = ui.solve_text;
  els.solve.textContent = ui.solve_button;
  els.resultName.textContent = ui.result_name;
  els.validationTitle.textContent = ui.validation_title;
  els.validationText.textContent = ui.validation_text;
  els.clickTitle.textContent = ui.click_title;
  els.clickText.textContent = ui.click_text;
  renderList(els.checklist, ui.checklist, "div");
  renderList(els.sampleRules, ui.sample_rules, "li");
  els.matrixHelp.innerHTML = "<strong>含义</strong>";
  ui.matrix_help.forEach((text) => {
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    els.matrixHelp.appendChild(paragraph);
  });
}

function renderState(state) {
  latestState = state;
  const detection = state.latest_detection;
  const qualityOk = Boolean(detection && detection.accepted);
  const activeSavedResult = Boolean(state.has_result && !state.has_pending_result);
  els.sessionLine.textContent = `输出目录 ${state.out_dir}`;
  renderModes(state);
  renderModeText(state);
  renderProfiles(state);
  els.calibrationCount.textContent = state.calibration_count;
  els.validationCount.textContent = state.validation_count;
  applyDetection(els.quality, els.detectInfo, detection);
  applyDetection(els.validationQuality, els.validationDetectInfo, detection);

  els.saveCalibration.disabled = !qualityOk;
  els.solve.disabled = state.calibration_count < state.min_calibration_count;
  els.saveResult.disabled = !state.has_pending_result;
  els.deleteResult.disabled = !state.has_pending_result && !state.has_result;
  els.saveValidation.disabled = !qualityOk || !activeSavedResult;
  els.verify.disabled = !activeSavedResult || state.validation_count === 0;
  els.moveHover.disabled = !lastClick || !activeSavedResult;

  if (state.result && state.result.matrix) {
    els.matrix.textContent = state.result.matrix
      .map((row) => row.map((v) => Number(v).toFixed(6)).join("  "))
      .join("\\n");
    els.errorLine.textContent =
      `中位平移 ${fmt(state.result.median_translation_error_mm)} mm · ` +
      `最大平移 ${fmt(state.result.max_translation_error_mm)} mm · ` +
      `中位旋转 ${fmt(state.result.median_rotation_error_deg)} deg`;
    if (state.has_pending_result) {
      els.resultStatus.textContent = "已求解，尚未保存。保存后才能进入验证和到点步骤。";
    } else if (state.has_result) {
      els.resultStatus.textContent = `已保存：${state.saved_result_path}`;
    }
  } else {
    els.matrix.textContent = "暂无结果";
    els.errorLine.textContent = "";
    els.resultStatus.textContent = "暂无已保存外参。";
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  const data = await response.json();
  if (!response.ok || data.error) {
    throw new Error(data.error || "请求失败。");
  }
  return data;
}

async function refreshState() {
  try {
    renderState(await api("/api/state"));
  } catch (error) {
    setMessage(error.message);
  }
}

async function capture(split) {
  setBusy(true);
  try {
    const data = await api("/api/capture", {
      method: "POST",
      body: JSON.stringify({split}),
    });
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function switchProfile(profile) {
  if (latestState && profile === latestState.profile) return;
  setBusy(true);
  try {
    const data = await api("/api/profile", {
      method: "POST",
      body: JSON.stringify({profile}),
    });
    lastClick = null;
    els.clickMarker.style.display = "none";
    els.clickResult.textContent = "暂无点击点";
    els.validationResult.textContent = "暂无验证结果";
    setMessage(data.message);
    renderState(data.state);
    refreshActivePreview();
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function switchMode(mode) {
  if (latestState && mode === latestState.mode) return;
  setBusy(true);
  try {
    const data = await api("/api/mode", {
      method: "POST",
      body: JSON.stringify({mode}),
    });
    lastClick = null;
    els.clickMarker.style.display = "none";
    els.clickResult.textContent = "暂无点击点";
    els.validationResult.textContent = "暂无验证结果";
    setMessage(data.message);
    renderState(data.state);
    refreshActivePreview();
  } catch (error) {
    setMessage(error.message);
    if (latestState) renderState(latestState);
  } finally {
    setBusy(false);
  }
}

async function solve() {
  setBusy(true);
  try {
    const data = await api("/api/solve", {method: "POST", body: "{}"});
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function saveResult() {
  setBusy(true);
  try {
    const data = await api("/api/save-result", {method: "POST", body: "{}"});
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function deleteResult() {
  setBusy(true);
  try {
    const data = await api("/api/delete-result", {method: "POST", body: "{}"});
    lastClick = null;
    els.clickResult.textContent = "暂无点击点";
    els.validationResult.textContent = "暂无验证结果";
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function verify() {
  setBusy(true);
  try {
    const data = await api("/api/verify", {method: "POST", body: "{}"});
    const report = data.report;
    els.validationResult.textContent =
      `验证样本: ${report.sample_count}\\n` +
      `中位平移: ${fmt(report.median_translation_error_mm)} mm\\n` +
      `最大平移: ${fmt(report.max_translation_error_mm)} mm\\n` +
      `中位旋转: ${fmt(report.median_rotation_error_deg)} deg\\n` +
      `最大旋转: ${fmt(report.max_rotation_error_deg)} deg`;
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

function imagePixelFromClick(image, event) {
  const rect = image.getBoundingClientRect();
  const naturalW = image.naturalWidth;
  const naturalH = image.naturalHeight;
  const scale = Math.min(rect.width / naturalW, rect.height / naturalH);
  const renderedW = naturalW * scale;
  const renderedH = naturalH * scale;
  const offsetX = (rect.width - renderedW) / 2;
  const offsetY = (rect.height - renderedH) / 2;
  const x = event.clientX - rect.left - offsetX;
  const y = event.clientY - rect.top - offsetY;
  if (x < 0 || y < 0 || x > renderedW || y > renderedH) return null;
  return {
    u: Math.round(x / scale),
    v: Math.round(y / scale),
    markerX: offsetX + x,
    markerY: offsetY + y,
  };
}

async function clickToPoint(event) {
  const pixel = imagePixelFromClick(els.clickPreview, event);
  if (!pixel) {
    setMessage("请点击图像内容区域，不要点击黑边。");
    return;
  }
  els.clickMarker.style.left = `${pixel.markerX}px`;
  els.clickMarker.style.top = `${pixel.markerY}px`;
  els.clickMarker.style.display = "block";
  setMessage(`已选择像素 [${pixel.u}, ${pixel.v}]，正在读取深度并换算坐标。`);
  setBusy(true);
  try {
    const data = await api("/api/click-to-point", {
      method: "POST",
      body: JSON.stringify({u: pixel.u, v: pixel.v, window: 7, hover_offset_m: 0.05}),
    });
    lastClick = data.click;
    els.clickResult.textContent =
      `像素: [${lastClick.pixel.join(", ")}]\\n` +
      `深度: ${fmt(lastClick.depth_m, 4)} m，有效率 ${fmt(lastClick.depth_valid_ratio * 100, 1)}%\\n` +
      `base_xyz: ${lastClick.base_xyz_m.map((v) => fmt(v, 4)).join(", ")} m\\n` +
      `悬停点: ${lastClick.hover_xyz_m.map((v) => fmt(v, 4)).join(", ")} m`;
    setMessage(data.message);
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

async function moveHover() {
  if (!lastClick) {
    setMessage("请先点击画面中的目标点。");
    return;
  }
  setBusy(true);
  try {
    const data = await api("/api/move-hover", {
      method: "POST",
      body: JSON.stringify({hover_xyz_m: lastClick.hover_xyz_m}),
    });
    setMessage(data.message);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

els.tabs.forEach((tab) => tab.addEventListener("click", () => setActiveStep(tab.dataset.step)));
els.modeSelect.addEventListener("change", () => switchMode(els.modeSelect.value));
els.profileSelect.addEventListener("change", () => switchProfile(els.profileSelect.value));
els.saveCalibration.addEventListener("click", () => capture("calibration"));
els.saveValidation.addEventListener("click", () => capture("validation"));
els.solve.addEventListener("click", solve);
els.saveResult.addEventListener("click", saveResult);
els.deleteResult.addEventListener("click", deleteResult);
els.verify.addEventListener("click", verify);
els.clickPreview.addEventListener("click", clickToPoint);
els.moveHover.addEventListener("click", moveHover);
els.previews.forEach((image) => image.addEventListener("load", refreshState));

setInterval(refreshActivePreview, 700);
setActiveStep("prepare");
refreshState();
"""
