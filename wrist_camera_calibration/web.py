from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from global_camera_calibration.interfaces import CameraInterface, CameraIntrinsics, RobotInterface
from global_camera_calibration.io_utils import read_data
from global_camera_calibration.solve_guidance import format_solve_error_with_guidance

from .calibrator import WristCameraCalibrator
from .session import WristCalibrationResult


_PREVIEW_JPEG_QUALITY = 78


class WristCalibrationWebRuntime:
    def __init__(
        self,
        camera: CameraInterface,
        robot: RobotInterface,
        intrinsics: CameraIntrinsics,
        profile: str,
        out_dir: str | Path,
        color_order: str = "rgb",
    ) -> None:
        self.camera = camera
        self.robot = robot
        self.intrinsics = intrinsics
        self.profile = profile
        self.out_dir = Path(out_dir)
        self.color_order = color_order
        self.calibrator = WristCameraCalibrator()
        self.lock = threading.Lock()
        self.latest_detection: dict | None = None
        self.result_path = self.out_dir / "result.yaml"
        self.report_path = self.out_dir / "report.json"
        self.verify_report_path = self.out_dir / "verification_report.json"
        self.board_path = self.out_dir / "board" / f"charuco_{profile}.png"
        self.session = self.calibrator.create_session(profile, intrinsics, self.out_dir)
        self.calibrator.generate_board(profile, self.board_path)

    def open(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.camera.open()
        self.robot.connect()

    def close(self) -> None:
        self.camera.close()
        self.robot.close()

    def state(self) -> dict:
        calibration_count = len([s for s in self.session.samples if s.accepted and s.split == "calibration"])
        validation_count = len([s for s in self.session.samples if s.accepted and s.split == "validation"])
        result = None
        if self.result_path.exists():
            loaded = WristCalibrationResult.load(self.result_path)
            result = {
                "gripper_T_camera": loaded.gripper_T_camera,
                "base_T_board": loaded.base_T_board,
                "median_translation_error_mm": loaded.solver.get("median_translation_error_mm"),
                "max_translation_error_mm": loaded.solver.get("max_translation_error_mm"),
                "median_rotation_error_deg": loaded.solver.get("median_rotation_error_deg"),
            }
        return {
            "profile": self.profile,
            "out_dir": str(self.out_dir),
            "calibration_count": calibration_count,
            "validation_count": validation_count,
            "target_count": 30,
            "min_calibration_count": 20,
            "recommended_validation_count": 5,
            "latest_detection": self.latest_detection,
            "has_result": self.result_path.exists(),
            "result": result,
        }

    def preview_jpeg(self) -> bytes:
        import cv2

        with self.lock:
            overlay, detection = self.calibrator.detect_preview(
                self.camera,
                self.intrinsics,
                self.profile,
                color_order=self.color_order,
            )
            self.latest_detection = detection
        ok, encoded = cv2.imencode(
            ".jpg",
            overlay,
            [int(cv2.IMWRITE_JPEG_QUALITY), _PREVIEW_JPEG_QUALITY],
        )
        if not ok:
            raise RuntimeError("预览图编码失败。")
        return encoded.tobytes()

    def capture(self, split: str) -> dict:
        with self.lock:
            result = self.calibrator.capture_one(
                self.camera,
                self.robot,
                self.session,
                self.out_dir,
                split,
                color_order=self.color_order,
            )
        return {
            "saved": result.saved,
            "message": result.message,
            "detection": result.detection,
            "sample": result.sample.to_dict() if result.sample is not None else None,
            "state": self.state(),
        }

    def solve(self) -> dict:
        try:
            result = self.calibrator.solve(self.out_dir, self.result_path, self.report_path)
        except Exception as exc:
            raise ValueError(format_solve_error_with_guidance(exc, self.session.samples)) from exc
        return {"message": "腕部相机外参求解完成。", "result": result.to_dict(), "state": self.state()}

    def verify(self) -> dict:
        report = self.calibrator.verify(self.out_dir, self.result_path, self.verify_report_path)
        return {"message": "验证完成。", "report": report, "state": self.state()}


def run_web_server(
    runtime: WristCalibrationWebRuntime,
    host: str = "127.0.0.1",
    port: int = 8090,
    open_browser: bool = True,
) -> None:
    class Handler(WristCalibrationRequestHandler):
        app_runtime = runtime

    runtime.open()
    server = ThreadingHTTPServer((host, port), Handler)
    actual_host, actual_port = server.server_address[:2]
    browser_host = "127.0.0.1" if actual_host in {"0.0.0.0", ""} else actual_host
    url = f"http://{browser_host}:{actual_port}"
    print(f"腕部相机标定网页已启动：{url}")
    print("按 Ctrl+C 退出。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("腕部相机标定网页已停止。")
    finally:
        server.server_close()
        runtime.close()


class WristCalibrationRequestHandler(BaseHTTPRequestHandler):
    app_runtime: WristCalibrationWebRuntime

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
                self._send_file(self.app_runtime.board_path, "image/png")
            elif path == "/api/report":
                self._send_json(_read_optional_json(self.app_runtime.report_path))
            elif path == "/api/verification-report":
                self._send_json(_read_optional_json(self.app_runtime.verify_report_path))
            else:
                self._send_json({"error": "路径不存在。"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/capture":
                self._send_json(self.app_runtime.capture(payload.get("split", "calibration")))
            elif path == "/api/solve":
                self._send_json(self.app_runtime.solve())
            elif path == "/api/verify":
                self._send_json(self.app_runtime.verify())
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


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>腕部相机标定</title>
  <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
  <main class="app-shell">
    <header class="topbar">
      <div>
        <h1>腕部相机标定</h1>
        <p id="sessionLine">固定标定板，移动带腕部相机的机械臂末端</p>
      </div>
      <a class="secondary" href="/api/board.png" target="_blank">下载标定板</a>
    </header>

    <section class="layout">
      <div class="preview-panel">
        <img id="preview" alt="腕部相机预览" src="/api/preview.jpg">
        <div class="status-row">
          <span id="quality" class="badge">等待画面</span>
          <span id="detectInfo">角点 0 · 重投影 无</span>
        </div>
      </div>

      <aside class="control-panel">
        <div class="metrics">
          <div>
            <span class="metric-value" id="calibrationCount">0</span>
            <span class="metric-label">标定样本</span>
          </div>
          <div>
            <span class="metric-value" id="validationCount">0</span>
            <span class="metric-label">验证样本</span>
          </div>
        </div>

        <div class="button-stack">
          <button id="saveCalibration">保存标定样本</button>
          <button id="saveValidation" class="secondary">保存验证样本</button>
          <button id="solve" class="accent">求解腕部外参</button>
          <button id="verify" class="secondary">验证结果</button>
        </div>

        <div class="message-box" id="message">请保持标定板固定不动；每保存一次后移动到新的位置和朝向，不要在同一姿态连续保存。</div>

        <div class="result-box">
          <h2>gripper_T_camera</h2>
          <pre id="matrix">暂无结果</pre>
          <div class="small" id="errorLine"></div>
        </div>
      </aside>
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
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  margin-bottom: 16px;
}

h1 {
  margin: 0 0 4px;
  font-size: 24px;
  font-weight: 700;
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
  white-space: pre-line;
}

.result-box {
  border-top: 1px solid var(--line);
  padding-top: 14px;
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
  .layout {
    grid-template-columns: 1fr;
  }

  .topbar {
    align-items: stretch;
    flex-direction: column;
  }

  .topbar a.secondary {
    width: 100%;
  }
}
"""


APP_JS = """
const els = {
  preview: document.getElementById("preview"),
  sessionLine: document.getElementById("sessionLine"),
  quality: document.getElementById("quality"),
  detectInfo: document.getElementById("detectInfo"),
  calibrationCount: document.getElementById("calibrationCount"),
  validationCount: document.getElementById("validationCount"),
  message: document.getElementById("message"),
  matrix: document.getElementById("matrix"),
  errorLine: document.getElementById("errorLine"),
  buttons: Array.from(document.querySelectorAll("button")),
};

const PREVIEW_REFRESH_MS = 50;
const PREVIEW_TIMEOUT_MS = 5000;
const STATE_REFRESH_MIN_MS = 250;
let previewTimer = null;
let previewInFlight = false;
let lastStateRefreshAt = 0;
let stateRefreshTimer = null;

function setBusy(busy) {
  els.buttons.forEach((button) => { button.disabled = busy; });
}

function fmt(value, digits = 3) {
  if (value === null || value === undefined) return "无";
  return Number(value).toFixed(digits);
}

function setMessage(text) {
  els.message.textContent = text;
}

function renderState(state) {
  els.sessionLine.textContent = `配置 ${state.profile} · 输出目录 ${state.out_dir}`;
  els.calibrationCount.textContent = state.calibration_count;
  els.validationCount.textContent = state.validation_count;
  const detection = state.latest_detection;
  if (detection) {
    els.quality.textContent = detection.quality_label;
    els.quality.className = "badge " + (
      detection.quality === "accepted" ? "ok" : detection.quality === "warning" ? "warn" : "bad"
    );
    els.detectInfo.textContent = `角点 ${detection.corner_count} · 重投影 ${fmt(detection.reprojection_rmse_px)} px`;
    if (detection.warnings && detection.warnings.length) {
      setMessage(detection.warnings.join("；"));
    }
  }
  if (state.result && state.result.gripper_T_camera) {
    els.matrix.textContent = state.result.gripper_T_camera
      .map((row) => row.map((v) => Number(v).toFixed(6)).join("  "))
      .join("\\n");
    els.errorLine.textContent =
      `中位平移 ${fmt(state.result.median_translation_error_mm)} mm · ` +
      `最大平移 ${fmt(state.result.max_translation_error_mm)} mm · ` +
      `中位旋转 ${fmt(state.result.median_rotation_error_deg)} deg`;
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

function refreshStateAfterPreview() {
  const now = Date.now();
  const elapsed = now - lastStateRefreshAt;
  if (elapsed >= STATE_REFRESH_MIN_MS) {
    lastStateRefreshAt = now;
    refreshState();
    return;
  }
  if (stateRefreshTimer) return;
  stateRefreshTimer = setTimeout(() => {
    stateRefreshTimer = null;
    lastStateRefreshAt = Date.now();
    refreshState();
  }, STATE_REFRESH_MIN_MS - elapsed);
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

async function verify() {
  setBusy(true);
  try {
    const data = await api("/api/verify", {method: "POST", body: "{}"});
    const report = data.report;
    setMessage(
      `验证完成：中位平移 ${fmt(report.median_translation_error_mm)} mm，` +
      `最大平移 ${fmt(report.max_translation_error_mm)} mm。`
    );
    renderState(data.state);
  } catch (error) {
    setMessage(error.message);
  } finally {
    setBusy(false);
  }
}

document.getElementById("saveCalibration").addEventListener("click", () => capture("calibration"));
document.getElementById("saveValidation").addEventListener("click", () => capture("validation"));
document.getElementById("solve").addEventListener("click", solve);
document.getElementById("verify").addEventListener("click", verify);

function refreshPreview() {
  if (previewInFlight) return;
  previewInFlight = true;
  let done = false;
  const timeoutId = setTimeout(handleDone, PREVIEW_TIMEOUT_MS);
  function handleDone() {
    if (done) return;
    done = true;
    clearTimeout(timeoutId);
    els.preview.removeEventListener("load", handleDone);
    els.preview.removeEventListener("error", handleDone);
    previewInFlight = false;
    schedulePreviewRefresh();
  }
  els.preview.addEventListener("load", handleDone);
  els.preview.addEventListener("error", handleDone);
  els.preview.src = "/api/preview.jpg?t=" + Date.now();
}

function schedulePreviewRefresh(delay = PREVIEW_REFRESH_MS) {
  if (previewTimer) clearTimeout(previewTimer);
  previewTimer = setTimeout(() => {
    previewTimer = null;
    refreshPreview();
  }, delay);
}

els.preview.addEventListener("load", refreshStateAfterPreview);
schedulePreviewRefresh(0);
refreshState();
"""
