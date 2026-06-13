from __future__ import annotations

from typing import Any

import numpy as np

from .interfaces import CameraIntrinsics


class RealSenseCamera:
    """Intel RealSense RGB-D 相机驱动。

    `camera_id` 对应 RealSense 序列号；只接一台相机时可以不填。
    `capture_color()` 返回 RGB 图像，`capture_depth()` 返回与彩色图对齐的米制深度图。
    """

    def __init__(
        self,
        camera_id: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        depth_width: int | None = None,
        depth_height: int | None = None,
        depth_fps: int | None = None,
        align_depth_to_color: bool = True,
        warmup_frames: int = 10,
        timeout_ms: int = 5000,
    ) -> None:
        self.camera_id = camera_id
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.depth_width = int(depth_width) if depth_width is not None else self.width
        self.depth_height = int(depth_height) if depth_height is not None else self.height
        self.depth_fps = int(depth_fps) if depth_fps is not None else self.fps
        self.align_depth_to_color = bool(align_depth_to_color)
        self.warmup_frames = int(warmup_frames)
        self.timeout_ms = int(timeout_ms)
        self._rs: Any | None = None
        self._pipeline: Any | None = None
        self._profile: Any | None = None
        self._align: Any | None = None
        self._depth_scale_m = 0.001

    def open(self) -> None:
        if self._pipeline is not None:
            return
        rs = self._import_realsense()
        pipeline = rs.pipeline()
        config = rs.config()
        if self.camera_id:
            config.enable_device(str(self.camera_id))
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        config.enable_stream(rs.stream.depth, self.depth_width, self.depth_height, rs.format.z16, self.depth_fps)
        self._profile = pipeline.start(config)
        self._pipeline = pipeline
        self._align = rs.align(rs.stream.color) if self.align_depth_to_color else None
        self._depth_scale_m = self._read_depth_scale()
        for _ in range(max(self.warmup_frames, 0)):
            self._wait_frames(align=False)

    def get_intrinsics(self) -> CameraIntrinsics:
        self.open()
        assert self._profile is not None
        rs = self._import_realsense()
        stream_profile = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = stream_profile.get_intrinsics()
        distortion_model = str(intr.model)
        if distortion_model.startswith("distortion."):
            distortion_model = distortion_model.split(".", 1)[1]
        return CameraIntrinsics(
            camera_matrix=[
                [float(intr.fx), 0.0, float(intr.ppx)],
                [0.0, float(intr.fy), float(intr.ppy)],
                [0.0, 0.0, 1.0],
            ],
            dist_coeffs=[float(v) for v in intr.coeffs],
            image_size=(int(intr.width), int(intr.height)),
            camera_frame="realsense_color_optical_frame",
            distortion_model=distortion_model,
        )

    def capture_color(self) -> np.ndarray:
        frames = self._wait_frames(align=False)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("RealSense 没有返回彩色帧。")
        return np.asanyarray(color_frame.get_data()).copy()

    def capture_depth(self) -> np.ndarray:
        frames = self._wait_frames(align=True)
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            raise RuntimeError("RealSense 没有返回深度帧。")
        depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        return depth_raw * float(self._depth_scale_m)

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
        self._pipeline = None
        self._profile = None
        self._align = None

    def _import_realsense(self) -> Any:
        if self._rs is not None:
            return self._rs
        try:
            import pyrealsense2 as rs
        except Exception as exc:  # pragma: no cover - 只在未安装 RealSense SDK 时触发
            raise RuntimeError(
                "未安装 pyrealsense2，不能使用 RealSenseCamera。"
                "请在 Linux RealSense 环境中执行：uv sync"
            ) from exc
        self._rs = rs
        return rs

    def _wait_frames(self, *, align: bool) -> Any:
        self.open()
        assert self._pipeline is not None
        frames = self._pipeline.wait_for_frames(self.timeout_ms)
        if align and self._align is not None:
            frames = self._align.process(frames)
        return frames

    def _read_depth_scale(self) -> float:
        if self._profile is None:
            return 0.001
        device = self._profile.get_device()
        sensor = device.first_depth_sensor()
        return float(sensor.get_depth_scale())
