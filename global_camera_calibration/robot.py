from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import make_transform


_LOCAL_XARM_SDK = Path("/home/haoce/xarm-sdk")
_XARM_READY_STATES = {0, 2}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} 必须是布尔值，例如 1/0、true/false。")


def _float_triplet(value: str | Sequence[float] | None, name: str) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    else:
        parts = list(value)
    if len(parts) != 3:
        raise ValueError(f"{name} 必须包含 3 个数字。")
    try:
        result = [float(part) for part in parts]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须只包含数字。") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 不能包含 NaN 或无穷大。")
    return result


def _ensure_xarm_teleop_importable() -> None:
    if importlib.util.find_spec("xarm_teleop") is not None:
        return
    if _LOCAL_XARM_SDK.exists():
        sys.path.insert(0, str(_LOCAL_XARM_SDK))
    if importlib.util.find_spec("xarm_teleop") is None:
        raise RuntimeError(
            "无法导入 xarm_teleop。请在当前 Python 环境安装 /home/haoce/xarm-sdk，"
            "或设置 PYTHONPATH=/home/haoce/xarm-sdk 后再启动标定网页。"
        )


def xarm_pose_to_base_T_gripper(pose: Any, *, is_radian: bool = False) -> np.ndarray:
    """Convert xArm `[x, y, z, roll, pitch, yaw]` pose to a meter-based transform."""

    pose_array = np.asarray(pose, dtype=float)
    if pose_array.shape != (6,):
        raise ValueError(f"xArm 位姿必须是长度为 6 的向量，当前形状为 {pose_array.shape}。")
    if not np.all(np.isfinite(pose_array)):
        raise ValueError("xArm 位姿不能包含 NaN 或无穷大。")
    rotation = Rotation.from_euler("xyz", pose_array[3:], degrees=not is_radian).as_matrix()
    translation_m = pose_array[:3] / 1000.0
    return make_transform(rotation, translation_m)


def _is_usable_xarm_state(state: Any) -> bool:
    if not bool(state.connected):
        return False
    if state.error_code not in (0, None) or state.warn_code not in (0, None):
        return False
    if state.mode not in (0, None):
        return False
    if state.state is None:
        return True
    return int(state.state) in _XARM_READY_STATES


class RobotController:
    """xArm7 机械臂接口。

    默认读取 `xarm_teleop/config/tele_record.yaml` 中的配置，
    并可用环境变量覆盖常用参数：

    - `EASYCAMCALI_XARM_CONFIG`：xarm_teleop YAML 配置文件。
    - `EASYCAMCALI_XARM_IP` 或 `XARM_IP`：机械臂控制器 IP。
    - `EASYCAMCALI_XARM_ENABLE_ON_CONNECT`：连接后是否自动 `motion_enable`，默认 true。
    - `EASYCAMCALI_XARM_MOVE_WAIT`：点击到点移动是否阻塞等待完成，默认 true。
    - `EASYCAMCALI_XARM_HOVER_RPY`：点击到点时使用的固定姿态，格式 `roll,pitch,yaw`；
      不设置时保持当前姿态。单位跟 xArm 配置的 `is_radian` 一致。
    """

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        robot_ip: str | None = None,
        arm_factory: Callable[[str, bool], Any] | None = None,
        enable_on_connect: bool | None = None,
        move_wait: bool | None = None,
        fixed_hover_rpy: Sequence[float] | None = None,
    ) -> None:
        self._connected = False
        self._controller: Any | None = None
        self._config_path = str(config_path or os.getenv("EASYCAMCALI_XARM_CONFIG") or "") or None
        self._robot_ip = robot_ip or os.getenv("EASYCAMCALI_XARM_IP") or os.getenv("XARM_IP")
        self._arm_factory = arm_factory
        self._enable_on_connect = (
            _env_bool("EASYCAMCALI_XARM_ENABLE_ON_CONNECT", True)
            if enable_on_connect is None
            else bool(enable_on_connect)
        )
        self._move_wait = (
            _env_bool("EASYCAMCALI_XARM_MOVE_WAIT", True) if move_wait is None else bool(move_wait)
        )
        self._fixed_hover_rpy = (
            _float_triplet(fixed_hover_rpy, "fixed_hover_rpy")
            if fixed_hover_rpy is not None
            else _float_triplet(os.getenv("EASYCAMCALI_XARM_HOVER_RPY"), "EASYCAMCALI_XARM_HOVER_RPY")
        )

    def _build_controller(self) -> Any:
        _ensure_xarm_teleop_importable()
        from xarm_teleop.config.schema import load_config
        from xarm_teleop.controllers.xarm7_controller import XArm7Controller

        config = load_config(self._config_path)
        if self._robot_ip:
            config = replace(config, robot=replace(config.robot, ip=self._robot_ip))
        kwargs: dict[str, Any] = {}
        if self._arm_factory is not None:
            kwargs["arm_factory"] = self._arm_factory
        return XArm7Controller(config, **kwargs)

    def _require_controller(self) -> Any:
        if self._controller is None or not self._connected:
            raise RuntimeError("xArm7 尚未连接，请先调用 RobotController.connect()。")
        return self._controller

    def connect(self) -> None:
        """连接 xArm7 控制器并进入普通位置控制模式。"""

        if self._connected:
            return
        controller = self._build_controller()
        self._controller = controller
        try:
            controller.connect()
            if self._enable_on_connect:
                controller.enable()
            self._connected = True
        except Exception as exc:
            self._connected = False
            try:
                controller.disconnect()
            except Exception:
                pass
            self._controller = None
            raise RuntimeError(f"连接 xArm7 失败：{exc}") from exc

    def get_base_T_gripper(self) -> np.ndarray:
        """返回当前末端位姿 `base_T_gripper`，单位为米。"""

        controller = self._require_controller()
        state = controller.get_state()
        if not bool(state.connected):
            raise RuntimeError("xArm7 SDK 报告当前未连接。")
        if state.error_code not in (0, None):
            raise RuntimeError(f"xArm7 当前有错误码 error_code={state.error_code}，不能读取标定位姿。")
        return xarm_pose_to_base_T_gripper(
            state.position,
            is_radian=bool(controller.config.robot.is_radian),
        )

    def is_ready(self) -> bool:
        """返回机械臂是否处于可读位姿、可安全执行命令的状态。"""

        if not self._connected or self._controller is None:
            return False
        try:
            state = self._controller.get_state()
        except Exception:
            return False
        return _is_usable_xarm_state(state)

    def move_to_base_xyz(self, xyz: Any) -> None:
        """移动到 base 坐标系下的目标位置。

        `xyz` 是长度为 3 的米制坐标 `[x, y, z]`。
        点击到点只传位置；默认保持当前末端姿态，可用 `EASYCAMCALI_XARM_HOVER_RPY`
        或构造参数 `fixed_hover_rpy` 指定固定姿态。
        """

        controller = self._require_controller()
        target_xyz_m = np.asarray(xyz, dtype=float)
        if target_xyz_m.shape != (3,):
            raise ValueError(f"目标 xyz 必须是长度为 3 的米制坐标，当前形状为 {target_xyz_m.shape}。")
        if not np.all(np.isfinite(target_xyz_m)):
            raise ValueError("目标 xyz 不能包含 NaN 或无穷大。")

        state = controller.get_state()
        if not bool(state.connected):
            raise RuntimeError("xArm7 SDK 报告当前未连接，不能发送移动命令。")
        if state.error_code not in (0, None):
            raise RuntimeError(f"xArm7 当前有错误码 error_code={state.error_code}，不能发送移动命令。")
        if state.warn_code not in (0, None):
            raise RuntimeError(f"xArm7 当前有警告码 warn_code={state.warn_code}，不能发送移动命令。")
        current_pose = np.asarray(state.position, dtype=float)
        if current_pose.shape != (6,):
            raise RuntimeError(f"xArm7 当前位姿不是长度为 6 的向量，当前形状为 {current_pose.shape}。")
        orientation = self._fixed_hover_rpy if self._fixed_hover_rpy is not None else current_pose[3:].tolist()
        target_pose = np.concatenate([target_xyz_m * 1000.0, np.asarray(orientation, dtype=float)])
        controller.move_pose(target_pose, wait=self._move_wait)

    def close(self) -> None:
        """断开机械臂连接，释放 SDK 资源。"""

        controller = self._controller
        try:
            if controller is not None:
                controller.disconnect()
        finally:
            self._controller = None
            self._connected = False
