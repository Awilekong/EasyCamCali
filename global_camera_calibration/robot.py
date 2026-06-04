from __future__ import annotations

from typing import Any

import numpy as np


class RobotController:
    """机械臂接口模板。

    部署到真机时，请直接在这个类里填写你的机械臂 SDK 调用。
    程序默认实例化这个类，不需要在命令行传 `--robot-driver`。
    """

    def __init__(self) -> None:
        self._connected = False

    def connect(self) -> None:
        """连接机械臂控制器。

        你需要在这里初始化机械臂 SDK、建立网络连接或打开控制器句柄。
        连接成功后请把 `self._connected` 设为 True。
        """
        raise NotImplementedError("请在 global_camera_calibration/robot.py 中实现 RobotController.connect()。")

    def get_base_T_gripper(self) -> np.ndarray:
        """返回当前末端位姿 `base_T_gripper`。

        返回值必须是 4x4 齐次矩阵，单位为米，含义是把 gripper 坐标系中的点转换到 robot base 坐标系：

            p_base = base_T_gripper @ p_gripper

        矩阵格式必须为：

            [[r11, r12, r13, tx],
             [r21, r22, r23, ty],
             [r31, r32, r33, tz],
             [0.0, 0.0, 0.0, 1.0]]

        不要直接返回 `[x, y, z, rx, ry, rz]`、欧拉角或四元数；如果机械臂 SDK 返回这些格式，
        请先在这里转换成 4x4 矩阵。
        """
        raise NotImplementedError("请在 global_camera_calibration/robot.py 中实现 RobotController.get_base_T_gripper()。")

    def is_ready(self) -> bool:
        """返回机械臂是否处于可读位姿、可安全执行命令的状态。"""
        return bool(self._connected)

    def move_to_base_xyz(self, xyz: Any) -> None:
        """移动到 base 坐标系下的目标位置。

        `xyz` 是长度为 3 的米制坐标 `[x, y, z]`。
        这个方法只用于最后“点击到点验证”的悬停移动。
        程序不传姿态；请在这里使用你认为安全的固定姿态、当前姿态或工具姿态策略。
        """
        raise NotImplementedError("请在 global_camera_calibration/robot.py 中实现 RobotController.move_to_base_xyz()。")

    def close(self) -> None:
        """断开机械臂连接，释放 SDK 资源。"""
        self._connected = False
