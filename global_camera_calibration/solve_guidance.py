from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .geometry import as_transform, rotation_error_deg


@dataclass(frozen=True)
class RobotMotionStats:
    sample_count: int
    max_translation_mm: float | None
    max_rotation_deg: float | None


def format_solve_error_with_guidance(error: Exception, samples: Iterable[object]) -> str:
    original = str(error).strip() or error.__class__.__name__
    if "操作提示：" in original:
        return original

    hints = _operator_hints(_robot_motion_stats(samples))
    return f"技术提示：{original}\n\n操作提示：\n" + "\n".join(f"- {hint}" for hint in hints)


def _robot_motion_stats(samples: Iterable[object]) -> RobotMotionStats:
    poses = []
    for sample in samples:
        if not bool(getattr(sample, "accepted", True)):
            continue
        if getattr(sample, "split", "calibration") != "calibration":
            continue
        try:
            poses.append(as_transform(getattr(sample, "base_T_gripper")))
        except Exception:
            continue

    if len(poses) < 2:
        return RobotMotionStats(len(poses), None, None)

    max_translation_m = 0.0
    max_rotation_deg = 0.0
    for i, left in enumerate(poses):
        for right in poses[i + 1 :]:
            max_translation_m = max(
                max_translation_m,
                float(np.linalg.norm(left[:3, 3] - right[:3, 3])),
            )
            max_rotation_deg = max(max_rotation_deg, rotation_error_deg(left, right))

    return RobotMotionStats(
        sample_count=len(poses),
        max_translation_mm=max_translation_m * 1000.0,
        max_rotation_deg=max_rotation_deg,
    )


def _operator_hints(stats: RobotMotionStats) -> list[str]:
    hints: list[str] = []
    if stats.max_translation_mm is None or stats.max_rotation_deg is None:
        if stats.sample_count == 1:
            hints.append("当前只有 1 个可用于求解的标定样本；需要保存多个不同机械臂姿态。")
        else:
            hints.append("当前没有可用于求解的标定样本；请先在采集步骤保存标定样本。")
        hints.append("每保存一次后移动到新的位置和朝向，不要在同一个姿态连续保存。")
        hints.append("建议累计 20-30 个分散姿态，覆盖左右、前后、上下和不同倾斜角。")
        return hints

    hints.append(
        f"当前用于求解的标定样本有 {stats.sample_count} 个；"
        f"机械臂样本之间最大位置变化约 {stats.max_translation_mm:.1f} mm，"
        f"最大朝向变化约 {stats.max_rotation_deg:.1f} deg。"
    )
    if stats.max_translation_mm < 1.0 and stats.max_rotation_deg < 0.5:
        hints.append("请保证标定样本分布在不同机械臂位姿下，当前样本的位姿变化不足以支撑外参求解。")
    elif stats.max_rotation_deg < 5.0:
        hints.append("末端朝向变化偏小；只换位置、或者只小幅晃动，通常不够求解。")
    elif stats.max_translation_mm < 10.0:
        hints.append("位置变化偏小；建议让标定板在画面里覆盖左、右、上、下、远、近等区域。")
    else:
        hints.append("如果仍然求解失败，优先检查是否有大量重复姿态或角点检测不稳定。")
    hints.append("重新采集时，每保存一次后换位置和末端朝向；建议 20-30 个分散姿态。")
    return hints
