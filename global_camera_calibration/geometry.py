from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation


def make_transform(rotation: np.ndarray, translation: Iterable[float]) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return transform


def as_transform(matrix: object, name: str = "transform") -> np.ndarray:
    transform = np.asarray(matrix, dtype=float)
    if transform.shape != (4, 4):
        raise ValueError(f"{name} 必须是 4x4 矩阵，当前形状为 {transform.shape}")
    if not np.allclose(transform[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-7):
        raise ValueError(f"{name} 的最后一行必须是齐次坐标 [0, 0, 0, 1]")
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = as_transform(transform)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inv = np.eye(4, dtype=float)
    inv[:3, :3] = rotation.T
    inv[:3, 3] = -rotation.T @ translation
    return inv


def transform_from_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(6)
    rotation = Rotation.from_rotvec(vector[:3]).as_matrix()
    return make_transform(rotation, vector[3:])


def vector_from_transform(transform: np.ndarray) -> np.ndarray:
    transform = as_transform(transform)
    rotation_vector = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
    return np.concatenate([rotation_vector, transform[:3, 3]])


def rotation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    delta = right[:3, :3].T @ left[:3, :3]
    radians = Rotation.from_matrix(delta).magnitude()
    return math.degrees(radians)


def translation_error_m(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left[:3, 3] - right[:3, 3]))


def pose_residual(
    left: np.ndarray,
    right: np.ndarray,
    translation_sigma_m: float,
    rotation_sigma_deg: float,
) -> np.ndarray:
    translation = (left[:3, 3] - right[:3, 3]) / translation_sigma_m
    rotation_delta = right[:3, :3].T @ left[:3, :3]
    rotation = Rotation.from_matrix(rotation_delta).as_rotvec() / math.radians(rotation_sigma_deg)
    return np.concatenate([translation, rotation])


def average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("不能对空位姿列表求平均")
    translations = np.asarray([as_transform(t)[:3, 3] for t in transforms], dtype=float)
    rotations = Rotation.from_matrix([as_transform(t)[:3, :3] for t in transforms])
    mean_rotation = rotations.mean().as_matrix()
    mean_translation = np.mean(translations, axis=0)
    return make_transform(mean_rotation, mean_translation)


def perturb_transform(transform: np.ndarray, vector_delta: np.ndarray) -> np.ndarray:
    delta = transform_from_vector(vector_delta)
    return as_transform(transform) @ delta
