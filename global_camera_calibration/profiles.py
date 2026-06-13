from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BoardProfile:
    name: str
    description: str
    squares_x: int
    squares_y: int
    square_length_m: float
    marker_length_m: float
    dictionary_name: str = "DICT_5X5_1000"
    min_charuco_corners: int = 20
    accept_reprojection_rmse_px: float = 0.6
    warn_reprojection_rmse_px: float = 0.8
    edge_margin_fraction: float = 0.03

    @property
    def board_width_m(self) -> float:
        return self.squares_x * self.square_length_m

    @property
    def board_height_m(self) -> float:
        return self.squares_y * self.square_length_m

    def to_dict(self) -> dict:
        return asdict(self)


_PROFILES = {
    "standard": BoardProfile(
        name="standard",
        description="相机到标定板距离 0.5-1.2 m",
        squares_x=7,
        squares_y=10,
        square_length_m=0.030,
        marker_length_m=0.022,
    ),
    "near": BoardProfile(
        name="near",
        description="相机到标定板距离小于 0.5 m",
        squares_x=7,
        squares_y=10,
        square_length_m=0.020,
        marker_length_m=0.014,
        accept_reprojection_rmse_px=1.2,
        warn_reprojection_rmse_px=1.8,
    ),
}


def get_board_profile(name: str) -> BoardProfile:
    try:
        return _PROFILES[name]
    except KeyError as exc:
        valid = ", ".join(sorted(_PROFILES))
        raise ValueError(f"未知标定板配置 {name!r}。可选配置：{valid}") from exc


def list_board_profiles() -> list[str]:
    return sorted(_PROFILES)
