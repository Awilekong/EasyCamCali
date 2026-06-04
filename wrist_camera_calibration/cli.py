from __future__ import annotations

import argparse
import importlib
from typing import Any

from global_camera_calibration.profiles import list_board_profiles


DEFAULT_CAMERA_DRIVER = "realsense"


class ChineseHelpFormatter(argparse.HelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        if isinstance(usage, str) and usage.startswith("用法: "):
            super().add_usage(usage, actions, groups, prefix="")
            return
        if prefix is None or prefix == "usage: ":
            prefix = "用法: "
        super().add_usage(usage, actions, groups, prefix=prefix)


class ChineseArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("add_help", False)
        kwargs.setdefault("formatter_class", ChineseHelpFormatter)
        super().__init__(*args, **kwargs)
        self.add_argument("-h", "--help", action="help", help="显示帮助信息并退出")
        self._positionals.title = "位置参数"
        self._optionals.title = "选项"

    def error(self, message):
        self.print_usage()
        self.exit(2, f"{self.prog}: 错误：{message}\n")


def _load_driver(spec: str | None, *args: Any) -> Any:
    if spec is None:
        return None
    if spec.lower() in {"realsense", "rs"}:
        spec = "global_camera_calibration.realsense:RealSenseCamera"
    if ":" not in spec:
        raise ValueError(f"驱动写法必须是 realsense 或 module:Class，当前为 {spec!r}")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(*args)


def _resolve_intrinsics(path: str | None, camera: Any, parser: argparse.ArgumentParser):
    from .calibrator import load_intrinsics

    if path:
        return load_intrinsics(path)
    try:
        return camera.get_intrinsics()
    except Exception as exc:
        parser.error(
            "没有提供腕部相机内参文件，且无法从腕部相机驱动读取内参。"
            f"请提供 --intrinsics，或确认相机驱动实现 get_intrinsics()。原始错误：{exc}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = ChineseArgumentParser(
        prog="wrist-camera-calibration",
        description="通过本地网页完成腕部相机到机械臂末端的标定。",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        title="命令",
        parser_class=ChineseArgumentParser,
    )

    web = subparsers.add_parser("web", help="启动本地标定网页", description="启动本地腕部相机标定网页。")
    web.add_argument("--profile", choices=list_board_profiles(), required=True, help="标定板配置")
    web.add_argument("--intrinsics", default=None, metavar="内参文件", help="腕部相机内参 YAML/JSON 文件；未提供时尝试从相机读取")
    web.add_argument("--out", default="wrist_calib_session", metavar="输出目录", help="标定会话输出目录，默认 wrist_calib_session")
    web.add_argument("--camera-id", default=None, metavar="相机编号", help="传给腕部相机驱动的相机编号")
    web.add_argument("--camera-driver", default=None, metavar="相机驱动", help="相机驱动，默认 realsense，也可写 module:Class")
    web.add_argument("--robot-driver", default=None, metavar="机械臂驱动", help="高级选项：外部机械臂驱动类，格式为 module:Class；默认使用项目内 RobotController")
    web.add_argument("--color-order", choices=["rgb", "bgr"], default="rgb", help="相机图像颜色顺序")
    web.add_argument("--host", default="127.0.0.1", metavar="监听地址", help="网页服务监听地址")
    web.add_argument("--port", type=int, default=8090, metavar="端口", help="网页服务端口")
    web.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "web":
        from global_camera_calibration.interfaces import UnimplementedCamera
        from global_camera_calibration.robot import RobotController

        from .web import WristCalibrationWebRuntime, run_web_server

        if not args.camera_id:
            parser.error("需要通过 --camera-id 提供腕部 RealSense 序列号。")
        camera = _load_driver(args.camera_driver or DEFAULT_CAMERA_DRIVER, args.camera_id) or UnimplementedCamera(args.camera_id)
        robot = _load_driver(args.robot_driver) if args.robot_driver else RobotController()
        runtime = WristCalibrationWebRuntime(
            camera=camera,
            robot=robot,
            intrinsics=_resolve_intrinsics(args.intrinsics, camera, parser),
            profile=args.profile,
            out_dir=args.out,
            color_order=args.color_order,
        )
        run_web_server(runtime, host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    parser.error(f"未知命令：{args.command}")
    return 2
