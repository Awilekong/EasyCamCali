from __future__ import annotations

import argparse
import importlib
from typing import Any

from global_camera_calibration.profiles import list_board_profiles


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
    if ":" not in spec:
        raise ValueError(f"驱动写法必须是 module:Class，当前为 {spec!r}")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(*args)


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
    web.add_argument("--intrinsics", required=True, metavar="内参文件", help="腕部相机内参 YAML/JSON 文件")
    web.add_argument("--out", required=True, metavar="输出目录", help="标定会话输出目录")
    web.add_argument("--camera-id", default=None, metavar="相机编号", help="传给腕部相机驱动的相机编号")
    web.add_argument("--camera-driver", default=None, metavar="相机驱动", help="相机驱动类，格式为 module:Class")
    web.add_argument("--robot-driver", default=None, metavar="机械臂驱动", help="机械臂驱动类，格式为 module:Class")
    web.add_argument("--color-order", choices=["rgb", "bgr"], default="rgb", help="相机图像颜色顺序")
    web.add_argument("--host", default="127.0.0.1", metavar="监听地址", help="网页服务监听地址")
    web.add_argument("--port", type=int, default=8090, metavar="端口", help="网页服务端口")
    web.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "web":
        from global_camera_calibration.interfaces import UnimplementedCamera, UnimplementedRobot

        from .calibrator import load_intrinsics
        from .web import WristCalibrationWebRuntime, run_web_server

        camera = _load_driver(args.camera_driver, args.camera_id) or UnimplementedCamera(args.camera_id)
        robot = _load_driver(args.robot_driver) or UnimplementedRobot()
        runtime = WristCalibrationWebRuntime(
            camera=camera,
            robot=robot,
            intrinsics=load_intrinsics(args.intrinsics),
            profile=args.profile,
            out_dir=args.out,
            color_order=args.color_order,
        )
        run_web_server(runtime, host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    parser.error(f"未知命令：{args.command}")
    return 2
