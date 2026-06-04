# EasyCamCali

EasyCamCali 是一个本地网页式机械臂相机外参标定工具，支持固定全局相机和腕部相机。程序使用 ChArUco 标定板、RGB 图像、相机内参和机器人实际 `base_T_gripper` 位姿求解外参；深度图只用于最后的点击到点链路验证，不参与外参求解。

## 功能

- 全局相机标定：机械臂末端刚性安装 ChArUco 标定板，求解 `base_T_camera`。
- 腕部相机标定：ChArUco 标定板固定在环境中，机械臂带腕部相机运动，求解 `gripper_T_camera`。
- 本地网页交互：实时预览检测效果、保存样本、求解、手动保存/删除结果、验证误差、点击到点。
- 标定板配置：`near` 适用于小于 `0.5 m`，`standard` 适用于 `0.5-1.2 m`。
- 输出隔离：统一输出目录下自动分为 `global/` 和 `wrist/` 两个子目录。

## 安装

推荐 Python 3.10 和 uv：

```bash
uv sync
```

如果不用 uv，也可以用 pip：

```bash
python3.10 -m venv .venv310
source .venv310/bin/activate
python -m pip install -r requirements.txt
```

Linux 推荐使用 `opencv-contrib-python-headless`。实时预览中的中文状态由 Pillow 渲染；如果 Linux 上中文不能正常显示，可安装中文字体：

```bash
sudo apt install fonts-noto-cjk
```

## 硬件接口

相机和机械臂接口先由用户自己实现：

- `CameraInterface.open()`
- `CameraInterface.capture_color()`
- `CameraInterface.capture_depth()`
- `CameraInterface.close()`
- `RobotInterface.connect()`
- `RobotInterface.get_base_T_gripper()`
- `RobotInterface.is_ready()`
- `RobotInterface.move_to_base_xyz()`
- `RobotInterface.close()`

驱动通过 `module:Class` 形式传入 CLI。

## 启动网页

只使用全局相机时：

```bash
uv run easycamcali web \
  --global-intrinsics global_intrinsics.json \
  --global-camera-driver my_drivers:MyGlobalCamera \
  --global-camera-id global_0 \
  --robot-driver my_drivers:MyRobot \
  --out calib_session
```

同时接入全局相机和腕部相机时：

```bash
uv run easycamcali web \
  --global-intrinsics global_intrinsics.json \
  --global-camera-driver my_drivers:MyGlobalCamera \
  --global-camera-id global_0 \
  --wrist-intrinsics wrist_intrinsics.json \
  --wrist-camera-driver my_drivers:MyWristCamera \
  --wrist-camera-id wrist_0 \
  --robot-driver my_drivers:MyRobot \
  --out calib_session
```

旧参数 `--intrinsics`、`--camera-driver`、`--camera-id` 仍兼容作为全局相机参数。

网页启动后打开：

```text
http://127.0.0.1:8080
```

## 标定流程

1. 在左上角选择标定类型：全局相机或腕部相机。
2. 选择标定板配置：`near` 或 `standard`。
3. 下载标定板图片，按 100% 比例打印并固定到刚性板。
4. 按网页提示采集标定样本，至少 20 个，推荐 30 个。
5. 额外采集 5 个验证样本。
6. 点击求解，确认矩阵和误差后点击保存外参。
7. 用验证和点击到点步骤检查结果。

全局相机标定要求标定板刚性安装在机械臂末端；腕部相机标定要求标定板固定在环境中，不能随机械臂运动。

## 输出

全局相机输出：

- `calib_session/global/result.yaml`
- `calib_session/global/report.json`
- `calib_session/global/verification_report.json`
- `calib_session/global/click_to_point_report.json`
- `calib_session/global/samples/`
- `calib_session/global/debug/`

腕部相机输出：

- `calib_session/wrist/result.yaml`
- `calib_session/wrist/report.json`
- `calib_session/wrist/verification_report.json`
- `calib_session/wrist/click_to_point_report.json`
- `calib_session/wrist/samples/`
- `calib_session/wrist/debug/`

## 测试

```bash
uv run python -m unittest discover -s tests
```
