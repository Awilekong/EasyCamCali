# 腕部相机标定

这个工具用于标定安装在机械臂末端的腕部相机外参。标定板必须固定在环境中，机械臂带着腕部相机从多个姿态观察同一块 ChArUco 标定板。

## 标定思路

腕部相机使用标准 eye-in-hand 手眼标定：

```text
base_T_gripper_i @ gripper_T_camera @ camera_T_board_i = base_T_board
```

要求：

- 标定板固定不动，不能装在机械臂末端。
- 机械臂末端和腕部相机刚性连接。
- 每帧记录机器人实际 `base_T_gripper`。
- 每帧通过 ChArUco 检测得到 `camera_T_board`。
- 最终求解 `gripper_T_camera`，同时估计固定标定板的 `base_T_board`。

## 交互方式

现场只使用本地网页界面。命令行只负责启动网页服务。

## 安装依赖

推荐使用 Python 3.10。当前项目已按 Python 3.10 测试。

```bash
source .venv310/bin/activate
python --version
```

如果还没有 `.venv310`，请参考全局相机标定工具中的 Python 3.10 环境配置方式。

## 相机内参文件

所有机械臂位姿单位使用米。相机坐标系采用 OpenCV optical frame。
如果相机 driver 能实现 `get_intrinsics()`，内参文件可以不传；默认 RealSense driver 会直接读取当前彩色流内参。

```json
{
  "camera_matrix": [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
  "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
  "image_size": [1280, 720],
  "camera_frame": "opencv_optical_frame"
}
```

## 启动网页

使用内置 RealSense driver：

```bash
uv run wrist-camera-calibration web \
  --profile standard \
  --camera-id 你的腕部相机序列号
```

使用自定义相机且不能自动读取内参时：

```bash
python -m wrist_camera_calibration web \
  --profile standard \
  --intrinsics intrinsics.json \
  --camera-driver my_drivers:MyWristCamera \
  --camera-id wrist_0
```

## 标定流程

1. 打开网页后下载标定板 PDF，按 100% 比例打印并固定到刚性板。
2. 将标定板固定在桌面、墙面或稳定支架上，标定过程中不能移动。
3. 移动机械臂末端，让腕部相机从不同位置和不同姿态观察标定板。
4. 网页显示“通过”时保存标定样本，建议保存 30 个。
5. 额外保存 5 个验证样本。
6. 点击“求解腕部外参”，再点击“验证结果”。

输出文件位于 `--out` 指定目录：

- `result.yaml`：`gripper_T_camera`、`camera_T_gripper`、`base_T_board`、`board_T_base`。
- `report.json`：每个标定样本的残差和离群点判断。
- `verification_report.json`：验证样本误差。
- `samples/` 和 `debug/`：原始图和带角点/坐标轴的调试图。
