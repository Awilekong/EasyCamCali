# 相机外参标定

这个工具用于标定固定全局相机和腕部相机外参。网页实时显示 ChArUco 检测质量，操作者在浏览器中保存样本、求解外参、验证误差，并可做点击到点链路检查。

- 全局相机：机械臂末端刚性安装 ChArUco 标定板，求解 `base_T_camera`。
- 腕部相机：ChArUco 标定板固定在环境中，机械臂带腕部相机运动，求解 `gripper_T_camera`。

## 交互方式

默认只使用本地网页界面。命令行只负责启动服务，现场操作都在浏览器里完成。

选择网页界面的原因：

- Linux 桌面和远程实验机都容易使用，只要能访问本机端口即可。
- 相机画面、角点质量、样本数量、误差结果可以放在一个连续流程里。
- 后续接入不同相机和机械臂时，只需要实现 Python 驱动类，不需要重新做桌面软件打包。

不采用独立桌面软件的原因：

- 打包、显卡/显示环境、Linux 发行版差异会增加维护成本。
- 标定流程本质是本地仪器面板，浏览器已经足够稳定和清晰。

## 安装依赖

推荐使用 Python 3.10。当前项目已按 Python 3.10 测试。

如果机器上已有 `python3.10`：

```bash
python3.10 -m venv .venv310
source .venv310/bin/activate
python -m pip install -r requirements.txt
```

如果机器上没有 `python3.10`，可以用项目内的 `uv` 创建环境：

```bash
.tools/uv/uv python install 3.10
.tools/uv/uv venv --python 3.10 .venv310
.tools/uv/uv pip install --python .venv310/bin/python -r requirements.txt
source .venv310/bin/activate
```

之后确认版本：

```bash
python --version
```

Linux 推荐使用 `opencv-contrib-python-headless`。当前工具通过网页显示画面，不依赖 OpenCV 桌面窗口。
实时预览图里的中文状态由 Pillow 渲染；如果 Linux 上图像中文字仍不能正常显示，请安装中文字体，例如 Ubuntu/Debian：

```bash
sudo apt install fonts-noto-cjk
```

## 相机内参文件

所有机械臂位姿单位使用米。相机坐标系采用 OpenCV optical frame。

```json
{
  "camera_matrix": [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
  "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
  "image_size": [1280, 720],
  "camera_frame": "opencv_optical_frame"
}
```

## 硬件驱动

实现 `CameraInterface` 和 `RobotInterface`，再启动网页。旧参数 `--intrinsics/--camera-driver/--camera-id` 仍作为全局相机参数使用：

```bash
python3 -m global_camera_calibration web \
  --intrinsics intrinsics.json \
  --camera-driver my_drivers:MyCamera \
  --robot-driver my_drivers:MyRobot \
  --camera-id global_0 \
  --out calib_session
```

如果同时接入腕部相机，使用两套相机参数：

```bash
python3 -m global_camera_calibration web \
  --global-intrinsics global_intrinsics.json \
  --global-camera-driver my_drivers:MyGlobalCamera \
  --global-camera-id global_0 \
  --wrist-intrinsics wrist_intrinsics.json \
  --wrist-camera-driver my_drivers:MyWristCamera \
  --wrist-camera-id wrist_0 \
  --robot-driver my_drivers:MyRobot \
  --out calib_session
```

网页启动后默认进入全局相机标定。左上角可用小下拉菜单切换“标定类型”和 `near/standard` 配置；如果没有提供腕部相机参数，腕部相机选项会显示为未配置。

## 标定流程

### 全局相机

1. 打开网页后下载标定板图片，按 100% 比例打印并固定到刚性板。
2. 将标定板刚性安装到机械臂末端法兰或夹具。
3. 在顶部选择标定板配置：`near` 用于小于 0.5 m，`standard` 用于 0.5-1.2 m。开始采集后不能切换配置，避免混用不同尺寸标定板。
4. 移动机械臂，让标定板覆盖不同位置、距离和姿态。
5. 网页显示“通过”时保存标定样本，建议保存 30 个。
6. 额外保存 5 个验证样本。
7. 点击“求解外参”生成待保存结果，确认矩阵和误差后点击“保存外参”写入 `result.yaml`。
8. 如果验证效果不好，可以回到“求解”步骤点击“删除/丢弃外参”；这只删除结果和报告，不会删除已采集样本。
9. 点击“验证结果”检查额外验证样本误差。
10. 使用“点击到点验证”：点击画面中方块顶面中央等深度稳定位置，查看机械臂基座坐标；需要实机检查时，先移动到悬停点，人工确认 XY 是否对准。

### 腕部相机

1. 左上角将标定类型切换为“腕部相机”。
2. 下载对应配置的标定板，按 100% 比例打印并固定到桌面、墙面或稳定支架上。
3. 标定过程中标定板不能移动，机械臂带腕部相机从不同位置、距离和 roll/pitch/yaw 姿态观察它。
4. 网页显示“通过”时保存标定样本，建议保存 30 个。
5. 额外保存 5 个验证样本。
6. 点击“求解腕部外参”生成待保存结果，确认矩阵和误差后点击“保存外参”写入 `wrist/result.yaml`。
7. 使用“点击到点验证”：点击腕部相机画面目标点，程序用当前 `base_T_gripper` 和 `gripper_T_camera` 换算到机械臂基座坐标。

输出文件位于 `--out` 指定目录的子目录中：

- `global/result.yaml`：点击“保存外参”后生成，包含 `base_T_camera`、`camera_T_base`、`gripper_T_board`。
- `wrist/result.yaml`：点击“保存外参”后生成，包含 `gripper_T_camera`、`camera_T_gripper`、`base_T_board`。
- `report.json`：每个标定样本的残差和离群点判断。
- `verification_report.json`：验证样本误差。
- `click_to_point_report.json`：最近一次点击到点验证结果。
- `samples/` 和 `debug/`：原始图和带角点/坐标轴的调试图。

点击到点验证依赖深度图，只用于检查真实任务链路是否可用；全局和腕部外参求解本身都不使用深度图。
