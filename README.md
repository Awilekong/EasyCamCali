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

在 Linux 真机环境里，`uv sync` 会同时安装 RealSense 依赖 `pyrealsense2`。

## 硬件接口

### 已内置 RealSense 相机接口

项目已经内置 Intel RealSense driver，并把它作为默认相机。网页只启用传了序列号的相机：

- 只传 `--global-camera-id`：默认打开全局相机标定，腕部相机选项置灰并提示未传序列号。
- 只传 `--wrist-camera-id`：默认打开腕部相机标定，全局相机选项置灰并提示未传序列号。
- 两个都传：两个标定类型都能选择，默认打开全局相机。

RealSense driver 的约定：

- 彩色流：`1280 x 720 @ 30 FPS`，格式为 `RGB8`。
- `capture_color()` 返回 `np.ndarray`，形状为 `(H, W, 3)`，类型为 `uint8`，颜色顺序为 `RGB`。
- 深度流：`Z16`，默认和 RGB 同分辨率，并对齐到彩色图。
- `capture_depth()` 返回 `np.ndarray`，形状为 `(H, W)`，类型为 `float32`，单位为米；无效深度通常为 `0`。
- `get_intrinsics()` 直接从 RealSense 当前彩色流读取内参，所以 RealSense 场景下通常不需要手写 `--global-intrinsics` 或 `--wrist-intrinsics`。
- 外参可跨分辨率复用；内参必须使用当前 RGB/RGBD profile。推荐用高分辨率完成标定，用任务实际分辨率读取内参并生成点云。

### 已内置 xArm7 机械臂接口

项目默认使用 [global_camera_calibration/robot.py](global_camera_calibration/robot.py) 里的 `RobotController`，已按 xArm7 填好，不需要传 `--robot-driver`。它会优先导入当前 Python 环境中的 `xarm_teleop`，若未安装则自动尝试 `/home/haoce/xarm-sdk`。

默认配置来自 `/home/haoce/xarm-sdk/xarm_teleop/config/tele_record.yaml`，也可以用环境变量覆盖：

- `EASYCAMCALI_XARM_CONFIG`：xArm teleop YAML 配置文件。
- `EASYCAMCALI_XARM_IP` 或 `XARM_IP`：机械臂控制器 IP。
- `EASYCAMCALI_XARM_ENABLE_ON_CONNECT`：连接后是否自动使能并切到普通位置模式，默认 `true`。
- `EASYCAMCALI_XARM_MOVE_WAIT`：点击到点移动是否阻塞等待完成，默认 `true`。
- `EASYCAMCALI_XARM_HOVER_RPY`：点击到点移动使用的固定姿态，格式 `roll,pitch,yaw`；不设置时保持当前末端姿态。单位跟 `xarm_teleop` 配置里的 `robot.is_radian` 一致。

xArm SDK 的位姿 `[x, y, z, roll, pitch, yaw]` 会被转换成米制 `4 x 4` 的 `base_T_gripper`。其中 x/y/z 从毫米换算为米，roll/pitch/yaw 按 `xyz` 欧拉角转换；`robot.is_radian=false` 时角度单位为 degree。

### 机械臂接口格式

如果以后要换其他机械臂，可以继续按下面的接口约定修改 `RobotController`，或通过高级参数 `--robot-driver module:Class` 传入外部机械臂类。

必须填写的方法：

- `connect() -> None`  
  连接机械臂控制器。这里初始化 SDK、建立 TCP/ROS/厂商 API 连接。连接成功后把 `self._connected = True`。

- `get_base_T_gripper() -> np.ndarray`  
  返回采集当前帧时的末端位姿，必须是 `4 x 4` 齐次变换矩阵，类型可为 `np.ndarray` 或能转成数组的嵌套列表。单位是米。

  定义为 `base_T_gripper`：把 gripper 坐标系中的点转换到机器人 base 坐标系。

  ```python
  p_base = base_T_gripper @ p_gripper
  ```

  矩阵按行写：

  ```text
  [[r11, r12, r13, tx],
   [r21, r22, r23, ty],
   [r31, r32, r33, tz],
   [0.0, 0.0, 0.0, 1.0]]
  ```

  左上角 `3 x 3` 是从 gripper 到 base 的旋转矩阵，最后一列 `tx/ty/tz` 是 gripper 原点在 base 坐标系下的位置，单位是米。不要直接返回 `[x, y, z, rx, ry, rz]`、四元数或欧拉角；如果机械臂 API 返回这些格式，需要先转换成上面的 `4 x 4` 矩阵。

  `gripper` 坐标系必须和你机器人控制器返回的末端坐标系一致。若控制器使用 TCP offset，本程序求到的外参也会绑定到这个 TCP；若你想以法兰为末端坐标系，需要在机器人侧返回法兰位姿。

- `is_ready() -> bool`  
  机械臂当前处于普通可移动状态时返回 `True`，主要作为状态提示。保存样本会直接调用 `get_base_T_gripper()` 读取当前位姿；到点移动会直接调用 `move_to_base_xyz()`，由驱动内部检查连接、error/warn 并在可恢复状态下切回位置模式。

- `move_to_base_xyz(xyz) -> None`  
  只用于点击到点验证。`xyz` 是长度为 3 的列表或数组，表示机器人 base 坐标系下的目标位置，单位是米。程序只传位置，不传姿态；你可以在 driver 内部使用固定安全姿态、当前姿态或自己的安全策略。

- `close() -> None`  
  断开机械臂连接。

一个最小实现骨架：

```python
class RobotController:
    def connect(self):
        self.robot = 你的SDK.connect(...)
        self._connected = True

    def get_base_T_gripper(self):
        pose = self.robot.get_current_pose()
        return 把pose转换成4x4矩阵且单位为米

    def is_ready(self):
        return self._connected and self.robot.is_ready()

    def move_to_base_xyz(self, xyz):
        self.robot.move_linear_xyz(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))

    def close(self):
        self.robot.close()
        self._connected = False
```

### CLI 参数含义

- `--global-camera-id`  
  全局 RealSense 序列号。传了这个参数，网页启用全局相机；没传则全局相机下拉项置灰。

- `--wrist-camera-id`  
  腕部 RealSense 序列号。传了这个参数，网页启用腕部相机；没传则腕部相机下拉项置灰。

- `--out`  
  标定数据根目录，默认 `calib_session`。实际保存路径会按类型和序列号分层，例如 `calib_session/global/123456/`、`calib_session/wrist/654321/`，便于同一类型不同相机中断后继续读取。

- `--profile near|standard`  
  初始标定板配置，默认 `near`。`near` 用于小于 `0.5 m`，`standard` 用于 `0.5-1.2 m`。

- `--initial-mode auto|global|wrist`  
  初始打开的标定类型，默认 `auto`。`auto` 规则是：只传全局就打开全局，只传腕部就打开腕部，两者都传就打开全局。

- `--global-intrinsics`  
  全局相机内参文件。RealSense 场景通常不用写；程序会直接从相机读取当前彩色流内参。只有你想强制覆盖内参，或以后使用不能自动读内参的相机时才需要传。

- `--wrist-intrinsics`  
  腕部相机内参文件。RealSense 场景通常不用写。

- `--host`、`--port`  
  网页服务监听地址和端口，默认 `127.0.0.1:8080`。

- `--no-browser`  
  启动后不自动打开浏览器，适合远程 Linux 桌面或 SSH 端口转发。

- `--color-order rgb|bgr`  
  相机彩色图颜色顺序，默认 `rgb`。内置 RealSense 返回 RGB，不需要改。

高级兼容参数：

- `--global-camera-driver`、`--wrist-camera-driver`  
  默认都是 `realsense`，通常不用写。以后换非 RealSense 相机时可写 `module:Class`。

- `--robot-driver`  
  默认不用写。只有不想编辑项目内 `RobotController`，而想从外部 Python 模块加载机械臂类时才使用 `module:Class`。

- `--camera-id`、`--camera-driver`、`--intrinsics`  
  旧版全局相机参数，仍兼容；新项目建议使用 `--global-*`。

## 启动网页

只标定全局相机：

```bash
uv run easycamcali web \
  --global-camera-id 242222070248
```

只标定腕部相机：

```bash
uv run easycamcali web \
  --wrist-camera-id 你的腕部相机序列号
```

同时接入全局相机和腕部相机：

```bash
uv run easycamcali web \
  --global-camera-id 你的全局相机序列号 \
  --wrist-camera-id 你的腕部相机序列号
```

使用自定义相机且内参不能自动读取时：

```bash
uv run easycamcali web \
  --global-intrinsics global_intrinsics.json \
  --global-camera-driver my_drivers:MyGlobalCamera \
  --global-camera-id global_0
```

网页启动后打开：

```text
http://127.0.0.1:8080
```

## 标定流程

1. 在左上角选择标定类型：全局相机或腕部相机。
2. 选择标定板配置：`near` 或 `standard`。
3. 点击“下载标定板 PDF”，浏览器会直接下载 PDF；按 100% 比例打印并固定到刚性板。
4. 按网页提示采集标定样本，至少 20 个，推荐 30 个；采坏了可删除上一条或清空本步骤样本。
5. 额外采集 5 个验证样本；验证样本同样支持删除上一条或清空。
6. 点击求解，网页会显示矩阵、误差条和可靠性结论；确认后点击保存外参。
7. 用验证和点击到点步骤检查结果。验证会给出“可靠/需复查/不可靠”的结论。

步骤 2 和步骤 4 都支持续采。步骤 2 在已有外参后继续采集时，旧外参会标记为“需重新求解”，保存新外参后才能继续验证和到点。步骤 4 继续采集验证样本时，旧验证报告会标记为“需更新”，重新点击“验证结果”即可。

全局相机标定要求标定板刚性安装在机械臂末端；腕部相机标定要求标定板固定在环境中，不能随机械臂运动。

## 输出

全局相机输出，假设序列号为 `123456`：

- `calib_session/global/123456/session.yaml`
- `calib_session/global/123456/result.yaml`
- `calib_session/global/123456/report.json`
- `calib_session/global/123456/verification_report.json`
- `calib_session/global/123456/click_to_point_report.json`
- `calib_session/global/123456/board/`
- `calib_session/global/123456/samples/`
- `calib_session/global/123456/debug/`

腕部相机输出，假设序列号为 `654321`：

- `calib_session/wrist/654321/session.yaml`
- `calib_session/wrist/654321/result.yaml`
- `calib_session/wrist/654321/report.json`
- `calib_session/wrist/654321/verification_report.json`
- `calib_session/wrist/654321/click_to_point_report.json`
- `calib_session/wrist/654321/board/`
- `calib_session/wrist/654321/samples/`
- `calib_session/wrist/654321/debug/`

同一类型换另一台相机时会进入新的序列号目录；再次启动同一序列号会读取原目录中的 `session.yaml`，便于中断后继续。

## 测试

```bash
uv run python -m unittest discover -s tests
```
