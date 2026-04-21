# Non-ROS Master-Slave Teleop & Recorder

此模块实现一个非 ROS 的主从臂遥操作与数据采集流水线，支持将自制主臂通过串口读取，并将命令发送到仓库内的 Dobot（Bestman）机械臂。同时可选支持 Intel RealSense D415 摄像头采集彩色与深度图。

文件说明：

- `master_reader.py`：通过串口读取主臂伺服 PWM 并转换为角度（线程化）。
- `teleop_recorder.py`：负责双摄像头（或 RealSense）帧采集、预览与将每帧保存为 jpg 与 `meta.npz`。
- `dobot_adapter.py`：将角度映射并发送到仓库内的 Dobot API（`src/uarm/scripts/Follower_Arm/Dobot/api.py`）。
- `run_teleop.py`：主运行脚本，整合 reader、adapter、recorder。
- `requirements.txt`：依赖（OpenCV、numpy、pyserial）。若使用 RealSense，请额外安装 `pyrealsense2`。

快速运行：

1. 创建并激活虚拟环境：
```
python -m venv .venv
source .venv/bin/activate
```
2. 安装依赖：
```
pip install -r src/non_ros_teleop/requirements.txt
# 如果使用 Intel RealSense D415，另外安装 pyrealsense2：
pip install pyrealsense2
```
3. 运行（示例）：
```
cd src/non_ros_teleop
# 使用 Dobot 网络控制并 RealSense 摄像头：
python run_teleop.py --port /dev/ttyUSB0 --use_dobot --dobot_ip 192.168.5.1 --use_realsense --hz 30

# 仅本地测试（DummyAdapter）并使用普通摄像头：
python run_teleop.py --port /dev/ttyUSB0 --cam0 0 --cam1 1
```

记录结果：脚本停止（Ctrl+C）后会把一条 episode 保存到 `~/non_ros_save/episode_X/`，其中包含每帧的 jpg 文件和 `meta.npz`（时间戳、state、action）。

注意事项：
- 确保 Dobot（Bestman）机械臂的 IP、局域网连通性和 `api.py` 中的端口设置正确。
- 使用 RealSense 时需安装官方驱动并让用户有权限访问设备（或使用 sudo）。

后续可以由我帮助：
- 将数据保存为 RLDS TFRecord（与你的项目一致）；
- 根据你实际 Dobot calibration 调整 `dobot_adapter.py` 中的 `init_qpos` 映射；
- 将 adapter 改为异步或带速度限制的 smoother。
