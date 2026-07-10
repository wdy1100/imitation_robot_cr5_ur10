# Imitation Robot - 机械臂遥操作与点云分割

一个用于机械臂遥操作、数据采集和点云语义分割的完整项目，支持 UR10 和 CR5 机械臂，并使用 MechMind 3D 相机进行真实点云数据采集。

## 📁 项目结构

```
imitation_robot/
├── wdy_test/              # 机械臂遥操作与真实数据采集
│   ├── ur10_teleop.py     # UR10 遥操作主程序
│   ├── cr5_teleop.py      # CR5 遥操作主程序
│   ├── data_recorder.py   # 多传感器数据记录器
│   ├── eval_robomimic_real.py  # Robomimic策略真实环境评估
│   ├── dual_camera_viewer.py   # 双相机实时显示
│   └── ...                # 其他工具脚本
├── 3d_pointcloud/         # 点云数据处理与分割
│   ├── PointNeXt/         # PointNeXt点云分割框架
│   │   ├── wdy_code/      # 核心代码
│   │   ├── wdy_utils/     # 工具函数
│   │   ├── README.md      # PointNeXt说明
│   │   ├── README_wdy.md  # 项目记录
│   │   └── requirements.txt # 点云分割依赖
│   └── assets/            # 数据资源（已在 .gitignore 中忽略）
├── LeRobot-Anything-U-Arm/ # LeRobot主臂硬件控制
│   ├── src/uarm/          # uarm舵机控制代码
│   ├── requirements.txt   # LeRobot依赖
│   └── README_CN.md       # LeRobot中文文档
├── python_urx/            # UR10机器人控制库
│   ├── urx/               # urx核心模块
│   ├── NetFT-master/      # ATI力传感器驱动
│   ├── pyNetFT/           # ATI力传感器Python接口
│   ├── mesh_mind/         # MechMind相机示例
│   └── setup.py           # 安装脚本
├── TCP_IP_Python_V3/      # CR5机器人TCP/IP控制库
│   ├── dobot_api.py       # Dobot CR5 API
│   └── PythonExample.py   # 使用示例
├── requirements.txt       # 项目基础依赖
├── ReadMe.md              # 原有记录文档（包含常见问题）
├── .gitignore             # Git忽略规则
└── README.md              # 项目说明文档（本文件）
```

## 🚀 主要功能

### 1. 机械臂遥操作 (wdy_test)

- **主臂**: LeRobot-anything-u-arm（7自由度，低成本硬件）
- **从臂**: UR10 / Dobot CR5
- **控制频率**: 150Hz
- **数据记录**: 多传感器同步采集（RealSense RGB、MechMind RGB、ATI力传感器）
- **输出格式**: HDF5 (.h5)

### 2. 点云数据采集与处理 (3d_pointcloud)

- **真实数据采集**: MechMind 3D相机获取深度图、RGB、法向量、曲率、深度突变
- **合成数据生成**: Blender渲染轴孔场景，支持颜色/光照/位姿随机化
- **语义分割**: 基于 PointNeXt 的轴(peg)、孔(hole)、背景三分类
- **几何特征增强**: 法向量、曲率、深度突变等特征提升分割精度

## 🛠️ 环境依赖

### 1. 创建 Conda 环境

```bash
conda create -n isaaclab4.5 python=3.10
conda activate isaaclab4.5
```

### 2. 安装基础依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 LeRobot-Anything-U-Arm（主臂控制）

```bash
cd LeRobot-Anything-U-Arm
pip install -r requirements.txt
```

**注意**: 如果不需要完整的仿真功能，可以只安装必要的串口和舵机依赖：

```bash
pip install pyserial feetech-servo-sdk
```

### 4. 安装 python_urx（UR10 控制 + ATI 传感器）

```bash
# 安装 urx 库（控制 UR10 机器人）
cd python_urx
pip install -e .

# 安装 ATI 力传感器驱动（NetFT）
cd NetFT-master
pip install -e .

# 安装 pyNetFT（ATI 传感器 Python 接口）
cd ../pyNetFT
pip install -e .
```

### 5. 配置 TCP_IP_Python_V3（CR5 控制）

TCP_IP_Python_V3 不需要安装，只需添加到 PYTHONPATH 即可：

```bash
# 方法1：临时添加（每次终端都需要执行）
export PYTHONPATH=$PYTHONPATH:/path/to/imitation_robot/TCP_IP_Python_V3

# 方法2：永久添加（编辑 ~/.bashrc 或 ~/.zshrc）
echo 'export PYTHONPATH=$PYTHONPATH:/path/to/imitation_robot/TCP_IP_Python_V3' >> ~/.bashrc
source ~/.bashrc
```

### 6. 安装 MechMind 相机驱动

```bash
# MechEyeAPI（Python 接口）
pip install MechEyeAPI

# 安装 MeshMind SDK（从官方下载）
# https://downloads.mech-mind.com.cn/?tab=tab-sdk
```

### 7. 安装 RealSense 相机驱动

```bash
# pyrealsense2 已包含在 requirements.txt 中
# 如需完整安装 RealSense SDK（Ubuntu）：
# sudo apt-get install librealsense2-dkms librealsense2-utils
```

### 8. 安装点云分割依赖

```bash
cd 3d_pointcloud/PointNeXt
pip install -r requirements.txt
```

## 📖 使用指南

### 1. 机械臂遥操作

#### UR10 遥操作

```bash
cd wdy_test
python ur10_teleop.py \
    --robot_ip 192.168.1.3 \
    --port /dev/ttyUSB0 \
    --hz 150 \
    --record \
    --data_dir ./data
```

#### CR5 遥操作

```bash
cd wdy_test
python cr5_teleop.py \
    --ip 192.168.5.1 \
    --port /dev/ttyUSB0 \
    --hz 150 \
    --record
```

#### 操作说明

- 按 `Enter` 键：开始/停止数据录制
- 停止录制时，机器人自动返回原点
- 按 `Ctrl+C`：退出程序

### 2. 点云数据采集

#### 真实数据采集

```bash
cd 3d_pointcloud/PointNeXt
python wdy_code/capture_real_data.py \
    --output ../assets/real_raw_data/新数据 \
    --count 20
```

#### 合成数据生成

```bash
cd 3d_pointcloud/PointNeXt
blender --background --python wdy_code/generate_dataset.py -- \
    --blend-dir /path/to/blend/files \
    --num-frames 10 \
    --output-dir ../assets/datasets
```

#### 点云后处理

```bash
# 基础后处理（7列：xyz + rgb + label）
python wdy_code/post_process.py \
    --input-dir ../assets/datasets \
    --output-dir ../assets/pointnext_dataset

# 富特征后处理（12列：+ 法向量 + 曲率 + 深度突变）
python wdy_code/featured_post_process.py \
    --input-dir ../assets/datasets \
    --output-dir ../assets/datasets_npy
```

### 3. 点云分割推理

```bash
python wdy_code/infer_range.py \
    --checkpoint log_range/xxx/checkpoint_best.pth \
    --input ../assets/datasets_npy/xxx/frame_0000.npy \
    --export_ply
```

### 4. 真实策略评估

```bash
cd wdy_test
python eval_robomimic_real.py \
    --agent /path/to/model.pth \
    --num_rollouts 5 \
    --horizon 200 \
    --robot_ip 192.168.1.3
```

## 📊 数据格式

### 遥操作数据 (HDF5)

```
data/
├── demo_0/
│   ├── actions          # 动作序列 (N, 7)
│   ├── obs/
│   │   ├── agentview_rgb           # RealSense RGB (N, 128, 128, 3)
│   │   ├── hand_front_camera_rgb   # MechMind RGB (N, 128, 128, 3)
│   │   ├── robot_joint_positions   # 关节位置 (N, 6)
│   │   ├── ee_poses               # 末端位姿 (N, 7)
│   │   └── forces_torques          # 力/扭矩 (N, 6)
│   ├── next_obs/        # 下一帧观测
│   ├── dones            # 终止标志 (N,)
│   └── rewards          # 奖励 (N,)
```

### 点云数据 (NPY)

**富特征格式（12列）**:

| 列  | 内容                | 说明       |
| --- | ------------------- | ---------- |
| 0-2 | x, y, z             | 三维坐标   |
| 3-5 | r, g, b             | RGB颜色    |
| 6-8 | nx, ny, nz          | 表面法向量 |
| 9   | curvature           | 表面曲率   |
| 10  | depth_discontinuity | 深度突变   |
| 11  | label               | 语义标签   |

**标签定义**:

| 值 | 含义              |
| -- | ----------------- |
| 0  | 背景 (background) |
| 1  | 轴 (peg)          |
| 2  | 孔 (hole)         |

## 🔌 设备连接配置

### 串口设备

| 设备 | 默认端口 | 波特率 |
|------|----------|--------|
| uarm 主臂 | `/dev/ttyUSB0` | 115200 |

### 网络配置

| 设备 | 默认 IP | 端口 |
|------|---------|------|
| UR10 | `192.168.1.3` | - |
| CR5 (LAN1) | `192.168.5.1` | 29999/30003/30004 |
| ATI 力传感器 | `192.168.1.2` | 49152 |

## ⚠️ 常见问题

### 串口权限问题

```bash
sudo chmod 777 /dev/ttyUSB0
```

### MechMind 库链接错误

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/liblz4.so.1
```

### 模块导入错误

如果运行时报错找不到 `urx`、`dobot_api` 或 `uarm` 模块，确保已正确安装依赖并添加了 PYTHONPATH：

```bash
# 检查 PYTHONPATH
echo $PYTHONPATH

# 临时添加（按需调整路径）
export PYTHONPATH=$PYTHONPATH:/path/to/imitation_robot/python_urx:/path/to/imitation_robot/TCP_IP_Python_V3
```

### CR5 连接失败

确保：
1. 电脑 IP 与 CR5 在同一网段（如 `192.168.5.X`）
2. 已在 DobotStudio Pro 中切换至 TCP/IP 模式
3. 控制器版本为 3.5.5.0 及以上

## 📝 注意事项

1. **安全第一**: 使用遥操作前请确保机器人工作空间安全
2. **数据清理**: 上传 GitHub 前请清理敏感信息和大文件
3. **依赖版本**: 推荐使用 `isaaclab4.5` conda 环境
4. **实时性**: MechMind 相机使用独立进程避免 GIL 争抢
5. **PYTHONPATH**: 确保所有自定义库目录都已添加到 PYTHONPATH

## 📄 许可证

本项目仅供研究使用。