#!/usr/bin/env python3
"""
Evaluate Robomimic (DP/BC) policy on real UR10 robot.

Usage:
  python wdy_test/eval_robomimic_real.py \
      --agent /path/to/model.pth \
      --n_rollouts 20 \
      --horizon 200 \
      --seed 0 \
      --robot_ip 192.168.1.100 \
      --ati_ip 192.168.1.2 \
      --camera_width 128 --camera_height 128

观测模态:
  - D415 RGB (agentview_rgb)
  - MechMind RGB (hand_front_camera_rgb)
  - ATI 三维力 (Fx, Fy, Fz)
  - 机器人末端位姿 (x, y, z, rx, ry, rz)

输出 action:
  - 末端位姿增量 (dx, dy, dz, drx, dry, drz)
  - 夹爪动作 (gripper)
"""

import sys
import os
import time
import argparse
import random
import threading
import subprocess
import multiprocessing as mp
from collections import deque
import numpy as np
import cv2
import torch

# 设置 multiprocessing 启动方式为 spawn（避免 fork + 线程死锁）
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

# 添加项目根目录到路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, WORKSPACE_ROOT)

# Realsense
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None
    print("[Warning] pyrealsense2 not found, D415 camera will be disabled")

# MechMind
Camera = None
try:
    from mecheye.shared import *
    from mecheye.area_scan_3d_camera import *
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    print("[MechMind] SDK loaded successfully")
except ImportError as e:
    print(f"[Warning] MechMind SDK import failed: {e}")
    print("[Warning] MechMind camera will be disabled")
except Exception as e:
    print(f"[Warning] MechMind SDK init failed: {e}")
    print("[Warning] MechMind camera will be disabled")

# ATI Force Sensor
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "python_urx", "pyNetFT"))
from pynetft import NetFT

# UR10 Control
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "python_urx"))
import python_urx.urx as urx
from python_urx.urx.robotiq_two_finger_gripper import Robotiq_Two_Finger_Gripper

# Robomimic
try:
    from robomimic.algo import algo_factory
    from robomimic.config import Config, config_factory
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.torch_utils as TorchUtils
except ImportError:
    print("[Error] robomimic not found. Install with: pip install robomimic")
    sys.exit(1)


class D415Camera:
    """Intel RealSense D415 RGB 相机 - 后台线程采集"""
    def __init__(self, width=128, height=128, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self._latest_img = np.zeros((height, width, 3), dtype=np.uint8)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def init(self):
        if rs is None:
            print("[D415] pyrealsense2 not available")
            return False
        try:
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.pipeline.start(config)

            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

            print("[D415] Camera initialized with background thread")
            return True
        except Exception as e:
            print(f"[D415] Init failed: {e}")
            self.pipeline = None
            return False

    def _capture_loop(self):
        """后台采集循环 - 持续读取最新帧"""
        while self._running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=100)
                color_frame = frames.get_color_frame()
                if color_frame:
                    img = np.asanyarray(color_frame.get_data())
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (self.width, self.height))
                    with self._lock:
                        self._latest_img = img
            except Exception:
                pass
            time.sleep(0.005)

    def get_rgb(self):
        """非阻塞获取最新图像"""
        with self._lock:
            return self._latest_img.copy()

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.pipeline:
            self.pipeline.stop()


class MechMindCamera:
    """MechMind 3D 相机 - 独立进程采集，彻底避免 GIL 争抢"""
    def __init__(self, width=128, height=128):
        self.width = width
        self.height = height
        self._running = None
        self._img_flat = None
        self._process = None
        self._latest_img = np.zeros((height, width, 3), dtype=np.uint8)

    def init(self):
        try:
            from mecheye.area_scan_3d_camera import Camera
            from mecheye.area_scan_3d_camera_utils import find_and_connect
        except ImportError:
            print("[MechMind] SDK not available")
            return False

        try:
            self._running = mp.Event()
            self._img_flat = mp.Array('B', self.width * self.height * 3)
            self._running.set()

            self._process = mp.Process(
                target=_mechmind_capture_process,
                args=(self._running, self._img_flat, self.width, self.height),
                daemon=True,
            )
            self._process.start()
            print("[MechMind] Camera initialized in separate process")
            return True
        except Exception as e:
            print(f"[MechMind] Init failed: {e}")
            return False

    def get_rgb(self):
        if self._img_flat is None:
            return self._latest_img.copy()
        with self._img_flat.get_lock():
            arr = np.frombuffer(self._img_flat.get_obj(), dtype=np.uint8)
        return arr.reshape((self.height, self.width, 3)).copy()

    def close(self):
        if self._running is not None:
            self._running.clear()
        if self._process is not None:
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.terminate()


def _mechmind_capture_process(running, img_flat, width, height):
    """MechMind 相机独立进程入口（模块级函数，确保 spawn 兼容）"""
    try:
        from mecheye.area_scan_3d_camera import Camera, Frame2D
    except ImportError:
        return

    camera = Camera()
    camera_infos = Camera.discover_cameras()
    if len(camera_infos) == 0:
        print("[MechMindProcess] No cameras found")
        return
    if not camera.connect(camera_infos[0]).is_ok():
        print("[MechMindProcess] Failed to connect to camera")
        return

    while running.is_set():
        try:
            frame_2d = Frame2D()
            if camera.capture_2d(frame_2d):
                img = frame_2d.get_color_image().data()
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (width, height))
                with img_flat.get_lock():
                    img_flat[:] = img.flatten()
        except Exception:
            pass
        time.sleep(0.03)


class ATISensor:
    """ATI 力/扭矩传感器 - 后台线程采集"""
    def __init__(self, host="192.168.1.2", port=49152):
        self.host = host
        self.port = port
        self.sensor = None
        self._latest_force = np.zeros(3, dtype=np.float32)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def init(self):
        try:
            self.sensor = NetFT(
                host=self.host,
                port=self.port,
                count_per_force=1000000,
                count_per_torque=1000000,
            )
            self.sensor.connect()
            self.sensor.bias()

            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

            print("[ATI] Sensor initialized with background thread")
            return True
        except Exception as e:
            print(f"[ATI] Init failed: {e}")
            self.sensor = None
            return False

    def _capture_loop(self):
        """后台采集循环"""
        while self._running:
            try:
                if self.sensor is not None:
                    resp = self.sensor.get_converted_data()
                    force = np.array(resp.FTData[:3], dtype=np.float32)
                    with self._lock:
                        self._latest_force = force
            except Exception:
                pass
            time.sleep(0.005)

    def get_force(self):
        """非阻塞获取最新力数据"""
        with self._lock:
            return self._latest_force.copy()

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.sensor:
            self.sensor.disconnect()


class UR10Robot:
    """UR10 机器人控制器 - 位姿后台缓存 + 控制命令主线程同步执行"""
    def __init__(self, robot_ip, init_pose=None):
        self.robot_ip = robot_ip
        self.robot = None
        self.gripper = None
        self.init_pose = init_pose or np.array([0.70385, -0.08120, 0.29972, 2.204, -2.213, -0.019])
        self.init_joints = np.deg2rad(np.array([6.61, -100.65, -115.31, -55.23, 89.87, -352.91]))

        # --- 位姿缓存 (后台只读线程) ---
        self._cached_pose = np.zeros(7, dtype=np.float32)
        self._pose_lock = threading.Lock()
        self._pose_thread = None
        self._running = False

        # --- 夹爪异步 ---
        self._last_gripper_action = None
        self._gripper_cmd = None
        self._gripper_lock = threading.Lock()
        self._gripper_thread = None

    def init(self):
        try:
            print(f"[UR10] Connecting to {self.robot_ip}...")
            self.robot = urx.Robot(self.robot_ip, use_rt=True, urFirm=3.1)
            time.sleep(3)

            self.gripper = Robotiq_Two_Finger_Gripper(self.robot, speed=200)
            self.gripper.open_gripper()

            print("[UR10] Moving to home pose...")
            self.robot.movej(self.init_joints, acc=0.2, vel=0.1, wait=True)

            initial_pose = self._pose_to_7dof(self.robot.getl())
            with self._pose_lock:
                self._cached_pose = initial_pose

            self._running = True
            self._pose_thread = threading.Thread(target=self._pose_worker, daemon=True)
            self._pose_thread.start()
            self._start_gripper_thread()

            print("[UR10] Robot initialized (pose cache bg thread, control synced)")
            return True
        except Exception as e:
            print(f"[UR10] Init failed: {e}")
            return False

    def _pose_worker(self):
        """后台位姿缓存线程 (20Hz)"""
        while self._running:
            try:
                pose_6d = self.robot.getl()
                new_pose = self._pose_to_7dof(pose_6d)
                with self._pose_lock:
                    self._cached_pose = new_pose
            except Exception:
                pass
            time.sleep(0.05)

    def _pose_to_7dof(self, pose_6d):
        pos = np.array(pose_6d[:3], dtype=np.float32)
        rx, ry, rz = pose_6d[3], pose_6d[4], pose_6d[5]
        angle = np.sqrt(rx*rx + ry*ry + rz*rz)
        if angle < 1e-6:
            quat = np.array([0, 0, 0, 1], dtype=np.float32)
        else:
            axis = np.array([rx, ry, rz], dtype=np.float32) / angle
            half_angle = angle / 2.0
            sin_half = np.sin(half_angle)
            quat = np.array([
                axis[0] * sin_half,
                axis[1] * sin_half,
                axis[2] * sin_half,
                np.cos(half_angle)
            ], dtype=np.float32)
        return np.concatenate([pos, quat])

    def get_pose(self):
        """从缓存获取末端位姿 [x,y,z,qx,qy,qz,qw] (非阻塞)"""
        with self._pose_lock:
            return self._cached_pose.copy()

    def get_joints(self):
        return np.array(self.robot.getj(), dtype=np.float32)

    def move_relative(self, delta_pose, gripper_action=None):
        """
        相对移动 (主线程同步执行)
        delta_pose: [dx, dy, dz, drx, dry, drz]
        gripper_action: 0→open, 1→close
        """
        speed = [v * 50.0 for v in delta_pose]

        max_lin_vel = 0.1
        max_rot_vel = 0.1
        lin_vel = np.sqrt(speed[0]**2 + speed[1]**2 + speed[2]**2)
        if lin_vel > max_lin_vel:
            scale = max_lin_vel / lin_vel
            speed[0] *= scale; speed[1] *= scale; speed[2] *= scale
        rot_vel = np.sqrt(speed[3]**2 + speed[4]**2 + speed[5]**2)
        if rot_vel > max_rot_vel:
            scale = max_rot_vel / rot_vel
            speed[3] *= scale; speed[4] *= scale; speed[5] *= scale

        # 主线程同步执行：直接发 speedl，等 TCP 发完再继续
        try:
            self.robot.speedl(speed, acc=0.1, min_time=0.02)
        except Exception as e:
            print(f"[UR10] speedl failed: {e}")

        if gripper_action is not None and gripper_action != self._last_gripper_action:
            # self._send_gripper_async(gripper_action)
            self._last_gripper_action = gripper_action

        return True

    def _send_gripper_async(self, action):
        with self._gripper_lock:
            self._gripper_cmd = action

    def _gripper_worker(self):
        last_cmd = None
        while self._running:
            cmd = None
            with self._gripper_lock:
                if self._gripper_cmd is not None:
                    cmd = self._gripper_cmd
                    self._gripper_cmd = None
            if cmd is not None and cmd != last_cmd:
                last_cmd = cmd
                try:
                    if cmd == 1:
                        self.gripper.close_gripper()
                    else:
                        self.gripper.open_gripper()
                except Exception as e:
                    print(f"[UR10] Gripper command failed: {e}")
            time.sleep(0.02)

    def _start_gripper_thread(self):
        self._gripper_thread = threading.Thread(target=self._gripper_worker, daemon=True)
        self._gripper_thread.start()

    def open_gripper(self):
        self.gripper.open_gripper()

    def close_gripper(self):
        self.gripper.close_gripper()

    def close(self):
        self._running = False
        if self._pose_thread:
            self._pose_thread.join(timeout=1.0)
        if self.robot:
            self.robot.close()


class RealUR10Env:
    """真实 UR10 环境包装，提供类似 Gym 的接口"""
    def __init__(self, args):
        self.args = args
        self.camera_d415 = None
        self.camera_mechmind = None
        self.ati_sensor = None
        self.robot = UR10Robot(robot_ip=args.robot_ip)

        self.step_count = 0
        
        if not args.disable_d415:
            self.camera_d415 = D415Camera(width=args.camera_width, height=args.camera_height)
        if not args.disable_mechmind:
            self.camera_mechmind = MechMindCamera(width=args.camera_width, height=args.camera_height)
        if not args.disable_ati:
            self.ati_sensor = ATISensor(host=args.ati_ip)
        
    def init(self):
        success = True
        if self.camera_d415:
            success &= self.camera_d415.init()
        if self.camera_mechmind:
            success &= self.camera_mechmind.init()
        if self.ati_sensor:
            success &= self.ati_sensor.init()
        success &= self.robot.init()
        
        if not success:
            print("[Env] Some sensors failed to initialize")
            return False

        print("[Env] All sensors initialized")
        return True

    def reset(self):
        """重置环境"""
        print("[Env] Resetting...")
        self.robot.robot.movej(self.robot.init_joints, acc=0.2, vel=0.1, wait=True)

        # 给机器人末端添加随机位置扰动 (±0.005m)，不扰动旋转
        # 直接读取原始 6DoF 位姿用于 movel（get_pose() 返回 7DoF 四元数，不适合 movel）
        home_pose_6d = np.array(self.robot.robot.getl(), dtype=np.float32)
        pos_noise = np.random.uniform(-0.005, 0.005, size=3)
        perturbed_pose = home_pose_6d.copy()
        perturbed_pose[:3] += pos_noise
        self.robot.robot.movel(perturbed_pose.tolist(), acc=0.1, vel=0.05, wait=True)

        self.robot.close_gripper()
        self.robot._last_gripper_action = None
        time.sleep(0.3)

        self.step_count = 0
        obs = self._get_observation()
        return obs

    def step(self, action):
        """
        执行一步动作 (主线程同步执行 speedl)
        action: [dx, dy, dz, drx, dry, drz, gripper]
        夹爪：大于0.5关闭，小于0.5打开
        """
        delta_pose = action[:6]
        gripper_action = (1 if action[6] > 0.5 else 0) if len(action) > 6 else None

        # 主线程同步：直接发 speedl，等 TCP 发完再继续
        self.robot.move_relative(delta_pose, gripper_action)

        # 观测全部来自后台缓存，零阻塞
        obs = self._get_observation()
        self.step_count += 1

        reward = 0.0
        terminated = False
        truncated = self.step_count >= self.args.horizon
        info = {"step": self.step_count}

        return obs, reward, terminated, truncated, info

    def _get_observation(self):
        """获取当前观测 (全部来自后台缓存，非阻塞)"""
        if self.camera_d415:
            agentview_rgb = self.camera_d415.get_rgb()
        else:
            agentview_rgb = np.zeros((self.args.camera_height, self.args.camera_width, 3), dtype=np.uint8)

        if self.camera_mechmind:
            hand_rgb = self.camera_mechmind.get_rgb()
        else:
            hand_rgb = np.zeros((self.args.camera_height, self.args.camera_width, 3), dtype=np.uint8)

        if self.ati_sensor:
            force = self.ati_sensor.get_force()
        else:
            force = np.zeros(3, dtype=np.float32)

        pose = self.robot.get_pose()

        obs = {
            "agentview_rgb": agentview_rgb,
            "hand_front_camera_rgb": hand_rgb,
            "contact_forces": force,
            "ee_poses": pose,
        }
        return obs

    def close(self):
        if self.camera_d415:
            self.camera_d415.close()
        if self.camera_mechmind:
            self.camera_mechmind.close()
        if self.ati_sensor:
            self.ati_sensor.close()
        self.robot.close()


def set_global_seed(seed):
    """设置所有库的随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_obs_for_robomimic(obs, policy=None):
    """
    将观测转换为 robomimic 策略需要的格式
    关键：保持 numpy 格式，图像转为 HWC 格式
    robomimic 策略内部会自动处理 numpy -> torch 转换
    """
    from copy import deepcopy
    
    # 深拷贝避免修改原始观测
    obs_prepared = deepcopy(obs)
    
    # 获取策略期望的观测键
    expected_keys = None
    if policy is not None and hasattr(policy, 'policy') and hasattr(policy.policy, 'global_config'):
        config = policy.policy.global_config
        if hasattr(config, 'all_obs_keys'):
            expected_keys = config.all_obs_keys
            print(f"[Debug] Expected obs keys: {expected_keys}")
    
    for k, v in list(obs_prepared.items()):
        arr = v if isinstance(v, np.ndarray) else np.asarray(v)
        
        if k in ["agentview_rgb", "hand_front_camera_rgb"]:
            # 检查是否是 CHW 格式 (Channel=3 且在前面)
            # Case 1: (3, H, W) -> 转置为 (H, W, 3)
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[1] > 3 and arr.shape[2] > 3:
                arr = np.transpose(arr, (1, 2, 0))
            
            # Case 2: (1, 3, H, W) -> 去掉 batch 维并转置
            elif arr.ndim == 4 and arr.shape[1] == 3:
                squeezed = arr.squeeze(0)
                arr = np.transpose(squeezed, (1, 2, 0))
            
            # 确保是 uint8 类型（图像）
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            obs_prepared[k] = arr
        elif k in ["ee_poses", "contact_forces"]:
            # 低维状态保持 float32
            obs_prepared[k] = arr.astype(np.float32)
    
    # 只保留策略期望的键
    if expected_keys is not None:
        obs_prepared = {k: obs_prepared[k] for k in expected_keys if k in obs_prepared}
    
    return obs_prepared


def stack_obs_history(obs_history, obs_keys, obs_horizon):
    """
    将最近的观测按时间维堆叠，生成 diffusion policy 需要的历史输入。

    输出中每个键的形状为 [T, ...]，其中 T = obs_horizon。
    """
    if obs_horizon <= 1:
        return prepare_obs_for_robomimic(obs_history[-1])

    history = list(obs_history)
    if len(history) == 0:
        raise ValueError("obs_history is empty")

    if len(history) < obs_horizon:
        pad_count = obs_horizon - len(history)
        history = [history[0]] * pad_count + history

    stacked_obs = {}
    for key in obs_keys:
        frames = []
        for frame in history[-obs_horizon:]:
            if key not in frame:
                continue
            value = frame[key]
            value = value if isinstance(value, np.ndarray) else np.asarray(value)
            frames.append(value)

        if len(frames) == 0:
            continue

        stacked_obs[key] = np.stack(frames, axis=0)

    return prepare_obs_for_robomimic(stacked_obs)


def inspect_policy_obs_config(policy):
    """
    检查策略期望的观测配置
    返回期望的观测键和维度信息
    """
    try:
        if hasattr(policy, 'algo_config') and hasattr(policy.algo_config, 'observation'):
            obs_config = policy.algo_config.observation
            print(f"[Policy] Observation config found:")
            if hasattr(obs_config, 'modalities'):
                print(f"  Modalities: {obs_config.modalities}")
            if hasattr(obs_config, 'encoder'):
                print(f"  Encoder: {obs_config.encoder}")
        
        if hasattr(policy, 'policy') and hasattr(policy.policy, 'nets'):
            nets = policy.policy.nets
            print(f"[Policy] Network keys: {nets.keys()}")
            
    except Exception as e:
        print(f"[Policy] Could not inspect config: {e}")


def run_rollout(policy, env, horizon, episode_idx=0):
    """执行一次 rollout，记录末端位置到 wdy_test/temp/"""
    policy.start_episode()
    obs = env.reset()

    # 记录末端位置 x,y,z
    trajectory_xyz = [obs.get("ee_poses", np.zeros(6))[:3].copy()]

    obs_horizon = 1
    if hasattr(policy, 'policy') and hasattr(policy.policy, 'algo_config'):
        algo_cfg = policy.policy.algo_config
        if hasattr(algo_cfg, 'horizon') and hasattr(algo_cfg.horizon, 'observation_horizon'):
            obs_horizon = int(algo_cfg.horizon.observation_horizon)

    obs_keys = None
    if hasattr(policy, 'policy') and hasattr(policy.policy, 'global_config'):
        config = policy.policy.global_config
        if hasattr(config, 'all_obs_keys'):
            obs_keys = list(config.all_obs_keys)

    obs_history = deque(maxlen=obs_horizon)
    obs_history.append(obs)
    
    # 打印策略的关键配置
    if hasattr(policy, 'policy'):
        pol = policy.policy
        print(f"[Policy] Type: {type(pol).__name__}")
        
        if hasattr(pol, 'obs_shapes'):
            print(f"[Policy] obs_shapes: {pol.obs_shapes}")
        if hasattr(pol, 'ac_dim'):
            print(f"[Policy] ac_dim: {pol.ac_dim}")
            
        if hasattr(pol, 'algo_config'):
            algo_cfg = pol.algo_config
            if hasattr(algo_cfg, 'horizon'):
                print(f"[Policy] obs_horizon: {algo_cfg.horizon.observation_horizon}")
                print(f"[Policy] action_horizon: {algo_cfg.horizon.action_horizon}")
                print(f"[Policy] prediction_horizon: {algo_cfg.horizon.prediction_horizon}")
                    
        if hasattr(pol, 'global_config'):
            config = pol.global_config
            if hasattr(config, 'all_obs_keys'):
                print(f"[Policy] all_obs_keys: {config.all_obs_keys}")
            if hasattr(config, 'observation'):
                print(f"[Policy] observation config exists")
    
    first_step = True
    for i in range(horizon):
        # 准备观测历史，满足 diffusion policy 的 observation horizon
        if obs_keys is None:
            obs_keys = list(obs.keys())
        obs_prepared = stack_obs_history(obs_history, obs_keys=obs_keys, obs_horizon=obs_horizon)
        
        # 打印第一次的观测维度信息用于调试
        if first_step:
            print(f"\n[Debug] Observation shapes:")
            total_dim = 0
            for k, v in obs_prepared.items():
                dim = np.prod(v.shape) if v.ndim > 0 else 0
                total_dim += dim
                print(f"  {k}: {v.shape}, dim={dim}")
            print(f"  Total: {total_dim}")
            first_step = False
        
        # 调用策略（与 evaluate_robomimic_0.5.py 一致，使用 ob= 参数）
        actions_pred = policy(ob=obs_prepared)
        
        # 处理动作输出
        if torch.is_tensor(actions_pred):
            actions_pred_np = actions_pred.detach().cpu().numpy()
        else:
            actions_pred_np = np.asarray(actions_pred, dtype=np.float32)
        actions_pred_np = np.squeeze(actions_pred_np)
        
        if actions_pred_np.ndim != 1:
            actions_pred_np = actions_pred_np.reshape(-1)

        print(f"[Debug] Actions: {actions_pred_np}")

        obs, reward, terminated, truncated, info = env.step(actions_pred_np)
        trajectory_xyz.append(obs.get("ee_poses", np.zeros(6))[:3].copy())
        obs_history.append(obs)

        if terminated or truncated:
            break

    # ——— 保存轨迹到 wdy_test/temp/ ———
    temp_dir = os.path.join(CURRENT_DIR, "temp/robomimic/0.1mm_epoch_6000")
    os.makedirs(temp_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(temp_dir, f"dp_poses_{timestamp}_ep{episode_idx:03d}.npz")
    np.savez(save_path,
             episode_idx=episode_idx,
             xyz=np.array(trajectory_xyz, dtype=np.float32),
             success=terminated)
    print(f"[Save] Trajectory saved to {save_path}")

    if terminated:
        return True
    elif truncated:
        return False
    
    return False


def main(args):
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    
    set_global_seed(args.seed)
    
    print(f"Loading policy from {args.agent}")
    policy, ckpt_info = FileUtils.policy_from_checkpoint(ckpt_path=args.agent, device=device, verbose=True)
    
    # 检查策略配置
    if hasattr(policy, 'algo_config'):
        algo_config = policy.algo_config
        print(f"\n[Policy] Algorithm: {algo_config.algo_name if hasattr(algo_config, 'algo_name') else 'unknown'}")
        if hasattr(algo_config, 'observation'):
            obs_config = algo_config.observation
            print(f"[Policy] Observation config:")
            if hasattr(obs_config, 'modalities'):
                print(f"  Modalities: {obs_config.modalities}")
            if hasattr(obs_config, 'obs_randomization') or hasattr(obs_config, 'encoder'):
                print(f"  Has encoder config")
        
        if hasattr(algo_config, 'train') and hasattr(algo_config.train, 'seq_length'):
            print(f"[Policy] Sequence length: {algo_config.train.seq_length}")
    
    # 尝试获取观测维度信息
    if hasattr(policy, 'policy') and hasattr(policy.policy, 'nets'):
        nets = policy.policy.nets
        if 'policy' in nets:
            policy_net = nets['policy']
            if hasattr(policy_net, 'cond_encoder'):
                print(f"[Policy] Found cond_encoder")
            if hasattr(policy_net, 'global_cond_input'):
                print(f"[Policy] Found global_cond_input")
    
    print()
    
    env = RealUR10Env(args)
    if not env.init():
        print("Failed to initialize environment")
        return
    
    results = []
    for ep in range(args.num_rollouts):
        print(f"\n{'='*50}")
        print(f"Trial {ep + 1}/{args.num_rollouts}")
        print(f"{'='*50}")
        
        success = run_rollout(policy, env, args.horizon, episode_idx=ep)
        results.append(success)
        print(f"Trial {ep}: {'SUCCESS' if success else 'FAILED'}")
    
    env.reset()
    success_count = results.count(True)
    success_rate = success_count / len(results)
    
    summary = f"\n{'='*50}\n"
    summary += f"Successful trials: {success_count}, out of {len(results)} trials\n"
    summary += f"Success rate: {success_rate}\n"
    summary += f"Trial Results: {results}\n"
    summary += f"{'='*50}\n"
    
    print(summary)
    
    result_file = os.path.join(os.path.dirname(args.agent), f"real_result_{os.path.basename(args.agent).split('.')[0]}.txt")
    with open(result_file, "w") as f:
        f.write(summary)
    
    env.close()
    print(f"Evaluation complete. Results saved to {result_file}")

def set_local_ip(interface="eno1", ip="192.168.1.10", netmask="24"):
    """设置本机网口IP地址"""
    try:
        # 先检查当前IP
        cmd_check = f"ip addr show {interface} | grep 'inet '"
        result = subprocess.run(cmd_check, shell=True, capture_output=True, text=True)
        
        # 如果已经有正确的IP，直接返回
        if ip in result.stdout:
            print(f"本机IP已是 {ip}")
            return True
        
        # 清除旧IP并设置新IP
        cmd = f"sudo ip addr flush dev {interface} && sudo ip addr add {ip}/{netmask} dev {interface}"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            print(f"设置IP失败: {result.stderr}")
            return False
        print(f"本机IP已设置为 {ip}")
        return True
    except Exception as e:
        print(f"设置IP异常: {e}")
        return False
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, required=True, help="Path to robomimic checkpoint (.pth)")
    parser.add_argument("--num_rollouts", type=int, default=5, help="Number of rollouts")
    parser.add_argument("--horizon", type=int, default=200, help="Max steps per rollout")
    parser.add_argument("--seed", type=int, default=101)
    
    parser.add_argument("--robot_ip", type=str, default="192.168.1.3", help="UR10 robot IP")
    parser.add_argument("--ati_ip", type=str, default="192.168.1.2", help="ATI sensor IP")
    parser.add_argument("--camera_width", type=int, default=128)
    parser.add_argument("--camera_height", type=int, default=128)
    parser.add_argument("--disable_d415", action="store_true", help="Disable D415 camera")
    parser.add_argument("--disable_mechmind", action="store_true", help="Disable MechMind camera")
    parser.add_argument("--disable_ati", action="store_true", help="Disable ATI sensor")
    
    args = parser.parse_args()

    set_local_ip()
    main(args)
