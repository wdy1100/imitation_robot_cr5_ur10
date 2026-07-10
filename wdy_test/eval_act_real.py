#!/usr/bin/env python3
"""
Evaluate ACT policy on real UR10 robot.

Usage:
  python wdy_test/eval_act_real.py \
      --ckpt_dir /path/to/checkpoint \
      --policy_class ACT \
      --n_rollouts 20 \
      --horizon 200 \
      --seed 0 \
      --robot_ip 192.168.1.100 \
      --ati_ip 192.168.1.2 \
      --camera_width 128 --camera_height 128 \
      --temporal_agg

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
import pickle
from copy import deepcopy
import threading
import multiprocessing as mp
import subprocess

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
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "InduMan", "algos", "act_my"))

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

from InduMan.algos.act_my.policy import ACTPolicy, CNNMLPPolicy
from InduMan.algos.act_my.imitate_episodes_sim2real import make_policy
import InduMan.algos.act_my.constants as constants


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
            
            # 启动后台采集线程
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
        """后台采集循环"""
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
            time.sleep(0.005)  # 200Hz 尝试频率
    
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
            
            # 启动后台采集线程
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
            time.sleep(0.005)  # 200Hz 尝试频率
    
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

        # --- 位姿缓存 (后台只读线程, 7DoF: x,y,z,qx,qy,qz,qw) ---
        self._cached_pose = np.zeros(7, dtype=np.float32)
        self._pose_lock = threading.Lock()
        self._pose_thread = None
        self._running = False

        # --- 夹爪异步 (持久线程 + 内部状态追踪) ---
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

            initial_pose = self._rotvec_to_quat(np.array(self.robot.getl(), dtype=np.float32))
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
                pose_6d = np.array(self.robot.getl(), dtype=np.float32)
                pose_7d = self._rotvec_to_quat(pose_6d)
                with self._pose_lock:
                    self._cached_pose = pose_7d
            except Exception:
                pass
            time.sleep(0.05)

    def _rotvec_to_quat(self, pose_6d):
        """[x,y,z,rx,ry,rz] → [x,y,z,qx,qy,qz,qw]"""
        pos = pose_6d[:3]
        rx, ry, rz = pose_6d[3], pose_6d[4], pose_6d[5]
        angle = np.sqrt(rx*rx + ry*ry + rz*rz)
        if angle < 1e-6:
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            axis = np.array([rx, ry, rz], dtype=np.float32) / angle
            half = angle / 2.0
            s = np.sin(half)
            quat = np.array([axis[0]*s, axis[1]*s, axis[2]*s, np.cos(half)], dtype=np.float32)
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
        gripper_action:            t0 = time.time()
 0→open, 1→close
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
                # 直接读取原始 6DoF 位姿用于 movel（get_pose() 返回 7DoF 四元数，不适合 movel）
        home_pose_6d = np.array(self.robot.robot.getl(), dtype=np.float32)
        pos_noise = np.random.uniform(-0.005, 0.005, size=3)
        perturbed_pose = home_pose_6d.copy()
        perturbed_pose[:3] += pos_noise
        self.robot.robot.movel(perturbed_pose.tolist(), acc=0.1, vel=0.05, wait=True)
        
        self.robot.close_gripper()
        self.robot._last_gripper_action = None
        time.sleep(0.5)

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
        done = self.step_count >= self.args.horizon
        info = {"step": self.step_count}

        return obs, reward, done, info
    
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_image_tensor_from_obs(obs, camera_names, device):
    """从观测构建图像张量 (1, num_cams, C, H, W)"""
    cams = []
    for cam in camera_names:
        if cam not in obs:
            raise KeyError(f"Camera '{cam}' not found in obs keys: {list(obs.keys())}")
        
        img = np.asarray(obs[cam])
        if img.ndim == 2:
            hwc = np.stack([img, img, img], axis=2)
        elif img.ndim == 3 and img.shape[2] == 3:
            hwc = img
        else:
            raise RuntimeError(f"Unsupported image shape {img.shape}")
        
        chw = np.transpose(hwc, (2, 0, 1))
        cams.append(chw)
    
    arr = np.stack(cams, axis=0)
    arr = arr.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).to(device)
    return tensor


def build_low_dim_tensor_from_obs(obs, stats, device):
    """构建低维状态张量 (ee_poses + contact_forces)"""
    ee_poses = np.asarray(obs["ee_poses"], dtype=np.float32).reshape(-1)
    contact_forces = np.asarray(obs["contact_forces"], dtype=np.float32).reshape(-1)
    
    ee_poses = (ee_poses - stats["qpos_mean"][:len(ee_poses)]) / stats["qpos_std"][:len(ee_poses)]
    contact_forces = (contact_forces - stats["contact_mean"][:len(contact_forces)]) / stats["contact_std"][:len(contact_forces)]
    
    low_dim = np.concatenate([ee_poses, contact_forces], axis=0).astype(np.float32)
    return torch.from_numpy(low_dim).to(device).unsqueeze(0)


def run_rollout(policy, env, horizon, camera_names, stats, device, episode_idx, args=None):
    """执行一次 rollout"""
    obs = env.reset()
        
        # 记录末端位置 x,y,z
    trajectory_xyz = [obs.get("ee_poses", np.zeros(6))[:3].copy()]

    query_frequency = args.chunk_size
    if args.temporal_agg:
        query_frequency = 1
        num_queries = args.chunk_size
        all_time_actions = torch.zeros([horizon, horizon + num_queries, 10]).to(device)
    
    total_reward = 0.0
    success = False
    
    step_times = []
    with torch.inference_mode():
        for t in range(horizon):
            
            # 1. 构建观测张量
            qpos = build_low_dim_tensor_from_obs(obs, stats, device)
            curr_image = build_image_tensor_from_obs(obs, camera_names, device)
            
            # 2. 策略推理
            if args.policy_class == "ACT":
                if t % query_frequency == 0:
                    all_actions = policy(qpos, curr_image)
                
                if args.temporal_agg:
                    all_time_actions[[t], t:t + num_queries] = all_actions
                    actions_for_curr_step = all_time_actions[:, t]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    
                    if len(actions_for_curr_step) == 0:
                        continue
                    
                    k = 0.01
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights).to(device).unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                else:
                    raw_action = all_actions[:, t % query_frequency]
            else:
                raw_action = policy(qpos, curr_image)
            
            # 3. 后处理
            raw_action = raw_action.squeeze(0).cpu().numpy()
            action = raw_action * stats["action_std"] + stats["action_mean"]
            
            # 4. 执行动作
            print(f"[Env] Action: {action}")
            obs, reward, done, info = env.step(action)
            trajectory_xyz.append(obs.get("ee_poses", np.zeros(6))[:3].copy())

            total_reward += float(reward)

            
            if done:
                break
        
        # ——— 保存轨迹到 wdy_test/temp/ ———
    temp_dir = os.path.join(CURRENT_DIR, "temp/act/0.1_epoch_2000")
    os.makedirs(temp_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(temp_dir, f"dp_poses_{timestamp}_ep{episode_idx:03d}.npz")
    np.savez(save_path,
             episode_idx=episode_idx,
             xyz=np.array(trajectory_xyz, dtype=np.float32),
             success=done)
    
    print(f"[Save] Trajectory saved to {save_path}")
    print(f"[Timing] Average step time: {np.mean(step_times)*1000:.1f}ms")
    return success, total_reward, env.step_count


def main(args):
    ckpt_dir = args.ckpt_dir
    ckpt_name = args.ckpt_name
    policy_class = args.policy_class
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    set_global_seed(args.seed)
    
    policy_config = {
        "lr": args.lr,
        "num_queries": args.chunk_size,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "lr_backbone": constants.lr_backbone,
        "backbone": constants.backbone,
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
        "camera_names": constants.SIM_TASK_CONFIGS["sim_one_peg_in_hole"]["camera_names"],
    }
    
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    print(f"Loading policy from {ckpt_path}")
    policy = make_policy(policy_class, policy_config)
    loading_status = policy.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"Loading status: {loading_status}")
    policy.to(device)
    policy.eval()
    
    stats_path = os.path.join(ckpt_dir, "dataset_stats.pkl")
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    
    camera_names = policy_config["camera_names"]
    print(f"Camera names: {camera_names}")
    
    env = RealUR10Env(args)
    if not env.init():
        print("Failed to initialize environment")
        return
    
    episode_returns = []
    highest_rewards = []
    
    for rollout_id in range(args.n_rollouts):
        print(f"\n{'='*50}")
        print(f"Rollout {rollout_id + 1}/{args.n_rollouts}")
        print(f"{'='*50}")
        
        success, total_reward, steps = run_rollout(
            policy, env, args.horizon, camera_names, stats, device, rollout_id, args
        )
        
        episode_returns.append(total_reward)
        highest_rewards.append(total_reward)
        print(f"Rollout {rollout_id}: return={total_reward:.2f}, steps={steps}")
    
    success_rate = np.mean(np.array(highest_rewards) == 0)
    avg_return = np.mean(episode_returns)
    
    summary = f"\n{'='*50}\n"
    summary += f"Success rate: {success_rate}\n"
    summary += f"Average return: {avg_return}\n"
    summary += f"{'='*50}\n"
    
    print(summary)
    
    result_file = os.path.join(ckpt_dir, f"real_result_{ckpt_name.split('.')[0]}.txt")
    with open(result_file, "w") as f:
        f.write(summary)
        f.write(repr(episode_returns))
        f.write("\n\n")
        f.write(repr(highest_rewards))
    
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
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--ckpt_name", type=str, default="policy_best.ckpt", help="Checkpoint filename")
    parser.add_argument("--policy_class", type=str, default="ACT", choices=["ACT", "CNNMLP"])
    parser.add_argument("--n_rollouts", type=int, default=5, help="Number of rollouts")
    parser.add_argument("--horizon", type=int, default=200, help="Max steps per rollout")
    parser.add_argument("--seed", type=int, default=0)
    
    parser.add_argument("--robot_ip", type=str, default="192.168.1.3", help="UR10 robot IP")
    parser.add_argument("--ati_ip", type=str, default="192.168.1.2", help="ATI sensor IP")
    parser.add_argument("--camera_width", type=int, default=128)
    parser.add_argument("--camera_height", type=int, default=128)
    parser.add_argument("--disable_d415", action="store_true", help="Disable D415 camera")
    parser.add_argument("--disable_mechmind", action="store_true", help="Disable MechMind camera")
    parser.add_argument("--disable_ati", action="store_true", help="Disable ATI sensor")
    
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_weight", type=int, default=10)
    parser.add_argument("--chunk_size", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--temporal_agg", action="store_true", help="Enable temporal ensembling")
    
    args = parser.parse_args()
    set_local_ip()
    main(args)
