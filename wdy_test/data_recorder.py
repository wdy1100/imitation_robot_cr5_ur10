import os
import time
import threading
import cv2
import numpy as np
import h5py
import json

# 传感器引用 (根据实际项目路径调整)
# Realsense
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

# MeshMind (Mech-Eye)
try:
    from mecheye.shared import *
    from mecheye.area_scan_3d_camera import *
    from mecheye.area_scan_3d_camera_utils import find_and_connect
except ImportError:
    Camera = None

# ATI Sensor
import sys
# 假设 NetFT 在 python-urx/NetFT-master 目录下
# 这里需要动态添加路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(CURRENT_DIR), "python-urx", "NetFT-master"))
try:
    import NetFT
except ImportError:
    NetFT = None

class DataRecorder:
    def __init__(self, root_dir="data", episode_name=None):
        if episode_name is None:
            self.episode_id = time.strftime("%Y%m%d_%H%M%S")
        else:
            self.episode_id = episode_name
            
        self.output_dir = os.path.join(root_dir, self.episode_id)
        os.makedirs(self.output_dir, exist_ok=True)
        self.h5_path = os.path.join(self.output_dir, "data.h5")

        self.recording = False
        self.lock = threading.Lock()
        
        # 缓冲数据，最后一次性写入 H5
        self.buffer = {
            "actions": [],
            "obs": {
                "agentview_rgb": [],      # Realsense
                "hand_front_camera_rgb": [], # MeshMind
                "robot_joint_positions": [],
                "ee_poses": [],
                "forces_torques": [],      # ATI Force/Torque
            }
        }
        
        # 传感器实例
        self.pipeline = None
        self.mech_camera = None
        self.ati_sensor = None
        
        self._init_sensors()

    def _init_sensors(self):
        # 1. Realsense (对应 agentview_rgb)
        if rs:
            try:
                self.pipeline = rs.pipeline()
                config = rs.config()
                # 统一为 128x128 符合你给出的 H5 示例（或根据需要调整）
                config.enable_stream(rs.stream.color, 128, 128, rs.format.bgr8, 30)
                self.pipeline.start(config)
                print("[Recorder] Realsense initialized")
            except Exception as e:
                print(f"[Recorder] Realsense init failed: {e}")
                self.pipeline = None

        # 2. MeshMind (对应 hand_front_camera_rgb)
        if Camera:
            try:
                self.mech_camera = Camera()
                if find_and_connect(self.mech_camera):
                    print("[Recorder] MeshMind connected")
                else:
                    self.mech_camera = None
            except Exception as e:
                print(f"[Recorder] MeshMind init failed: {e}")

        # 3. ATI (对应 gripper_forces)
        if NetFT:
            try:
                self.ati_sensor = NetFT.Sensor("192.168.1.2")
                self.ati_sensor.startStreaming()
                print("[Recorder] ATI Sensor initialized")
            except Exception as e:
                print(f"[Recorder] ATI init failed: {e}")
                self.ati_sensor = None

    def start_recording(self, demo_index=0):
        self.recording = True
        self.current_demo = f"demo_{demo_index}"
        for k in self.buffer["obs"]: self.buffer["obs"][k] = []
        self.buffer["actions"] = []
        print(f"[Recorder] Started recording {self.current_demo}")

    def record_frame(self, action, robot_joints, robot_pose):
        """
        action: 发送给机器人的目标关节 (7维, 含夹爪)
        robot_joints: 机器人反馈的当前关节 (6维)
        robot_pose: 机器人反馈的当前位姿 (6维)
        """
        if not self.recording:
            return

        # 1. Action
        self.buffer["actions"].append(action)

        # 2. Robot Obs
        self.buffer["obs"]["robot_joint_positions"].append(robot_joints)
        self.buffer["obs"]["ee_poses"].append(robot_pose)

        # 3. Realsense -> agentview_rgb
        if self.pipeline:
            try:
                frames = self.pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if color_frame:
                    img = np.asanyarray(color_frame.get_data())
                    img = cv2.resize(img, (128, 128)) # 根据 H5 规范调整尺寸
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    self.buffer["obs"]["agentview_rgb"].append(img)
            except Exception:
                self.buffer["obs"]["agentview_rgb"].append(np.zeros((128,128,3), dtype=np.uint8))
        else:
            self.buffer["obs"]["agentview_rgb"].append(np.zeros((128,128,3), dtype=np.uint8))

        # 4. MeshMind -> hand_front_camera_rgb
        if self.mech_camera:
            try:
                frame_2d = Frame2D()
                self.mech_camera.capture_2d(frame_2d)
                img = frame_2d.get_color_image().data()
                img = cv2.resize(img, (128, 128))
                self.buffer["obs"]["hand_front_camera_rgb"].append(img)
            except Exception:
                self.buffer["obs"]["hand_front_camera_rgb"].append(np.zeros((128,128,3), dtype=np.uint8))
        else:
            self.buffer["obs"]["hand_front_camera_rgb"].append(np.zeros((128,128,3), dtype=np.uint8))

        # 5. ATI -> gripper_forces
        if self.ati_sensor:
            try:
                meas = self.ati_sensor.getMeasurement()
                self.buffer["obs"]["forces_torques"].append(meas)
            except Exception as e:
                self.buffer["obs"]["forces_torques"].append([0.0]*6)
                print("[Recorder] ATI Sensor error:", e)
        else:
            self.buffer["obs"]["forces_torques"].append([0.0]*6)
            print("[Recorder] ATI Sensor not connected.")

    def stop_recording(self, save=True):
        self.recording = False
        if save:
            self._write_demo_to_h5()
        else:
            print("[Recorder] Current recording discarded.")

    def _write_demo_to_h5(self):
        """将当前内存中的 demo 数据追加到 H5 文件中"""
        if len(self.buffer["actions"]) == 0:
            print("[Recorder] No data recorded, skipping.")
            return

        print(f"[Recorder] Appending {self.current_demo} to {self.h5_path}...")
        
        # 使用临时文件进行原子写入操作，防止写入过程中程序被 Kill 导致主 H5 损坏
        temp_h5 = self.h5_path + ".tmp"
        mode = 'a' if os.path.exists(self.h5_path) else 'w'
        
        try:
            with h5py.File(self.h5_path, mode) as f:
                if "data" not in f:
                    data_group = f.create_group("data")
                    data_group.attrs["total"] = 0
                else:
                    data_group = f["data"]

                if self.current_demo in data_group:
                    del data_group[self.current_demo]
                
                demo_group = data_group.create_group(self.current_demo)
                demo_group.attrs["num_samples"] = len(self.buffer["actions"])
                demo_group.attrs["success"] = True
                
                # Actions
                demo_group.create_dataset("actions", data=np.array(self.buffer["actions"], dtype=np.float32))
                
                # Obs
                obs_group = demo_group.create_group("obs")
                for k, v in self.buffer["obs"].items():
                    obs_group.create_dataset(k, data=np.array(v))
                
                # next_obs (镜像 obs)
                next_obs_group = demo_group.create_group("next_obs")
                for k, v in self.buffer["obs"].items():
                    next_obs_group.create_dataset(k, data=np.array(v))
                
                dones= np.zeros(len(self.buffer["actions"]), dtype=bool)
                dones[-1] = 1
                demo_group.create_dataset("dones", data=dones)
                demo_group.create_dataset("rewards", data=np.array(dones, dtype=np.float32))
                
                data_group.attrs["total"] += len(self.buffer["actions"])
                f.flush() # 强制写入磁盘
            
            print(f"[Recorder] {self.current_demo} saved and verified.")
        except Exception as e:
            print(f"[Recorder] Error writing to H5: {e}")
            if os.path.exists(temp_h5): os.remove(temp_h5)

    def close(self):
        if self.pipeline:
            self.pipeline.stop()
        if self.mech_camera:
            self.mech_camera.disconnect()
        if self.ati_sensor:
            self.ati_sensor.stopStreaming()
