import sys
import os
import time
import threading
import serial
import re
import numpy as np
import select
import subprocess
from scipy.spatial.transform import Rotation as R

# 添加角度可视化器类
class AngleVisualizer:
    """实时显示主臂关节角度的可视化器"""
    def __init__(self, max_points=500):
        self.max_points = max_points
        self.times = []
        self.angles_history = [[] for _ in range(7)]  # 7个关节的历史数据
        self.running = False
        self.lock = threading.Lock()
        self.figure = None
        self.axes = None
        self.lines = None
        
    def start_visualization(self):
        """启动可视化线程"""
        self.running = True
        viz_thread = threading.Thread(target=self._visualization_loop, daemon=True)
        viz_thread.start()
        print("[Visualizer] 角度可视化已启动")
        
    def update_data(self, timestamp, angles_rad):
        """更新角度数据"""
        with self.lock:
            # 转换为角度制
            angles_deg = np.degrees(angles_rad)
            
            # 添加时间戳（相对于开始时间）
            if not self.times:
                self.start_time = timestamp
                rel_time = 0.0
            else:
                rel_time = timestamp - self.start_time
                
            self.times.append(rel_time)
            for i in range(7):
                self.angles_history[i].append(angles_deg[i])
                
            # 限制历史数据长度
            if len(self.times) > self.max_points:
                self.times.pop(0)
                for i in range(7):
                    self.angles_history[i].pop(0)
                    
    def _visualization_loop(self):
        """可视化主循环"""
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('TkAgg')  # 使用TkAgg后端
        
        # 创建图形
        self.figure, self.axes = plt.subplots(7, 1, figsize=(10, 12))
        self.figure.suptitle('Master Arm Joint Angles (Real-time)')
        
        # 初始化线条
        self.lines = []
        joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'Gripper']
        for i in range(7):
            line, = self.axes[i].plot([], [], 'b-', linewidth=1)
            self.lines.append(line)
            self.axes[i].set_ylabel(f'{joint_names[i]} (deg)')
            self.axes[i].grid(True)
            self.axes[i].set_ylim(-0.5, 0.5)  # 角度范围
            
        self.axes[6].set_xlabel('Time (s)')
        plt.tight_layout()
        
        # 显示图形
        plt.show(block=False)
        
        # 更新循环
        while self.running:
            with self.lock:
                if self.times:
                    # 更新所有子图
                    for i in range(7):
                        self.lines[i].set_data(self.times, self.angles_history[i])
                        self.axes[i].set_xlim(max(0, self.times[-1] - 10), self.times[-1] + 1)  # 显示最近10秒
                    
                    self.figure.canvas.draw()
                    self.figure.canvas.flush_events()
                    
            time.sleep(0.1)  # 10Hz更新频率
            
    def save_plot(self, filename=None):
        """保存当前图像到文件"""
        if self.figure is not None:
            if filename is None:
                filename = f"master_arm_angles_plot_{time.strftime('%Y%m%d_%H%M%S')}.png"
            try:
                self.figure.savefig(filename, dpi=150, bbox_inches='tight')
                print(f"[Visualizer] 角度图像已保存到: {filename}")
            except Exception as e:
                print(f"[Visualizer] 保存图像失败: {e}")
                
    def stop(self):
        """停止可视化"""
        self.running = False
        time.sleep(0.2)  # 给线程一点时间退出

# 添加 python-urx 到路径
# 添加 TCP_IP_Python_V3 到路径以使用 Dobot API
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录是 wdy_test 的父目录
WORKSPACE_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(WORKSPACE_ROOT)
print(f"[python-urx] 添加到路径: {WORKSPACE_ROOT}")

import python_urx.urx as urx
from python_urx.urx.robotiq_two_finger_gripper import Robotiq_Two_Finger_Gripper
from data_recorder import DataRecorder

# master robot arm servo reader class
class ServoReader:
    """从串行端口读取 uarm 舵机角度的类"""
    def __init__(self, port="/dev/ttyUSB0", baudrate=115200):
        self.SERIAL_PORT = port
        self.BAUDRATE = baudrate
        try:
            self.ser = serial.Serial(self.SERIAL_PORT, self.BAUDRATE, timeout=0.1)
            print(f"[ServoReader] 串口 {self.SERIAL_PORT} 已打开")
        except Exception as e:
            print(f"[ServoReader] 无法打开串口 {self.SERIAL_PORT}: {e}")
            sys.exit(1)

        self.zero_angles = [0.0] * 7
        self.current_angles = [0.0] * 7
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self._init_servos()

    def send_command(self, cmd):
        self.ser.write(cmd.encode('ascii'))
        time.sleep(0.008)
        return self.ser.read_all().decode('ascii', errors='ignore')

    def pwm_to_angle(self, response_str, pwm_min=500, pwm_max=2500, angle_range=270):
        match = re.search(r'P(\d{4})', response_str)
        if not match:
            return None
        pwm_val = int(match.group(1))
        pwm_span = pwm_max - pwm_min
        angle = (pwm_val - pwm_min) / pwm_span * angle_range
        return angle

    def _init_servos(self):
        print("[ServoReader] 正在校准舵机初始角度...")
        self.send_command('#000PVER!')
        for i in range(7):
            self.send_command("#000PCSK!")
            self.send_command(f'#{i:03d}PULK!')
            response = self.send_command(f'#{i:03d}PRAD!')
            angle = self.pwm_to_angle(response.strip())
            self.zero_angles[i] = angle if angle is not None else 0.0
        print(f"[ServoReader] 舵机校准完成。零位角度: {self.zero_angles}")

    def read_loop(self, hz=100):
        dt = 1.0 / hz
        print(f"[ServoReader] 开始读取循环，频率: {hz}Hz")
        while not self.stop_event.is_set():
            new_angles = [0.0] * 7
            all_valid = True
            for i in range(7):
                response = self.send_command(f'#{i:03d}PRAD!')
                angle = self.pwm_to_angle(response.strip())
                if angle is not None:
                    # 获取相对于初始位置的偏移量
                    new_angles[i] = angle - self.zero_angles[i]
                else:
                    all_valid = False
                    print(f"[ServoReader] 舵机 {i} 读取失败: {response}")
            
            if not all_valid:
                print(f"[ServoReader] 部分舵机读取失败，使用默认值: {new_angles}")
            
            with self.lock:
                self.current_angles = new_angles
            time.sleep(dt)

    def get_angles(self):
        with self.lock:
            # 返回弧度制，uarm 舵机通常对应 0-6 号
            return np.radians(self.current_angles)

    def stop(self):
        self.stop_event.set()
        if hasattr(self, 'ser'):
            self.ser.close()

# slave robot arm control class (with velocity limiting)
class UR10Controller:
    """控制 UR10 机器人的类"""
    def __init__(self, robot_ip):
        print(f"[UR10] 正在连接到机器人 {robot_ip}...")
        try:
            # use_rt=True: 启用实时数据 (30003端口)
            # urFirm=3.0: 指定固件版本 (对于CB3系列的UR10，通常设为3.0或3.1即可)
            print(f"正在连接到机器人: {robot_ip}...")
            self.robot = urx.Robot(robot_ip, use_rt=True, urFirm=3.1)
            # 等待机器人准备好
            time.sleep(3)
            print("[UR10] 机器人连接成功")
            
            # 初始化 Robotiq 夹爪
            print("[UR10] 正在初始化 Robotiq 夹爪...")
            self.gripper = Robotiq_Two_Finger_Gripper(self.robot, speed=200)
            print("[UR10] 夹爪初始化完成")
            self.gripper.open_gripper()  # 确保夹爪初始状态为打开
        except Exception as e:
            print(f"[UR10] 连接或初始化失败: {e}")
            sys.exit(1)

        # UR10 有 6 个关节，uarm 有 7 个舵机（含夹爪）
        self.dof = 6
        self.robot_init_joints = np.deg2rad(np.array([-15.96, -94.02, -111.17, -59.49, 91.48, -198.32]))
        self.robot_init_pose = np.array([0.61416, -0.34102, 0.41459, 2.123, 2.219, 0.105])
        # Master-slave mapping parameters
        self.scale = [1.0] * self.dof
        self.offset_rad = [0.0] * self.dof

        # Gripper channel
        self.gripper_index = 6

        # Velocity limiting state
        self._inited_cmd = False
        self._last_master_pos = np.zeros(self.dof, dtype=np.float64)
        self._last_cmd_grip = 0.0
        
        # 存储当前目标姿态
        self.current_target_pose = self.robot_init_pose.copy()

        self.reset_to_home(wait=True)
        
    def reset_to_home(self, wait=True):
        print("[UR10] 正在返回原点 (Home Pose)...")
        # 使用movej回到初始关节位置
        self.robot.movej(self.robot_init_joints, acc=0.2, vel=0.1, wait=wait)
        # 重置目标姿态
        self.current_target_pose = self.robot_init_pose.copy()
        self._inited_cmd = False # 复位指令跟踪

    def move_to_joints(self, joints_rad):
        """
        joints_rad: 7个关节的弧度
        使用servoc进行笛卡尔空间控制以减少抖动
        """
        joints_rad_process = self.post_process_master_angles(joints_rad)
        gripper_pos = self.control_gripper(joints_rad[self.gripper_index])
        
        if not self._inited_cmd:
            self._last_master_pos = joints_rad_process
            self._last_cmd_grip = gripper_pos
            self._inited_cmd = True

        # 计算目标关节角度
        target_joints = self.robot_init_joints.copy() + joints_rad_process
        
        try:
            # 获取当前笛卡尔位置作为参考
            current_pose = self.robot.getl()  # 获取当前笛卡尔位置 [X,Y,Z,Rx,Ry,Rz]
            
            # 使用当前关节位置和目标关节位置来估算笛卡尔位置变化
            current_joints = self.robot.getj()
            
            # 计算关节位置变化
            joint_change = np.array(target_joints) - np.array(current_joints)
            
            # 使用简化的雅可比近似将关节变化转换为笛卡尔变化
            # 这里使用经验系数，需要根据实际机械臂进行调整
            jacobian_scale = np.array([0.02, -0.02, 0.02, 0.015, 0.015, 0.01])  # [dx, dy, dz, drx, dry, drz]
            
            # 计算笛卡尔位置调整
            pose_change = np.zeros(6)
            for i in range(6):
                pose_change[i] = joint_change[i] * jacobian_scale[i]
            
            # 计算目标笛卡尔位置
            target_pose = np.array(current_pose)
            target_pose[:6] += pose_change

            print(f"[UR10] Target pose: {target_pose}")

            # 使用servoc发送笛卡尔位置命令，提供更平滑的控制
            # servoc参数: pose (list of 6 floats [X,Y,Z,RX,RY,RZ]), acc, vel
            self.robot.servoc(target_pose.tolist(), acc=0.05, vel=0.05, wait=False)

 
        except AttributeError:
            print("[UR10] servoc不可用，使用servoj")
            try:
                # 如果servoc不可用，使用servoj
                self.robot.servoj(target_joints, acc=0.1, vel=0.1, t=0.008, lookahead_time=0.1, gain=100)
            except AttributeError:
                # 如果servoj也不可用，使用movej
                self.robot.movej(target_joints, acc=0.2, vel=0.1, wait=False)
        except Exception as e:
            print(f"[UR10] servoc控制失败，回退到servoj: {e}")
            try:
                # 如果servoc失败，回退到servoj
                self.robot.servoj(target_joints, acc=0.1, vel=0.1, t=0.008, lookahead_time=0.1, gain=100)
            except AttributeError:
                # 如果servoj也不可用，使用movej
                self.robot.movej(target_joints, acc=0.2, vel=0.1, wait=False)

        # 更新状态
        self._last_master_pos = joints_rad_process
        self._last_cmd_grip = gripper_pos

    def control_gripper(self, uarm_gripper_rad):
        """
        将 uarm 的夹爪弧度映射并控制 UR10 的夹爪
        uarm_gripper_rad: 通常在一定范围内变化
        Robotiq 夹爪接收 
        """

        # 将uarm夹爪角度映射到0/1状态（开/关）
        normalized = np.clip(np.abs(uarm_gripper_rad) / 0.36, 0, 1)
        target_state = 0 if normalized > 0.5 else 1
        # print(f"ur10 gripper state: {target_state}, normalized: {normalized}")
        
        # 如果状态没有改变，不发送命令
        if target_state == self._last_cmd_grip:
            return target_state
        try:
            if target_state == 1:
                self.gripper.open_gripper()
            else:
               self.gripper.close_gripper()
        except Exception as e:
            print(f"Gripper control error: {e}")
        
        return target_state

    def post_process_master_angles(self, angles_rad):
        """
        根据实际机械臂安装和需求调整角度映射关系
        这里假设直接映射前 6 个舵机到 UR10 的 6 个关节
        如果需要反向或调整，可以在这里处理
        """
        joints_rad = np.zeros(self.dof, dtype=np.float64)
        for j in range(self.dof):
            joints_rad[j] = angles_rad[j] * self.scale[j] + self.offset_rad[j] # 直接映射，后续可以根据需要添加缩放或偏移
        
        joints_rad[4], joints_rad[5] = joints_rad[5], joints_rad[4] #swap j5 and j6
        # 例如，如果某些关节方向相反，可以添加负号
        # joints_rad[0] = joints_rad[0]  # 如果第一个关节需要反向
        joints_rad[1] = -joints_rad[1]  # 如果第二个关节需要反向

        return joints_rad
     
    def close(self):
        if hasattr(self, 'robot'):
            self.robot.close()

# 添加数据采集器类
class DataCollector:
    """独立的数据采集器线程"""
    def __init__(self, recorder, sample_interval=0.5):
        self.recorder = recorder
        self.sample_interval = sample_interval
        self.running = False
        self.thread = None
        self.current_data = None
        self.data_lock = threading.Lock()
        
    def start_collection(self):
        """启动数据采集线程"""
        self.running = True
        self.thread = threading.Thread(target=self._collection_loop, daemon=True)
        self.thread.start()
        print("[DataCollector] 数据采集线程已启动")
        
    def stop_collection(self):
        """停止数据采集线程"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        print("[DataCollector] 数据采集线程已停止")
        
    def update_current_data(self, cartesian_action, current_joints, current_pose_quat):
        """更新当前数据（线程安全）"""
        with self.data_lock:
            self.current_data = (cartesian_action, current_joints, current_pose_quat)
            
    def _collection_loop(self):
        """数据采集主循环"""
        last_sample_time = time.time()
        while self.running:
            current_time = time.time()
            if current_time - last_sample_time >= self.sample_interval:
                with self.data_lock:
                    if self.current_data is not None:
                        # 记录数据
                        threading.Thread(target=self.recorder.record_frame, 
                                       args=self.current_data, 
                                       daemon=True).start()
                        last_sample_time = current_time
            time.sleep(0.001)  # 避免过度占用CPU
            
    def clear_buffer(self):
        """清空数据buffer"""
        with self.data_lock:
            self.current_data = None
        print("[DataCollector] 数据buffer已清空")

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
    
def main(args):

    # 初始化舵机读取器
    reader = ServoReader(port=args.port)
    
    # 初始化 UR10 控制器
    ur10 = UR10Controller(args.robot_ip)

    # 初始化数据记录器和采集器 (如果开启)
    recorder = None
    data_collector = None
    if args.record:
        print("[Main] 正在初始化数据采集器...")
        recorder = DataRecorder(root_dir=args.data_dir)
        data_collector = DataCollector(recorder, args.sample_interval)

    # 启动舵机读取线程
    reader_thread = threading.Thread(target=reader.read_loop, args=(args.hz,), daemon=True)
    reader_thread.start()
    print(f"[Main] 舵机读取线程已启动，频率: {args.hz}Hz")

    # 初始化角度可视化器
    angle_visualizer = None
    if not os.environ.get('NO_VISUALIZATION'):  # 可通过环境变量禁用可视化
        try:
            angle_visualizer = AngleVisualizer(max_points=1000)
            angle_visualizer.start_visualization()
        except ImportError:
            print("[Warning] matplotlib未安装，跳过可视化功能")
            angle_visualizer = None
        except Exception as e:
            print(f"[Warning] 可视化初始化失败: {e}")
            angle_visualizer = None

    recording_state_changed = False
    
    print("\n" + "="*50)
    print("遥操作工作流已就绪！")
    print("操作提示：")
    print("  - 按 [ENTER] 键：切换录制状态 (开始/停止)")
    print("  - 停止录制时：机器人将自动回原点 (Home)")
    print("  - 按 [Ctrl+C]   ：退出程序")
    if angle_visualizer:
        print("  - 实时角度图像窗口已打开")
    print("="*50 + "\n")

    demo_count = 0
    
    try:
        dt = 1.0 / args.hz
        while True:
            # 非阻塞检测键盘输入
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                recording_state_changed = True
            
            # 处理录制状态切换
            if recorder:
                if not recorder.recording and recording_state_changed:
                    # 开始录制
                    recorder.start_recording(demo_index=demo_count)
                    if data_collector:
                        data_collector.clear_buffer()  # 清空buffer
                        data_collector.start_collection()
                    print(f">>> [录制中] 正在采集 demo_{demo_count}... 再次按下 [ENTER] 停止录制并回原点")
                    recording_state_changed = False
                elif recorder.recording and recording_state_changed:
                    # 停止录制
                    if data_collector:
                        data_collector.stop_collection()
                        data_collector.clear_buffer()  # 清空buffer
                    recorder.stop_recording()
                    print(f"--- [结束] demo_{demo_count} 已保存。机器人正在自动复位... ---")
                    ur10.reset_to_home(wait=True)
                    demo_count += 1
                    recording_state_changed = False

            start_time = time.time()
            
            # 获取 uarm 舵机的当前角度（弧度）
            uarm_angles = reader.get_angles()
            
            # 更新可视化器数据
            if angle_visualizer:
                angle_visualizer.update_data(time.time(), uarm_angles)
            
            # UR10 映射逻辑 (7维) - 使用关节空间控制
            target_joints = uarm_angles
            
            # 发送关节空间控制指令
            ur10.move_to_joints(target_joints)
            
            # 实时更新数据采集器的数据（不影响主控制循环）
            if recorder and recorder.recording and data_collector:
                try:
                    current_joints = ur10.robot.getj()
                    current_pose_l = ur10.robot.getl()
                    
                    # 计算当前夹爪状态
                    uarm_gripper_rad = uarm_angles[6] if len(uarm_angles) > 6 else 0.0
                    normalized = np.clip(np.abs(uarm_gripper_rad) / 0.36, 0, 1)
                    current_gripper_action = 0 if normalized > 0.5 else 1
                    
                    # 检查机器人状态是否发生显著变化
                    state_changed = False
                    if hasattr(recorder, 'last_recorded_joints') and hasattr(recorder, 'last_recorded_gripper'):
                        joint_diff = np.abs(np.array(current_joints) - np.array(recorder.last_recorded_joints))
                        joints_changed = np.max(joint_diff) > 0.001
                        gripper_changed = current_gripper_action != recorder.last_recorded_gripper
                        state_changed = joints_changed or gripper_changed
                    else:
                        state_changed = True
                    
                    if state_changed:
                        # 转换为四元数格式
                        from scipy.spatial.transform import Rotation as R
                        current_rot_vec = current_pose_l[3:6]
                        current_quat = R.from_rotvec(current_rot_vec).as_quat()
                        current_pose_quat = current_pose_l[:3] + list(current_quat)
                        
                        # 计算笛卡尔动作
                        if hasattr(recorder, 'last_recorded_pose'):
                            last_pose = recorder.last_recorded_pose
                            delta_pos = [
                                current_pose_l[0] - last_pose[0],
                                current_pose_l[1] - last_pose[1], 
                                current_pose_l[2] - last_pose[2]
                            ]
                            last_quat = last_pose[3:7]
                            current_rot_obj = R.from_quat(current_quat)
                            last_rot_obj = R.from_quat(last_quat)
                            delta_rot_obj = current_rot_obj * last_rot_obj.inv()
                            delta_rot_euler = delta_rot_obj.as_euler('xyz')
                            
                            cartesian_action = [
                                delta_pos[0], delta_pos[1], delta_pos[2],
                                delta_rot_euler[0], delta_rot_euler[1], delta_rot_euler[2],
                                current_gripper_action
                            ]
                        else:
                            cartesian_action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, current_gripper_action]
                        
                        # 保存状态用于下一帧
                        recorder.last_recorded_joints = current_joints
                        recorder.last_recorded_gripper = current_gripper_action
                        recorder.last_recorded_pose = current_pose_quat
                        
                        # 更新数据采集器的当前数据（非阻塞）
                        data_collector.update_current_data(cartesian_action, current_joints, current_pose_quat)
                
                except Exception as e:
                    print(f"Data preparation error: {e}")

            # 控制频率
            elapsed = time.time() - start_time
            if elapsed < dt:
                time.sleep(dt - elapsed)
                
    except KeyboardInterrupt:
        print("\n\n[Main] 检测到中断信号 (Ctrl+C).")
        if recorder and recorder.recording:
            print("[Main] 正在舍弃当前未完成的 Demo，仅保留之前已保存的完整片段...")
            if data_collector:
                data_collector.stop_collection()
                data_collector.clear_buffer()
            recorder.stop_recording(save=False)
    finally:
        reader.stop()  # 停止读取线程
        if angle_visualizer:
            angle_visualizer.save_plot()  # 保存图像
            angle_visualizer.stop()
        if data_collector:
            data_collector.stop_collection()
            data_collector.clear_buffer()
        if recorder:
            recorder.close()
        ur10.close()
        print("[Main] 程序已完全退出。数据已安全同步到磁盘。")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='uarm 遥操作控制 UR10 机器人')
    parser.add_argument('--robot_ip', type=str, default="192.168.1.3", help='UR10 机器人的 IP 地址')
    parser.add_argument('--port', type=str, default='/dev/ttyUSB0', help='uarm 串口端口')
    parser.add_argument('--hz', type=int, default=150, help='控制频率')
    parser.add_argument('--record', action='store_true', help='是否开启数据采集')
    parser.add_argument('--sample_interval', type=float, default=0.5, help='数据采样间隔（秒），默认0.5秒')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据保存目录')
    args = parser.parse_args()
    set_local_ip()
    main(args)