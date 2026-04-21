#!/usr/bin/env python3
import sys
import os
import time
import threading
import serial
import re
import numpy as np
import select
import subprocess

# 添加 TCP_IP_Python_V3 到路径以使用 Dobot API
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录是 wdy_test 的父目录
WORKSPACE_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.append(WORKSPACE_ROOT)
print(f"[TCP-IP-Python-V3] 添加到路径: {WORKSPACE_ROOT}")

from TCP_IP_Python_V3.dobot_api import DobotApiDashboard, DobotApiMove, DobotApiFeedBack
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

    def read_loop(self, hz=150):
        dt = 1.0 / hz
        print(f"[ServoReader] 开始读取循环，频率: {hz}Hz")
        while not self.stop_event.is_set():
            new_angles = [0.0] * 7
            for i in range(7):
                response = self.send_command(f'#{i:03d}PRAD!')
                angle = self.pwm_to_angle(response.strip())
                if angle is not None:
                    # 获取相对于初始位置的偏移量
                    new_angles[i] = angle - self.zero_angles[i]
            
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


# slave robot arm control class for Dobot CR5
class CR5Controller:
    """控制 Dobot CR5 机器人的类"""
    def __init__(self, robot_ip="192.168.5.1"):
        self.robot_ip = robot_ip
        print(f"[CR5] 正在连接到机器人 {robot_ip}...")
        
        try:
            # 连接 Dobot CR5 的三个端口
            self.dashboard = DobotApiDashboard(robot_ip, 29999)
            self.move = DobotApiMove(robot_ip, 30003)
            self.feed = DobotApiFeedBack(robot_ip, 30004)
            
            # 启动反馈线程
            self.feed_thread = threading.Thread(target=self._get_feedback, daemon=True)
            self.feed_thread.start()
            
            # 使能机器人
            print("[CR5] 正在使能机器人...")
            self.dashboard.EnableRobot()
            time.sleep(2)  # 等待使能完成
            
            print("[CR5] 机器人连接成功")
            
            # CR5 有 6 个关节，uarm 有 7 个舵机（含夹爪）
            self.dof = 6
            self.robot_init_joints = np.array([262.318, -12.82, -104.6, 28.609, 100.268, 175.101])
            self.robot_init_pose = np.array([-192.002, -508.655, 298.062, -177.911, -10.125, -2.491])
            # Master-slave mapping parameters
            self.scale = [1.0] * self.dof
            self.offset_rad = [0.0] * self.dof

            # Velocity limiting parameters
            self.max_step_length = 0.5  # 机器人关节空间的灵活性，每个关节变化大于此值才会运行

            self._last_gripper_val = None
            self.gripper_index = 6  # 夹爪对应的舵机索引
            # 夹爪控制相关
            self.modbus_initialized = False

            # Velocity limiting state
            self._inited_cmd = False
            self._last_master_pos = np.zeros(self.dof, dtype=np.float64)
            self._last_cmd_grip = 0.0
            
            # 存储当前机器人状态
            self.current_actual = None
            self.robot_mode = 0
            self.enable_status = 0
            self.error_status = 0

            self.reset_to_home(wait=True)
            
        except Exception as e:
            print(f"[CR5] 连接或初始化失败: {e}")
            sys.exit(1)

    def _get_feedback(self):
        """获取机器人反馈数据的后台线程"""
        while True:
            try:
                feed_info = self.feed.feedBackData()
                if feed_info is not None and len(feed_info) > 0:
                    # 检查数据有效性
                    if 'tool_vector_actual' in feed_info.dtype.names:
                        self.current_actual = feed_info["tool_vector_actual"][0]
                        self.robot_mode = feed_info['robot_mode'][0]
                        self.enable_status = feed_info['enable_status'][0]
                        self.error_status = feed_info['error_status'][0]
            except Exception as e:
                print(f"[CR5] 获取反馈数据错误: {e}")
            time.sleep(0.005)

    def reset_to_home(self, wait=True):
        """返回预设的原点位置"""
        print("[CR5] 正在返回原点...")
        # CR5 的原点位置（可以根据实际需求调整）
        home_position = self.robot_init_pose  # x, y, z, rx, ry, rz
        self.move.MovJ(home_position[0], home_position[1], home_position[2],
                       home_position[3], home_position[4], home_position[5])
        if wait:
            self._wait_arrive(home_position)
        self._inited_cmd = False

    def _wait_arrive(self, target_position, tolerance=2.0):
        """等待机器人到达目标位置"""
        while True:
            if self.current_actual is not None:
                is_arrive = True
                for i in range(min(3, len(target_position))):
                    if abs(self.current_actual[i] - target_position[i]) > tolerance:
                        is_arrive = False
                        break
                if is_arrive:
                    return
            time.sleep(0.01)

    def move_to_joints(self, master_angles):
        """
        master_angles: 7个关节的弧度（来自uarm）
        将主臂角度转换为CR5的笛卡尔坐标并发送控制指令
        """
        # 对于CR5，我们使用ServoJ命令进行高频控制
        # 首先将master_angles转换为关节角度（度）
        master_degrees = np.degrees(master_angles[:6])
        
        # 应用映射和限制
        target_joints = self.post_process_master_angles(master_degrees)
        
        # # 夹爪控制
        gripper_pos = self.control_gripper(master_angles[self.gripper_index])
        
        if not self._inited_cmd:
            self._last_master_pos = target_joints
            self._last_cmd_grip = gripper_pos
            self._inited_cmd = True

        if np.any(np.abs(target_joints - self._last_master_pos)) > self.max_step_length:

            joint_angles = self.robot_init_joints.copy()
            joint_angles = joint_angles + target_joints

            # 使用ServoJ进行高频控制（非阻塞）
            self.move.ServoJ(joint_angles[0], joint_angles[1], 
                        joint_angles[2], joint_angles[3], 
                        joint_angles[4], joint_angles[5], t=0.2)


            # 更新状态
            self._last_master_pos = target_joints
            self._last_cmd_grip = gripper_pos

    def control_gripper(self, uarm_gripper_rad):
        """
        控制CR5的数字输出作为夹爪控制
        由于CR5没有内置夹爪API，我们使用DO命令控制外部夹爪
        """
        # 将uarm夹爪角度映射到0/1状态（开/关）
        normalized = np.clip(np.abs(uarm_gripper_rad) / 0.36, 0, 1)
        target_state = 0 if normalized > 0.5 else 1
        
        # 如果状态没有改变，不发送命令
        if target_state == self._last_cmd_grip:
            return target_state
        
        # 只在状态改变时发送命令
        try:
            # 初始化Modbus连接（只执行一次）
            if not self.modbus_initialized:
                self.dashboard.SetTerminal485(115200, 8, "N", 1)
                err = self.dashboard.ModbusCreate('127.0.0.1', 60000, 1, 1)
                self.modbus_initialized = True
                time.sleep(0.1)  # 短暂等待连接建立
            
            id = 1
            # 根据目标状态设置夹爪位置
            if target_state == 0:  # 打开
                self.dashboard.SetHoldRegs(id, 259, 1, table=str(1000))
            else:  # 关闭
                self.dashboard.SetHoldRegs(id, 259, 1, table=str(30))
            
            self._last_cmd_grip = target_state
            
        except Exception as e:
            pass  # 静默处理错误
        
        return target_state

    def post_process_master_angles(self, angles_deg):
        """
        根据实际机械臂安装和需求调整角度映射关系
        angles_deg: 来自主臂的关节角度（度）
        返回: CR5的目标关节角度（度）
        """
        joints_deg = np.zeros(self.dof, dtype=np.float64)
        for j in range(self.dof):
            joints_deg[j] = angles_deg[j] * self.scale[j] + self.offset_rad[j]
        
        joints_deg[4], joints_deg[5] = joints_deg[5], joints_deg[4] #swap j5 and j6
        # 根据CR5的实际关节方向可能需要调整符号
        joints_deg[1] = -joints_deg[1]  # 如果第二个关节需要反向
        
        return joints_deg

    def get_current_joints(self):
        """获取当前关节角度"""
        if self.current_actual is not None:
            # 尝试获取关节角度
            try:
                # 使用GetAngle命令获取当前关节角度
                angle_response = self.dashboard.GetAngle()
                joints_deg = self.extract_num(angle_response)
                return joints_deg
            except Exception:
                pass
        return [0.0] * 6

    def get_current_pose(self):
        """获取当前末端位姿"""
        if self.current_actual is not None:
            return self.current_actual.tolist()
        return [0.0] * 6
    
    def extract_num(self, string): # CR5返回的是字符形式，转成数字
        # 从字符串中提取浮点数, 并返回一个数组形式
        try:
            start = string.find('{') + 1
            end = string.find('}')
            sub_str = string[start:end]
            lst = list(map(float, sub_str.split(',')))
            num = np.array(lst, dtype=np.float32)
            return num
        except Exception:
            raise Exception("无法提取数字")
    def close(self):
        """关闭连接"""
        try:
            if hasattr(self, 'dashboard'):
                self.dashboard.close()
            if hasattr(self, 'move'):
                self.move.close()
            if hasattr(self, 'feed'):
                self.feed.close()
        except Exception:
            pass

def set_local_ip(interface="eno1", ip="192.168.5.10", netmask="24"):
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
    
    # 初始化 CR5 控制器
    cr5 = CR5Controller(args.ip)

    # 初始化数据记录器 (如果开启)
    recorder = None
    if args.record:
        print("[Main] 正在初始化数据采集器...")
        recorder = DataRecorder()

    # 启动后台读取线程
    t_reader = threading.Thread(target=reader.read_loop, kwargs={"hz": args.hz}, daemon=True)
    t_reader.start()

    print("\n" + "="*50)
    print("CR5 遥操作工作流已就绪！")
    print("操作指令：")
    print("  1. 默认状态：处于遥操作模式，但不录制。")
    print("  2. 开始录制：在终端按下 [ENTER] 键开始下一段 Demo 采集。")
    print("  3. 结束录制：再次按下 [ENTER] 键停止当前 Demo，并命令机器人自动回原点 (Home)。")
    print("  4. 退出程序：按下 [Ctrl+C]。")
    print("="*50 + "\n")

    demo_count = 0
    try:
        dt = 1.0 / args.hz
        while True:
            # 模式 1：等待用户开始录制
            if recorder and not recorder.recording:
                print(f"--- [等待中] 按下 [ENTER] 开始录制 demo_{demo_count} ---")
                sys.stdin.readline()
                recorder.start_recording(demo_index=demo_count)
                print(f">>> [录制中]正在采集 demo_{demo_count}... 按下 [ENTER] 停止录制并回原点")

            start_time = time.time()
            
            # 获取 uarm 舵机的当前角度（弧度）
            uarm_angles = reader.get_angles()
            print(f"[CR5] 当前舵机角度: {uarm_angles}")
            
            # 发送控制指令到 CR5
            cr5.move_to_joints(uarm_angles)
            
            # 数据录制 (仅在录制状态)
            if recorder and recorder.recording:
                try:
                    current_joints = cr5.get_current_joints()
                    current_pose = cr5.get_current_pose()
                    # 动作拼接：关节 (6) + 夹爪角度 (index 6) = 7维
                    full_action = list(uarm_angles[:6]) + [uarm_angles[6] if len(uarm_angles) > 6 else 0.0]
                    
                    threading.Thread(target=recorder.record_frame, 
                                   args=(full_action, current_joints, current_pose), 
                                   daemon=True).start()
                except Exception as e:
                    print(f"Recording frame error: {e}")

                # 检查是否按下 ENTER 停止录制 (非阻塞检测)
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline() # 消耗掉输入
                    recorder.stop_recording()
                    print(f"--- [结束] demo_{demo_count} 已保存。机器人正在自动复位... ---")
                    cr5.reset_to_home(wait=True)
                    demo_count += 1

            # 控制频率
            elapsed = time.time() - start_time
            if elapsed < dt:
                time.sleep(dt - elapsed)
                
    except KeyboardInterrupt:
        print("\n\n[Main] 检测到中断信号 (Ctrl+C).")
        if recorder and recorder.recording:
            print("[Main] 正在舍弃当前未完成的 Demo，仅保留之前已保存的完整片段...")
            recorder.stop_recording(save=False)
    finally:
        if recorder:
            recorder.close()
        reader.stop()
        cr5.close()
        print("[Main] 程序已完全退出。")

    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='uarm 遥操作控制 Dobot CR5 机器人')
    parser.add_argument('--ip', type=str, default='192.168.5.1', help='CR5 机器人的 IP 地址')
    parser.add_argument('--port', type=str, default='/dev/ttyUSB0', help='uarm 串口端口')
    parser.add_argument('--hz', type=int, default=150, help='控制频率')
    parser.add_argument('--record', action='store_true', help='是否开启数据采集')
    args = parser.parse_args()
    set_local_ip()
    main(args)