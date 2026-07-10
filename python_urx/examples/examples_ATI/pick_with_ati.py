# ...existing code...
import urx
import time
import logging
import socket 
from urx.robotiq_two_finger_gripper import Robotiq_Two_Finger_Gripper

from urx.urrtmon import URRTMonitor

# 添加 NetFT 导入（如不可用，会捕获异常）
try:
    import NetFT
except Exception:
    NetFT = None
# ...existing code...
# --- 机器人与程序参数 ---
ROBOT_HOST = "192.168.1.3" # 请替换为您的机器人IP
ACCELERATION = 0.8
FAST_VEL = 0.6
SLOW_VEL = 0.1
APPROACH_DISTANCE = 0.15 # 接近/撤离的距离 (米)

# --- NetFT 传感器参数 ---
SENSOR_IP = "192.168.1.2"   # 请根据实际修改
TARE_SAMPLES = 10

# --- 坐标定义 (Python 元组格式) ---
home_pose = (0.419, -0.213, 0.680, 2.321, 2.157, -0.009)
pick_pose = (0.51774, -0.2545, 0.2731, 2.321, 2.157, -0.009) 
place_pose = (0.5712, -0.08067, 0.2864, 2.066, 2.400, -0.017)

# --- 动态计算接近点 ---
pick_approach_pose = list(pick_pose)
pick_approach_pose[2] += APPROACH_DISTANCE # Z轴抬高

place_approach_pose = list(place_pose)
place_approach_pose[2] += APPROACH_DISTANCE # Z轴抬高

# 新增：辅助函数 - 获取、格式化最新传感器数据
def read_force_sensor(sensor):
    """
    返回最新 measurement 或 None。
    measurement 格式： [fx, fy, fz, tx, ty, tz]
    保持与原示例一致：对 fz 做了缩放 (示例中 fz /= 1000000)
    """
    if sensor is None:
        return None
    try:
        meas = sensor.getMeasurement()
        if meas is None:
            return None
        fx, fy, fz, tx, ty, tz = meas
        # 保持原有示例中的 fz 缩放（如需统一单位，可调整）
        try:
            fz = fz / 1000000.0
        except Exception:
            pass
        return (fx, fy, fz, tx, ty, tz)
    except Exception:
        return None

def format_meas(meas):
    if meas is None:
        return "no data"
    fx, fy, fz, tx, ty, tz = meas
    return f"F: ({fx:.4f}, {fy:.4f}, {fz:.4f})  T: ({tx:.4f}, {ty:.4f}, {tz:.4f})"

if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    
    print("--- 优化版 UR 拾取与放置程序 (urx + NetFT 合并) ---")
    
    rob = None
    sensor = None
    try:
        # --- 初始化 NetFT 传感器（优先） ---
        if NetFT is None:
            print("Warning: NetFT 模块不可用，力传感器功能将被禁用。")
        else:
            print(f"Connecting to ATI Net F/T at {SENSOR_IP} ...")
            sensor = NetFT.Sensor(SENSOR_IP)
            sensor.sock.settimeout(2.0)
            sensor.startStreaming(handler=False)
            time.sleep(0.2)  # 给流一点时间启动
            if TARE_SAMPLES and TARE_SAMPLES > 0:
                print(f"Taring sensor ({TARE_SAMPLES} samples)...")
                meas = sensor.tare(n=TARE_SAMPLES)
                print("Tare done, mean:", meas)
            print("NetFT streaming started.")
    
        print(f"正在连接到机器人: {ROBOT_HOST}...")
        rob = urx.Robot(ROBOT_HOST, use_rt=True, urFirm=3.1)
        
        # 3. 初始化 Robotiq 夹爪对象
        # print("正在初始化 Robotiq 夹爪...")
        grip = Robotiq_Two_Finger_Gripper(rob)
        
        # print("任务开始：")
    
        # 在开始移动前，打印当前力传感器读数
        meas = read_force_sensor(sensor)
        # print("use my code:", meas)
        # meas = sensor.tare()
        print("开始运动前的力传感器读数 ->", format_meas(meas))
        
        # --- 抓取流程 ---
        # print("  1. 张开夹爪...")
        grip.open_gripper()
        # 夹爪动作后立刻读取并打印力
        meas = read_force_sensor(sensor)
        # meas = sensor.tare()
        print("夹爪张开后力 ->", format_meas(meas))
    
        # print(f"  2. 移动到 '抓取接近点': {pick_approach_pose}")
        rob.movel(pick_approach_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        # print(f"  3. 缓慢移动到 '抓取点': {pick_pose}")
        rob.movel(pick_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        # print("  4. 闭合夹爪...")
        grip.close_gripper()
        # # 夹爪动作后立刻读取并打印力
        # meas = read_force_sensor(sensor)
        # print("夹爪闭合后力 ->", format_meas(meas))
        
        # print("  5. 抓取完成。")
        
        # --- 读取工具力（UR TCP 上的力）并打印（可选） ---
        time.sleep(0.1)
        try:
            rob.rtmon.fresh_new_data()
            force_data = rob.get_tcp_force(wait=True)
            print("\n" + "="*50)
            print(f"  抓取后的工具力反馈 (Fx, Fy, Fz, Rx, Ry, Rz):")
            print(f"  {force_data}")
            print("="*50 + "\n")
        except Exception:
            pass
        
        # --- 撤离与放置流程 ---
        # print(f"  7. 撤离到 '抓取接近点': {pick_approach_pose}")
        rob.movel(pick_approach_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        # print(f"  8. 移动到 '放置接近点': {place_approach_pose}")
        rob.movel(place_approach_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        # print(f"  9. 缓慢移动到 '放置点': {place_pose}")
        rob.movel(place_pose, acc=ACCELERATION, vel=SLOW_VEL)
        time.sleep(5)
        meas = sensor.tare()
        print("夹爪wi张开前力 ->", format_meas(meas))
               
        # print("  10. 张开夹爪，释放物体...")
        grip.open_gripper()
 
        # print(f"  11. 撤离到 '放置接近点': {place_approach_pose}")
        rob.movel(place_approach_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        # print(f"  12. 移动回 'Home点': {home_pose}")
        rob.movel(home_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        # 回到初始点后，打印完整六维力传感器信息
        # meas = read_force_sensor(sensor)
        time.sleep(2.0)
        meas = sensor.tare()
        print("\n回到 Home 点，NetFT 六维力读数 ->", format_meas(meas))
        
    except urx.urrobot.RobotException as e:
        print(f"!!! 机器人控制出错: {e}")
        print("  请检查机器人是否处于急停状态，或目标点是否可达。")
    except socket.timeout:
        print(f"!!! 机器人连接超时: {ROBOT_HOST}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"!!! 发生未知错误: {e}")
    finally:
        # 关闭机器人连接
        if rob:
            rob.close()
            print("与机器人的连接已关闭。")
        # 停止 NetFT 流并关闭
        if sensor:
            try:
                sensor.stopStreaming()
            except Exception:
                pass
            print("NetFT streaming stopped.")