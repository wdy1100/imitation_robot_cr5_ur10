import urx
import time
import logging
import socket 
from urx.robotiq_two_finger_gripper import Robotiq_Two_Finger_Gripper

from urx.urrtmon import URRTMonitor

# --- 机器人与程序参数 ---
ROBOT_HOST = "192.168.1.1" # 请替换为您的机器人IP
ACCELERATION = 0.8
FAST_VEL = 0.6
SLOW_VEL = 0.1
APPROACH_DISTANCE = 0.15 # 接近/撤离的距离 (米)

# --- 坐标定义 (Python 元组格式) ---
home_pose = (0.419, -0.213, 0.680, 2.321, 2.157, -0.009)
pick_pose = (0.51774, -0.2545, 0.2731, 2.321, 2.157, -0.009) 
place_pose = (0.5712, -0.08067, 0.2864, 2.066, 2.400, -0.017)

# --- 动态计算接近点 ---
pick_approach_pose = list(pick_pose)
pick_approach_pose[2] += APPROACH_DISTANCE # Z轴抬高

place_approach_pose = list(place_pose)
place_approach_pose[2] += APPROACH_DISTANCE # Z轴抬高


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    
    print("--- 优化版 UR 拾取与放置程序 (urx 交互模式) ---")
    
    rob = None
    try:
        # ---------------------------------------------------------
        # 修复点 1: 添加 urFirm 参数
        # ---------------------------------------------------------
        # use_rt=True: 启用实时数据 (30003端口)
        # urFirm=3.0: 指定固件版本 (对于CB3系列的UR10，通常设为3.0或3.1即可)
        print(f"正在连接到机器人: {ROBOT_HOST}...")
        rob = urx.Robot(ROBOT_HOST, use_rt=True, urFirm=3.1)
        
        # 3. 初始化 Robotiq 夹爪对象
        print("正在初始化 Robotiq 夹爪...")
        grip = Robotiq_Two_Finger_Gripper(rob)
        
        print("任务开始：")
        
        # --- 抓取流程 ---
        print("  1. 张开夹爪...")
        grip.open_gripper() 
    
        # ---------------------------------------------------------
        # 修复点 2: 修改参数名 a -> acc, v -> vel
        # ---------------------------------------------------------
        print(f"  2. 移动到 '抓取接近点': {pick_approach_pose}")
        rob.movel(pick_approach_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        print(f"  3. 缓慢移动到 '抓取点': {pick_pose}")
        rob.movel(pick_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        print("  4. 闭合夹爪...")
        grip.close_gripper() 
        
        print("  5. 抓取完成。")
        
        # --- 6. 获取TCP力并打印到终端 ---
        # 注意：首次调用可能需要极短时间等待数据同步
        time.sleep(0.1) 
        rob.rtmon.fresh_new_data()  # 强制接收最新数据

        force_data = rob.get_tcp_force(wait=True)
    # joint_current = rob.get_joint_currrent(wait=True)  # 可选：确保数据最新
    # print(f"  抓取后的关节电流反馈 (J1, J2, J3, J4, J5, J6):")
    # print(f"  {joint_current}")

        print("\n" + "="*50)
        print(f"  抓取后的工具力反馈 (Fx, Fy, Fz, Rx, Ry, Rz):")
        print(f"  {force_data}")
        print("="*50 + "\n")
        
        # --- 撤离与放置流程 ---
        print(f"  7. 撤离到 '抓取接近点': {pick_approach_pose}")
        rob.movel(pick_approach_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        print(f"  8. 移动到 '放置接近点': {place_approach_pose}")
        rob.movel(place_approach_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        print(f"  9. 缓慢移动到 '放置点': {place_pose}")
        rob.movel(place_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        print("  10. 张开夹爪，释放物体...")
        grip.open_gripper()
        
        print(f"  11. 撤离到 '放置接近点': {place_approach_pose}")
        rob.movel(place_approach_pose, acc=ACCELERATION, vel=SLOW_VEL)
        
        print(f"  12. 移动回 'Home点': {home_pose}")
        rob.movel(home_pose, acc=ACCELERATION, vel=FAST_VEL)
        
        # print("\n--- 任务全部完成 ---")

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
        if rob:
            rob.close()
            print("与机器人的连接已关闭。")