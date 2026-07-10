import urx
import time
import logging
import textwrap

# ... (参数和坐标定义保持不变) ...
ROBOT_HOST = "192.168.1.1"
ACCELERATION = 0.8
FAST_VEL = 0.6
SLOW_VEL = 0.1
APPROACH_DISTANCE = 0.15

home_pose = (0.419, -0.213, 0.680, 2.321, 2.157, -0.009)
pick_pose = (0.51774, -0.2545, 0.2731, 2.321, 2.157, -0.009) 
place_pose = (0.5712, -0.08067, 0.2864, 2.066, 2.400, -0.017)

def pose_to_str(pose):
    return f"p[{pose[0]}, {pose[1]}, {pose[2]}, {pose[3]}, {pose[4]}, {pose[5]}]"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("--- UR机械臂拾取与放置程序 (最终健壮版) ---")
    print("\n" + "="*50)
    print("⚠️ 关键前置步骤：")
    print("1. 请确保机器人已经上电并初始化。")
    print("2. 在示教器的PolyScope中，手动加载并运行一次任何包含Robotiq夹爪节点的简单程序。")
    print("   (例如，只包含一个'激活夹爪'节点的程序)")
    print("3. 这个操作是为了'唤醒'夹爪的后台服务。")
    print("4. 完成后，不要重启机器人，然后按Enter键继续运行此Python脚本。")
    print("="*50 + "\n")
    input("请按Enter键开始...")

    rob = None
    try:
        rob = urx.Robot(ROBOT_HOST)
        
        pick_approach_pose = list(pick_pose)
        pick_approach_pose[2] += APPROACH_DISTANCE
        
        place_approach_pose = list(place_pose)
        place_approach_pose[2] += APPROACH_DISTANCE
        
        print("正在构建最终的URScript脚本...")
        
        # 将所有指令直接放在一个顶层脚本中
        script = f"""
        def run_pick_and_place():
            # --- 1. 连接并激活夹爪 ---
            socket_open("127.0.0.1", 63352, "gripper_socket")
            socket_set_var("ACT", 1, "gripper_socket")
            socket_set_var("GTO", 1, "gripper_socket")
            sleep(1.5) # 等待激活完成
            
            # --- 2. 开始任务，先张开夹爪 ---
            socket_set_var("POS", 0, "gripper_socket") # 张开
            sleep(1.5)

            # --- 3. 抓取流程 ---
            movel({pose_to_str(pick_approach_pose)}, a={ACCELERATION}, v={FAST_VEL})
            movel({pose_to_str(pick_pose)}, a={ACCELERATION}, v={SLOW_VEL})
            socket_set_var("POS", 255, "gripper_socket") # 闭合
            sleep(1.5)

            # --- 4. 撤离 ---
            movel({pose_to_str(pick_approach_pose)}, a={ACCELERATION}, v={SLOW_VEL})

            # --- 5. 放置流程 ---
            movel({pose_to_str(place_approach_pose)}, a={ACCELERATION}, v={FAST_VEL})
            movel({pose_to_str(place_pose)}, a={ACCELERATION}, v={SLOW_VEL})
            socket_set_var("POS", 0, "gripper_socket") # 张开
            sleep(1.5)


            # --- 6. 撤离并回家 ---
            movel({pose_to_str(place_approach_pose)}, a={ACCELERATION}, v={SLOW_VEL})
            movel({pose_to_str(home_pose)}, a={ACCELERATION}, v={FAST_VEL})

            # --- 7. 清理 ---
            socket_close("gripper_socket")
        end
        """
        
        # 使用textwrap.dedent来确保脚本没有多余的前导空格
        clean_script = textwrap.dedent(script)
        
        print("脚本构建完成，发送给机器人执行...")
        rob.send_program(clean_script)
        
        print("任务正在机器人上执行，请等待...")
        time.sleep(35)
        
        print("任务完成！")


    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        if rob:
            rob.close()
            print("与机器人的连接已关闭。")