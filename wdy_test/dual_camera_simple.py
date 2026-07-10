#!/usr/bin/env python3
"""
简化版双相机实时显示程序
"""

import cv2
import numpy as np
import subprocess

# 尝试导入RealSense
try:
    import pyrealsense2 as rs
    has_realsense = True
except ImportError:
    has_realsense = False
    print("RealSense库未安装")

# 尝试导入MechMind
try:
    from mecheye.shared import *
    from mecheye.area_scan_3d_camera import *
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    has_mechmind = True
except ImportError:
    has_mechmind = False
    print("MechMind库未安装")


def main():
    # 初始化RealSense
    realsense_pipeline = None
    if has_realsense:
        try:
            realsense_pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            realsense_pipeline.start(config)
            print("RealSense初始化成功")
        except:
            print("RealSense初始化失败")
            realsense_pipeline = None
    
    # 初始化MechMind
    mechmind_camera = None
    if has_mechmind:
        try:
            mechmind_camera = Camera()
            if find_and_connect(mechmind_camera):
                print("MechMind初始化成功")
            else:
                print("MechMind连接失败")
                mechmind_camera = None
        except:
            print("MechMind初始化失败")
            mechmind_camera = None
    
    if not realsense_pipeline and not mechmind_camera:
        print("两个相机都无法使用，程序退出")
        return
    
    try:
        while True:
            # 获取RealSense图像
            realsense_img = None
            if realsense_pipeline:
                try:
                    frames = realsense_pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()
                    if color_frame:
                        realsense_img = np.asanyarray(color_frame.get_data())
                except:
                    pass
            
            # 获取MechMind图像
            mechmind_img = None
            if mechmind_camera:
                try:
                    frame_2d = Frame2D()
                    # 正确的错误处理方式：capture_2d返回错误状态对象
                    error_status = mechmind_camera.capture_2d(frame_2d)
                    if error_status.is_ok():
                        if frame_2d.color_type() == ColorTypeOf2DCamera_Color:
                            image2d = frame_2d.get_color_image()
                        else:
                            image2d = frame_2d.get_gray_scale_image()
                        original_data = image2d.data()
                        if len(original_data.shape) == 2:
                            mechmind_img = cv2.cvtColor(original_data, cv2.COLOR_GRAY2BGR)
                        else:
                            mechmind_img = original_data
                    else:
                        print(f"MechMind捕获图像失败: {error_status}")
                except Exception as e:
                    print(f"获取MechMind图像异常: {e}")
                
            # 创建组合图像
            if realsense_img is not None and mechmind_img is not None:
                # 调整图像大小以便并排显示
                h1, w1 = realsense_img.shape[:2]
                h2, w2 = mechmind_img.shape[:2]
                target_h = max(h1, h2)
                if h1 != target_h:
                    realsense_img = cv2.resize(realsense_img, (w1 * target_h // h1, target_h))
                if h2 != target_h:
                    mechmind_img = cv2.resize(mechmind_img, (w2 * target_h // h2, target_h))
                combined = np.hstack((realsense_img, mechmind_img))
            elif realsense_img is not None:
                combined = realsense_img
            elif mechmind_img is not None:
                combined = mechmind_img
            else:
                combined = np.zeros((480, 640, 3), dtype=np.uint8)
            
            cv2.imshow('Dual Camera Viewer', combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        if realsense_pipeline:
            realsense_pipeline.stop()
        if mechmind_camera:
            mechmind_camera.disconnect()
        cv2.destroyAllWindows()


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
    set_local_ip()
    main()