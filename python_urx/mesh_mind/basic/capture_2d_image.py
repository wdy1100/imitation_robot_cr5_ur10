# With this sample, you can obtain and save the 2D image.

import cv2
import subprocess
import numpy as np

from mecheye.shared import *
from mecheye.area_scan_3d_camera import *
from mecheye.area_scan_3d_camera_utils import find_and_connect

def set_local_ip(interface="eno1", ip="192.168.1.31", netmask="24"):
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


class Capture2DImage(object):
    def __init__(self):
        self.camera = Camera()

    def convert_to_rgb_for_model(self, image_data, is_grayscale):
        """
        将图像数据转换为3通道RGB格式，用于预训练模型输入
        
        Args:
            image_data: 原始图像数据 (numpy array)
            is_grayscale: 是否为灰度图
            
        Returns:
            rgb_data: 3通道RGB格式的图像数据
        """
        if is_grayscale:
            # 灰度图转RGB：复制单通道到3个通道
            if len(image_data.shape) == 2:
                # 单通道灰度图 (H, W) -> (H, W, 3)
                rgb_data = cv2.cvtColor(image_data, cv2.COLOR_GRAY2RGB)
            else:
                # 已经是多通道，直接使用
                rgb_data = image_data
        else:
            # 彩色图，确保是RGB格式
            if len(image_data.shape) == 3 and image_data.shape[2] == 3:
                rgb_data = image_data
            elif len(image_data.shape) == 2:
                # 意外的单通道彩色图
                rgb_data = cv2.cvtColor(image_data, cv2.COLOR_GRAY2RGB)
            else:
                rgb_data = image_data
                
        return rgb_data

    def capture_2d_image(self):
        frame_2d = Frame2D()
        show_error(self.camera.capture_2d(frame_2d))
        
        # 根据颜色类型获取对应的图像对象
        if frame_2d.color_type() == ColorTypeOf2DCamera_Monochrome:
            image2d = frame_2d.get_gray_scale_image()
            is_grayscale = True
            channels = 1
        elif frame_2d.color_type() == ColorTypeOf2DCamera_Color:
            image2d = frame_2d.get_color_image()
            is_grayscale = False
            channels = 3
        else:
            print(f"未知的图像类型: {frame_2d.color_type()}")
            return

        # 获取原始图像数据
        original_data = image2d.data()
        height = image2d.height()
        width = image2d.width()
        
        # 转换为RGB格式用于模型输入
        rgb_data = self.convert_to_rgb_for_model(original_data, is_grayscale)
        
        # 显示图像信息
        print("=" * 50)
        print("图像维度信息:")
        print(f"  原始宽度: {width} pixels")
        print(f"  原始高度: {height} pixels")
        print(f"  原始通道数: {channels}")
        print(f"  原始形状: {original_data.shape}")
        print(f"  RGB形状 (用于模型): {rgb_data.shape}")
        print(f"  数据类型: {original_data.dtype}")
        print("=" * 50)

        # 保存原始图像和RGB版本
        cv2.imwrite("2DImage_original.png", original_data)
        cv2.imwrite("2DImage_rgb_for_model.png", rgb_data)
        print("已保存原始图像: 2DImage_original.png")
        print("已保存RGB图像 (用于预训练模型): 2DImage_rgb_for_model.png")

    def main(self):
        if find_and_connect(self.camera):
            self.capture_2d_image()
            self.camera.disconnect()
            print("Disconnected from the camera successfully.")


if __name__ == '__main__':
    set_local_ip()
    a = Capture2DImage()
    a.main()