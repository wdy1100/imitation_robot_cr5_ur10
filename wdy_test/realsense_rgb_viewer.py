#!/usr/bin/env python3
"""
RealSense RGB图像实时显示程序

功能：
- 连接RealSense相机
- 读取RGB彩色图像流
- 实时显示图像
- 支持按'q'键退出程序
- 包含错误处理和资源清理
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import sys


class RealSenseRGBViewer:
    def __init__(self, width=640, height=480, fps=30):
        """
        初始化RealSense RGB查看器
        
        Args:
            width (int): 图像宽度，默认640
            height (int): 图像高度，默认480  
            fps (int): 帧率，默认30
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.config = None
        
    def initialize_camera(self):
        """初始化RealSense相机"""
        try:
            # 创建pipeline和config
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            
            # 配置RGB彩色流
            self.config.enable_stream(
                rs.stream.color, 
                self.width, 
                self.height, 
                rs.format.bgr8, 
                self.fps
            )
            
            # 启动相机
            self.pipeline.start(self.config)
            print(f"RealSense相机初始化成功！")
            print(f"分辨率: {self.width}x{self.height}, 帧率: {self.fps}fps")
            return True
            
        except Exception as e:
            print(f"RealSense相机初始化失败: {e}")
            return False
    
    def run(self):
        """运行实时显示循环"""
        if not self.initialize_camera():
            print("无法启动相机，程序退出。")
            return
            
        try:
            print("开始实时显示RGB图像...")
            print("按 'q' 键退出程序")
            
            while True:
                # 等待获取帧数据
                frames = self.pipeline.wait_for_frames()
                
                # 获取彩色帧
                color_frame = frames.get_color_frame()
                if not color_frame:
                    print("警告: 未能获取彩色帧")
                    continue
                
                # 转换为NumPy数组
                frame = np.asanyarray(color_frame.get_data())
                
                # 显示图像
                cv2.imshow('RealSense RGB Viewer', frame)
                
                # 检查退出按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户按下了 'q' 键，程序退出。")
                    break
                elif key == ord('s'):
                    # 可选：按's'保存当前帧
                    filename = f"realsense_frame_{int(cv2.getTickCount())}.png"
                    cv2.imwrite(filename, frame)
                    print(f"已保存图像: {filename}")
                    
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行时发生错误: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense相机已停止")
        
        cv2.destroyAllWindows()
        print("所有窗口已关闭")


def main():
    """主函数"""
    # 创建查看器实例（可自定义分辨率和帧率）
    viewer = RealSenseRGBViewer(width=640, height=480, fps=30)
    
    # 运行程序
    viewer.run()


if __name__ == "__main__":
    main()