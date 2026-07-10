#!/usr/bin/env python3
"""
双相机实时显示程序 - 同时显示MechMind相机和RealSense相机的彩色图像

功能：
- 连接并初始化MechMind相机（工业相机）
- 连接并初始化RealSense相机（深度相机）
- 实时获取两个相机的彩色图像
- 在同一个窗口中并排显示两个图像
- 支持按'q'键退出程序
- 包含完整的错误处理和资源清理
"""

import cv2
import numpy as np
import sys
import time

# RealSense 相机导入
try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    print("警告: 未安装 pyrealsense2，RealSense 相机功能将不可用")
    REALSENSE_AVAILABLE = False

# MechMind 相机导入
try:
    from mecheye.shared import *
    from mecheye.area_scan_3d_camera import *
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    MECHMIND_AVAILABLE = True
except ImportError:
    print("警告: 未安装 mecheye SDK，MechMind 相机功能将不可用")
    MECHMIND_AVAILABLE = False


class DualCameraViewer:
    def __init__(self, realsense_width=640, realsense_height=480, realsense_fps=30):
        """
        初始化双相机查看器
        
        Args:
            realsense_width (int): RealSense 相机宽度
            realsense_height (int): RealSense 相机高度  
            realsense_fps (int): RealSense 相机帧率
        """
        self.realsense_width = realsense_width
        self.realsense_height = realsense_height
        self.realsense_fps = realsense_fps
        
        # 相机对象
        self.realsense_pipeline = None
        self.mechmind_camera = None
        
        # 图像缓存
        self.realsense_frame = None
        self.mechmind_frame = None
        
        # 状态标志
        self.realsense_connected = False
        self.mechmind_connected = False
        
    def initialize_realsense(self):
        """初始化RealSense相机"""
        if not REALSENSE_AVAILABLE:
            print("RealSense 相机初始化跳过 - 依赖库未安装")
            return False
            
        try:
            self.realsense_pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(
                rs.stream.color,
                self.realsense_width,
                self.realsense_height,
                rs.format.bgr8,
                self.realsense_fps
            )
            
            self.realsense_pipeline.start(config)
            self.realsense_connected = True
            print(f"RealSense 相机初始化成功! ({self.realsense_width}x{self.realsense_height}@{self.realsense_fps}fps)")
            return True
            
        except Exception as e:
            print(f"RealSense 相机初始化失败: {e}")
            return False
    
    def initialize_mechmind(self):
        """初始化MechMind相机"""
        if not MECHMIND_AVAILABLE:
            print("MechMind 相机初始化跳过 - 依赖库未安装")
            return False
            
        try:
            self.mechmind_camera = Camera()
            if find_and_connect(self.mechmind_camera):
                self.mechmind_connected = True
                print("MechMind 相机初始化成功!")
                return True
            else:
                print("MechMind 相机连接失败 - 未找到可用相机")
                return False
                
        except Exception as e:
            print(f"MechMind 相机初始化失败: {e}")
            return False
    
    def get_realsense_frame(self):
        """获取RealSense彩色帧"""
        if not self.realsense_connected:
            return None
            
        try:
            frames = self.realsense_pipeline.wait_for_frames(timeout_ms=1000)
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                return None
                
            frame = np.asanyarray(color_frame.get_data())
            return frame
            
        except Exception as e:
            print(f"获取RealSense帧失败: {e}")
            return None
    
    def get_mechmind_frame(self):
        """获取MechMind彩色帧"""
        if not self.mechmind_connected:
            return None
            
        try:
            frame_2d = Frame2D()
            error_code = self.mechmind_camera.capture_2d(frame_2d)
            
            if error_code != ErrorStatus.OK:
                print(f"MechMind 相机捕获失败: {error_code}")
                return None
            
            # 根据颜色类型获取图像
            if frame_2d.color_type() == ColorTypeOf2DCamera_Color:
                image2d = frame_2d.get_color_image()
                is_grayscale = False
            elif frame_2d.color_type() == ColorTypeOf2DCamera_Monochrome:
                image2d = frame_2d.get_gray_scale_image()
                is_grayscale = True
            else:
                print(f"未知的图像类型: {frame_2d.color_type()}")
                return None
            
            # 获取原始图像数据
            original_data = image2d.data()
            
            # 转换为RGB格式（如果需要）
            if is_grayscale and len(original_data.shape) == 2:
                rgb_data = cv2.cvtColor(original_data, cv2.COLOR_GRAY2RGB)
            else:
                rgb_data = original_data
                
            return rgb_data
            
        except Exception as e:
            print(f"获取MechMind帧失败: {e}")
            return None
    
    def create_display_frame(self, realsense_img, mechmind_img):
        """创建并排显示的组合图像"""
        # 创建黑色背景
        display_height = max(
            realsense_img.shape[0] if realsense_img is not None else 0,
            mechmind_img.shape[0] if mechmind_img is not None else 0,
            480  # 最小高度
        )
        display_width = 0
        
        # 计算显示区域宽度
        if realsense_img is not None:
            display_width += realsense_img.shape[1]
        if mechmind_img is not None:
            display_width += mechmind_img.shape[1]
            
        if display_width == 0:
            return np.zeros((display_height, 640, 3), dtype=np.uint8)
            
        # 创建组合图像
        combined_img = np.zeros((display_height, display_width, 3), dtype=np.uint8)
        
        current_x = 0
        
        # 添加RealSense图像
        if realsense_img is not None:
            h, w = realsense_img.shape[:2]
            y_offset = (display_height - h) // 2
            if len(realsense_img.shape) == 2:
                combined_img[y_offset:y_offset+h, current_x:current_x+w] = cv2.cvtColor(realsense_img, cv2.COLOR_GRAY2BGR)
            else:
                combined_img[y_offset:y_offset+h, current_x:current_x+w] = realsense_img
            current_x += w
            
        # 添加MechMind图像
        if mechmind_img is not None:
            h, w = mechmind_img.shape[:2]
            y_offset = (display_height - h) // 2
            if len(mechmind_img.shape) == 2:
                combined_img[y_offset:y_offset+h, current_x:current_x+w] = cv2.cvtColor(mechmind_img, cv2.COLOR_GRAY2BGR)
            else:
                combined_img[y_offset:y_offset+h, current_x:current_x+w] = mechmind_img
                
        return combined_img
    
    def add_status_text(self, img, realsense_status, mechmind_status):
        """在图像上添加状态文本"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # RealSense 状态
        if realsense_status:
            cv2.putText(img, "RealSense: OK", (10, 30), font, font_scale, (0, 255, 0), thickness)
        else:
            cv2.putText(img, "RealSense: ERROR", (10, 30), font, font_scale, (0, 0, 255), thickness)
            
        # MechMind 状态
        text_width = img.shape[1] // 2 if img.shape[1] > 640 else 320
        if mechmind_status:
            cv2.putText(img, "MechMind: OK", (text_width, 30), font, font_scale, (0, 255, 0), thickness)
        else:
            cv2.putText(img, "MechMind: ERROR", (text_width, 30), font, font_scale, (0, 0, 255), thickness)
            
        # 控制提示
        cv2.putText(img, "Press 'q' to quit", (10, img.shape[0] - 10), font, font_scale, (255, 255, 255), 1)
        
        return img
    
    def run(self):
        """运行双相机显示循环"""
        print("正在初始化相机...")
        
        # 初始化相机
        realsense_ok = self.initialize_realsense()
        mechmind_ok = self.initialize_mechmind()
        
        if not realsense_ok and not mechmind_ok:
            print("错误: 两个相机都无法初始化，程序退出。")
            self.cleanup()
            return
            
        print("开始实时显示双相机图像...")
        print("按 'q' 键退出程序")
        print("按 's' 键保存当前帧")
        
        try:
            frame_count = 0
            start_time = time.time()
            
            while True:
                # 获取两个相机的帧
                self.realsense_frame = self.get_realsense_frame()
                self.mechmind_frame = self.get_mechmind_frame()
                
                # 创建组合显示图像
                display_img = self.create_display_frame(self.realsense_frame, self.mechmind_frame)
                display_img = self.add_status_text(display_img, 
                                                 self.realsense_frame is not None, 
                                                 self.mechmind_frame is not None)
                
                # 显示图像
                cv2.imshow('Dual Camera Viewer - RealSense & MechMind', display_img)
                
                # 处理按键事件
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户按下了 'q' 键，程序退出。")
                    break
                elif key == ord('s'):
                    # 保存当前帧
                    timestamp = int(time.time())
                    if self.realsense_frame is not None:
                        cv2.imwrite(f"realsense_frame_{timestamp}.png", self.realsense_frame)
                        print(f"已保存 RealSense 帧: realsense_frame_{timestamp}.png")
                    if self.mechmind_frame is not None:
                        cv2.imwrite(f"mechmind_frame_{timestamp}.png", self.mechmind_frame)
                        print(f"已保存 MechMind 帧: mechmind_frame_{timestamp}.png")
                
                frame_count += 1
                if frame_count % 30 == 0:  # 每30帧打印一次FPS
                    elapsed = time.time() - start_time
                    if elapsed > 0:
                        fps = frame_count / elapsed
                        print(f"当前FPS: {fps:.1f}")
                        
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行时发生错误: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        # 关闭RealSense相机
        if self.realsense_pipeline:
            self.realsense_pipeline.stop()
            print("RealSense 相机已停止")
            
        # 关闭MechMind相机
        if self.mechmind_camera:
            self.mechmind_camera.disconnect()
            print("MechMind 相机已断开连接")
            
        # 关闭所有OpenCV窗口
        cv2.destroyAllWindows()
        print("所有窗口已关闭")


def main():
    """主函数"""
    # 创建双相机查看器实例
    viewer = DualCameraViewer(
        realsense_width=640,
        realsense_height=480,
        realsense_fps=30
    )
    
    # 运行程序
    viewer.run()


if __name__ == "__main__":
    main()