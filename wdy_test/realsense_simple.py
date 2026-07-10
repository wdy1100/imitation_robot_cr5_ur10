#!/usr/bin/env python3
"""
简化版RealSense RGB图像实时显示程序
"""

import pyrealsense2 as rs
import numpy as np
import cv2


def main():
    # 配置RealSense流
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    # 启动相机
    pipeline.start(config)
    
    try:
        while True:
            # 获取帧
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
                
            # 转换并显示
            frame = np.asanyarray(color_frame.get_data())
            cv2.imshow('RealSense RGB', frame)
            
            # 按'q'退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()