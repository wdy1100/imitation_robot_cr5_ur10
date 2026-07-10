#!/usr/bin/env python3
"""
RealSense相机测试程序 - 用于验证相机连接和基本功能
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import sys


def test_realsense_connection():
    """测试RealSense相机连接和可用配置"""
    print("正在检测RealSense相机...")
    
    try:
        # 创建上下文来枚举设备
        ctx = rs.context()
        devices = ctx.query_devices()
        
        if len(devices) == 0:
            print("❌ 未找到任何RealSense设备")
            return False
            
        print(f"✅ 找到 {len(devices)} 个RealSense设备:")
        for i, device in enumerate(devices):
            print(f"  设备 {i}: {device.get_info(rs.camera_info.name)}")
            print(f"    序列号: {device.get_info(rs.camera_info.serial_number)}")
            print(f"    固件版本: {device.get_info(rs.camera_info.firmware_version)}")
            
        return True
        
    except Exception as e:
        print(f"❌ 检测设备时出错: {e}")
        return False


def test_stream_configurations():
    """测试不同的流配置"""
    print("\n正在测试流配置...")
    
    # 测试的标准配置列表
    configs_to_test = [
        (640, 480, 30),
        (640, 360, 30), 
        (424, 240, 30),
        (848, 480, 30),
        (1280, 720, 30)
    ]
    
    pipeline = rs.pipeline()
    config = rs.config()
    
    for width, height, fps in configs_to_test:
        try:
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            pipeline.start(config)
            pipeline.stop()
            print(f"✅ 支持配置: {width}x{height}@{fps}fps")
            return (width, height, fps)
        except Exception as e:
            print(f"❌ 不支持配置: {width}x{height}@{fps}fps - {e}")
            config = rs.config()  # 重置配置
            
    print("❌ 所有测试配置都不支持")
    return None


def main():
    """主函数"""
    print("=" * 50)
    print("RealSense 相机诊断工具")
    print("=" * 50)
    
    # 1. 检测设备
    if not test_realsense_connection():
        print("\n请检查:")
        print("1. RealSense相机是否已正确连接")
        print("2. 是否安装了RealSense SDK")
        print("3. 是否有足够权限访问USB设备 (可能需要sudo或udev规则)")
        return
    
    # 2. 测试配置
    supported_config = test_stream_configurations()
    if not supported_config:
        return
        
    width, height, fps = supported_config
    
    # 3. 实时显示测试
    print(f"\n开始实时显示测试 ({width}x{height}@{fps}fps)...")
    print("按 'q' 键退出")
    
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    
    try:
        pipeline.start(config)
        
        frame_count = 0
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                print("警告: 获取彩色帧失败")
                continue
                
            frame = np.asanyarray(color_frame.get_data())
            cv2.imshow('RealSense Camera Test', frame)
            
            frame_count += 1
            if frame_count % 30 == 0:  # 每30帧显示一次
                print(f"✅ 正常运行中... 已捕获 {frame_count} 帧")
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"运行时错误: {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("\n测试完成!")


if __name__ == "__main__":
    main()