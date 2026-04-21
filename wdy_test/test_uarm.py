#!/usr/bin/env python3
"""
简单的uarm测试程序，用于验证硬件连接和角度读取
"""

import sys
import os
import time

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from ur10_teleop import ServoReader

def main():
    print("=== uarm 舵机测试程序 ===")
    
    # 尝试不同的串口
    ports = ['/dev/ttyUSB0', '/dev/ttyACM0']
    reader = None
    
    for port in ports:
        try:
            print(f"尝试连接串口: {port}")
            reader = ServoReader(port=port, baudrate=115200)
            print(f"成功连接到 {port}")
            break
        except Exception as e:
            print(f"连接 {port} 失败: {e}")
            continue
    
    if reader is None:
        print("无法连接到任何串口设备")
        return
    
    print("\n开始读取舵机角度...")
    print("移动uarm机械臂，观察角度变化")
    print("按 Ctrl+C 退出")
    
    try:
        for i in range(20):  # 读取20次
            angles = reader.get_angles()
            print(f"舵机角度 (弧度): {angles}")
            print(f"舵机角度 (度): {[round(a * 180 / 3.14159, 2) for a in angles]}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n测试结束")
    finally:
        reader.stop()

if __name__ == "__main__":
    main()