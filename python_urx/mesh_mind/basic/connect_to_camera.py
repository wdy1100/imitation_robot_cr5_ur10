# With this sample program, you can connect to a Mech-Eye Industrial 3D Camera.

import subprocess
from mecheye.shared import *
from mecheye.area_scan_3d_camera import *
from mecheye.area_scan_3d_camera_utils import *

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


class ConnectToCamera(object):
    def __init__(self):
        self.camera = Camera()

    def main(self):
        print("Discovering all available cameras...")
        camera_infos = Camera.discover_cameras()

        if len(camera_infos) == 0:
            print("No cameras found.")
            return

        # Display the information of all available cameras.
        for i in range(len(camera_infos)):
            print("Camera index :", i)
            print_camera_info(camera_infos[i])

        print("Please enter the index of the camera that you want to connect: ")
        input_index = 0

        # Enter the index of the camera to be connected and check if the index is valid.
        while True:
            input_index = input()
            if input_index.isdigit() and 0 <= int(input_index) < len(camera_infos):
                input_index = int(input_index)
                break
            print(
                "Input invalid! Please enter the index of the camera that you want to connect: ")

        error_status = self.camera.connect(camera_infos[input_index])
        if not error_status.is_ok():
            show_error(error_status)
            return

        print("Connected to the camera successfully.")

        self.camera.disconnect()
        print("Disconnected from the camera successfully.")


if __name__ == '__main__':
    set_local_ip()
    a = ConnectToCamera()
    a.main()
