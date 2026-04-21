#!/usr/bin/env python3
import argparse
import time
import signal
import sys
import os
import numpy as np

from master_reader import ServoReader
from teleop_recorder import Recorder
from dobot_adapter import DobotAdapter


class AdapterBase:
    """Subclass this to implement real robot adapters. Implement `send_command(joints_deg)`.
    `send_command` should return the slave's measured action/state (list or array).
    """
    def send_command(self, joints_deg):
        raise NotImplementedError()


class DummyAdapter(AdapterBase):
    def __init__(self):
        pass

    def send_command(self, joints_deg):
        # For testing, echo back the input as the 'action'
        # Real adapters should convert degrees to robot-specific units and send commands.
        return list(joints_deg)


stop_flag = False


def handle_sigint(signum, frame):
    global stop_flag
    stop_flag = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--hz', type=float, default=30.0)
    parser.add_argument('--save_dir', default=os.path.expanduser('~/non_ros_save'))
    parser.add_argument('--cam0', type=int, default=0)
    parser.add_argument('--cam1', type=int, default=1)
    parser.add_argument('--use_dobot', action='store_true', help='Send commands to Dobot using repository API')
    parser.add_argument('--dobot_ip', default='192.168.5.1', help='Dobot robot IP')
    parser.add_argument('--use_realsense', action='store_true', help='Use Intel RealSense D415 instead of cv2.VideoCapture')
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_sigint)

    reader = ServoReader(port=args.port, baudrate=args.baud)
    reader.start(hz=100)
    if args.use_dobot:
        try:
            adapter = DobotAdapter(ip=args.dobot_ip)
            print('[run_teleop] Using DobotAdapter ->', args.dobot_ip)
        except Exception as e:
            print('[run_teleop] Failed to create DobotAdapter:', e)
            print('[run_teleop] Falling back to DummyAdapter')
            adapter = DummyAdapter()
    else:
        adapter = DummyAdapter()
    recorder = Recorder(cam0=args.cam0, cam1=args.cam1, preview=True, use_realsense=args.use_realsense)

    dt = 1.0 / max(1.0, args.hz)
    print('[run_teleop] started. Ctrl+C to stop and save.')

    try:
        while not stop_flag:
            master = reader.get_angles()
            action = adapter.send_command(master)
            recorder.record_step(master, action)
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        ep = recorder.save_episode(args.save_dir)
        recorder.release()
        print(f'[run_teleop] saved episode to {ep}')


if __name__ == '__main__':
    # ensure module path
    sys.path.insert(0, os.path.dirname(__file__))
    main()
