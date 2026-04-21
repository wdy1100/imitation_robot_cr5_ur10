#!/usr/bin/env python3
import os
import sys
import time
import numpy as np

# Try to import Dobot API from repository
_api_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'uarm', 'scripts', 'Follower_Arm', 'Dobot'))
if _api_dir not in sys.path:
    sys.path.insert(0, _api_dir)
try:
    from api import Bestman_Real_CR5
except Exception as e:
    Bestman_Real_CR5 = None


class DobotAdapter:
    """Adapter that sends joint commands to the Dobot (Bestman) robot using the
    repository `api.py` Bestman_Real_CR5 class.

    Usage: adapter = DobotAdapter(ip='192.168.5.1', init_qpos=[...])
    call `send_command(master_angles)` where `master_angles` is a list-like with
    at least 6 elements (degrees). Returns the commanded joint list (deg).
    """
    def __init__(self, ip: str = '192.168.5.1', init_qpos=None, text_log=False):
        if Bestman_Real_CR5 is None:
            raise RuntimeError('Dobot API not available on PYTHONPATH')
        self.ip = ip
        self.robot = Bestman_Real_CR5(ip=self.ip, text_log=text_log)
        self.init_qpos = np.array(init_qpos if init_qpos is not None else [180, -20, -96, 62, 93, 205], dtype=float)

    def send_command(self, master_angles, t=0.05, gain=400.0):
        """Map master angles → robot joints and send a Servo command.
        master_angles: list or array with at least 6 values (degrees)
        Returns the joint angles (list) that were commanded.
        """
        arr = np.asarray(master_angles, dtype=float)
        if arr.size < 6:
            raise ValueError('master_angles must have at least 6 elements')

        # Build joint targets: simple additive mapping similar to existing servo2Dobot.py
        joint_targets = arr[:6] + self.init_qpos

        # Some robots expect sign flip for joint 2 (example in repo)
        # Keep mapping consistent with existing ROS node: flip joint 2
        joint_targets[1] = -joint_targets[1]

        # Send ServoJ (non-blocking, high-frequency)
        try:
            self.robot.move_arm_to_joint_angles_servo(joint_targets.tolist(), t=t, gain=gain)
        except Exception:
            # Fallback to blocking move if servo stream fails
            try:
                self.robot.move_arm_to_joint_angles(joint_targets.tolist(), speed_ratio=50, wait=False)
            except Exception:
                pass

        return joint_targets.tolist()

    def close(self):
        try:
            self.robot.close()
        except Exception:
            pass


if __name__ == '__main__':
    # quick smoke test — will fail if robot not on network
    try:
        a = DobotAdapter()
        print('DobotAdapter created')
        a.close()
    except Exception as e:
        print('DobotAdapter not available:', e)
