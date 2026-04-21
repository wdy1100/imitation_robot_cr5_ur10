#!/usr/bin/env python3
import serial
import time
import re
import threading
import numpy as np


class ServoReader:
    """Minimal threaded servo reader for the master arm (non-ROS).
    Reads PWM via serial using the same simple protocol as project servos.
    """
    def __init__(self, port="/dev/ttyUSB0", baudrate=115200, timeout=0.1, n_servos=7):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.n_servos = n_servos
        self.zero_angles = [0.0] * n_servos
        self.current_angles = [0.0] * n_servos
        self.lock = threading.Lock()
        self._stop = True

        self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        try:
            self._init_servos()
        except Exception as e:
            print(f"[ServoReader] init warning: {e}")

    def send_command(self, cmd: str) -> str:
        self.ser.write(cmd.encode("ascii"))
        time.sleep(0.008)
        return self.ser.read_all().decode("ascii", errors="ignore")

    def pwm_to_angle(self, response_str: str, pwm_min=500, pwm_max=2500, angle_range=270):
        m = re.search(r'P(\d{4})', response_str)
        if not m:
            return None
        pwm_val = int(m.group(1))
        pwm_span = pwm_max - pwm_min
        angle = (pwm_val - pwm_min) / pwm_span * angle_range
        return angle

    def _init_servos(self):
        # try to read initial positions and set zeros
        self.send_command('#000PVER!')
        for i in range(self.n_servos):
            self.send_command('#000PCSK!')
            self.send_command(f'#{i:03d}PULK!')
            resp = self.send_command(f'#{i:03d}PRAD!')
            angle = self.pwm_to_angle(resp.strip())
            self.zero_angles[i] = angle if angle is not None else 0.0
        print('[ServoReader] servo zero calibration completed')

    def read_loop(self, hz=100):
        dt = 1.0 / max(1.0, hz)
        while not self._stop:
            new_angles = [0.0] * self.n_servos
            for i in range(self.n_servos):
                try:
                    resp = self.send_command(f'#{i:03d}PRAD!')
                    angle = self.pwm_to_angle(resp.strip())
                    if angle is not None:
                        new_angles[i] = angle - self.zero_angles[i]
                except Exception:
                    pass
            with self.lock:
                self.current_angles = new_angles
            time.sleep(dt)

    def start(self, hz=100):
        if not self._stop:
            return
        self._stop = False
        self._thread = threading.Thread(target=self.read_loop, args=(hz,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        try:
            if hasattr(self, '_thread'):
                self._thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass

    def get_angles(self):
        with self.lock:
            return list(self.current_angles)


if __name__ == '__main__':
    # quick demo: print angles
    r = ServoReader()
    r.start(hz=20)
    try:
        while True:
            print(r.get_angles())
            time.sleep(0.2)
    except KeyboardInterrupt:
        r.stop()
