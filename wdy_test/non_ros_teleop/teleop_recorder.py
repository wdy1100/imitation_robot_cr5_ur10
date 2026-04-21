#!/usr/bin/env python3
import cv2
import os
import time
import numpy as np
from threading import Lock

# Optional RealSense support
try:
    import pyrealsense2 as rs
    _HAS_RS = True
except Exception:
    _HAS_RS = False


class Recorder:
    """Simple recorder: captures frames from two cameras, saves state/action history.
    Saves episodes as directory with numbered images and a compressed npz for arrays.
    """
    def __init__(self, cam0=0, cam1=1, preview=True, use_realsense=False, rs_width=640, rs_height=480):
        self.cam0 = cam0
        self.cam1 = cam1
        self.preview = preview
        self.use_realsense = use_realsense and _HAS_RS
        self.rs_width = rs_width
        self.rs_height = rs_height

        if self.use_realsense:
            self._rs_pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.rs_width, self.rs_height, rs.format.bgr8, 30)
            cfg.enable_stream(rs.stream.depth, self.rs_width, self.rs_height, rs.format.z16, 30)
            self._rs_pipeline.start(cfg)
            self.cap0 = None
            self.cap1 = None
        else:
            self.cap0 = cv2.VideoCapture(cam0)
            self.cap1 = cv2.VideoCapture(cam1)
        self.lock = Lock()

        self.episode = []  # list of dicts: {image0, image1, state, action, t}

    def record_step(self, state, action):
        if self.use_realsense:
            frames = self._rs_pipeline.wait_for_frames(timeout_ms=500)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color:
                return False
            frame0 = np.asanyarray(color.get_data())
            # encode depth as visualization for preview and saving (optional)
            if depth:
                depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(np.asanyarray(depth.get_data()), alpha=0.03), cv2.COLORMAP_JET)
            else:
                depth_colormap = np.zeros_like(frame0)
            frame1 = depth_colormap
        else:
            ret0, frame0 = self.cap0.read()
            ret1, frame1 = self.cap1.read()
            if not ret0 or not ret1:
                # skip if cameras not ready
                return False
        with self.lock:
            self.episode.append({
                'image0': cv2.imencode('.jpg', frame0)[1].tobytes(),
                'image1': cv2.imencode('.jpg', frame1)[1].tobytes(),
                'state': np.array(state, dtype=np.float32),
                'action': np.array(action, dtype=np.float32),
                't': time.time()
            })
        if self.preview:
            cv2.imshow('cam0', frame0)
            cv2.imshow('cam1', frame1)
            cv2.waitKey(1)
        return True

    def save_episode(self, save_root, episode_id=None):
        os.makedirs(save_root, exist_ok=True)
        if episode_id is None:
            existing = [d for d in os.listdir(save_root) if d.startswith('episode_')]
            nums = [int(d.split('_')[-1]) for d in existing if d.split('_')[-1].isdigit()]
            episode_id = max(nums, default=0) + 1

        ep_dir = os.path.join(save_root, f'episode_{episode_id}')
        os.makedirs(ep_dir, exist_ok=True)

        meta = []
        with self.lock:
            for i, step in enumerate(self.episode):
                img0_path = os.path.join(ep_dir, f'{i:06d}_0.jpg')
                img1_path = os.path.join(ep_dir, f'{i:06d}_1.jpg')
                with open(img0_path, 'wb') as f:
                    f.write(step['image0'])
                with open(img1_path, 'wb') as f:
                    f.write(step['image1'])
                meta.append((step['t'], step['state'].tolist(), step['action'].tolist()))

        # save metadata and arrays
        np.savez_compressed(os.path.join(ep_dir, 'meta.npz'), meta=meta)
        print(f'[Recorder] Saved episode {episode_id} to {ep_dir}')
        # clear buffer
        with self.lock:
            self.episode = []
        return ep_dir

    def release(self):
        try:
            if self.cap0 is not None:
                self.cap0.release()
        except Exception:
            pass
        try:
            if self.cap1 is not None:
                self.cap1.release()
        except Exception:
            pass
        if self.use_realsense and _HAS_RS:
            try:
                self._rs_pipeline.stop()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == '__main__':
    r = Recorder(0, 1)
    try:
        for _ in range(100):
            r.record_step([0]*7, [0]*7)
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        r.save_episode('/tmp/non_ros_save')
        r.release()
