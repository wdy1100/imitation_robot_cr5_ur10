"""
MechMind Camera Real Data Capture Tool

Features:
  1. High-performance camera preview with independent capture thread
  2. Capture depth map + RGB image + intrinsic parameters
  3. Compute geometric features (normals, curvature, depth discontinuity)
  4. Save raw data in organized format
  5. Save camera direct point cloud (textured) for quality comparison

Output format:
  - depth.npy: (H, W) float32 depth map (in meters)
  - rgb.png: RGB image
  - intrinsics.json: camera intrinsic parameters
  - valid_mask.npy: (H, W) valid points mask
  - normals.npy: (H, W, 3) normals
  - curvature.npy: (H, W) curvature
  - depth_diff.npy: (H, W) depth discontinuity
  - point_cloud.ply: Point cloud from depth map back-projection (for comparison)
  - point_cloud_camera.ply: Camera direct output textured point cloud

Usage:
  conda activate u-arm
  python capture_real_data.py --output ../assets/real_data_raw --count 20

Dependencies:
  - MechEyeAPI
  - opencv-python
  - numpy
  - open3d
"""
import os
import sys
import json
import argparse
import time
import threading
import numpy as np
import cv2

os.environ['QT_QPA_PLATFORM'] = 'xcb'
cv2.ocl.setUseOpenCL(False)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featured_post_process import (
    compute_normals_organized,
    compute_curvature,
    compute_depth_discontinuity,
    generate_organized_pcd
)

DEPTH_SCALE = 1000.0


def set_local_ip(interface="eno1", ip="192.168.1.31", netmask="24"):
    """Set network interface IP for MechMind camera"""
    try:
        import subprocess
        cmd_check = f"ip addr show {interface} | grep 'inet '"
        result = subprocess.run(cmd_check, shell=True, capture_output=True, text=True)
        if ip in result.stdout:
            print(f"IP already set to {ip}")
            return True
        cmd = f"sudo ip addr flush dev {interface} && sudo ip addr add {ip}/{netmask} dev {interface}"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            print(f"Failed to set IP: {result.stderr}")
            return False
        print(f"IP set to {ip}")
        return True
    except Exception as e:
        print(f"IP setup error: {e}")
        return False


def connect_camera():
    """Connect to MechMind camera"""
    try:
        from mecheye.area_scan_3d_camera import Camera
        from mecheye.area_scan_3d_camera_utils import find_and_connect
        
        camera = Camera()
        if find_and_connect(camera):
            print("Camera connected successfully")
            return camera
        else:
            print("Failed to find or connect to camera")
            return None
    except ImportError:
        print("Error: MechEyeAPI not installed")
        print("  pip install MechEyeApi")
        return None
    except Exception as e:
        print(f"Camera connection failed: {e}")
        return None


class CameraStream:
    """High-performance camera stream with independent capture thread"""
    
    def __init__(self, camera):
        self.camera = camera
        self._running = False
        self._thread = None
        self._latest_rgb = None
        self._latest_depth = None
        self._latest_intrinsics = None
        self._latest_frame_2d_3d = None
        self._lock = threading.Lock()
    
    def _capture_loop(self):
        """Independent thread: continuously capture frames"""
        from mecheye.area_scan_3d_camera import Frame2D, Frame3D, CameraIntrinsics, Frame2DAnd3D
        
        while self._running:
            try:
                frame2d_3d = Frame2DAnd3D()
                if not self.camera.capture_2d_and_3d(frame2d_3d).is_ok():
                    continue
                
                frame2d = frame2d_3d.frame_2d()
                frame3d = frame2d_3d.frame_3d()
                
                intrinsics = CameraIntrinsics()
                if not self.camera.get_camera_intrinsics(intrinsics).is_ok():
                    continue
                
                color_map = frame2d.get_color_image()
                rgb_img = np.zeros((color_map.height(), color_map.width(), 3), dtype=np.uint8)
                for i in range(color_map.height()):
                    for j in range(color_map.width()):
                        idx = i * color_map.width() + j
                        pixel = color_map[idx]
                        rgb_img[i, j, 0] = pixel.r
                        rgb_img[i, j, 1] = pixel.g
                        rgb_img[i, j, 2] = pixel.b
                
                depth_map = frame3d.get_depth_map()
                depth_img = np.zeros((depth_map.height(), depth_map.width()), dtype=np.float32)
                for i in range(depth_map.height()):
                    for j in range(depth_map.width()):
                        idx = i * depth_map.width() + j
                        depth_img[i, j] = depth_map[idx].z
                
                intrinsic_matrix = np.array([
                    [intrinsics.depth.camera_matrix.fx, 0.0, intrinsics.depth.camera_matrix.cx],
                    [0.0, intrinsics.depth.camera_matrix.fy, intrinsics.depth.camera_matrix.cy],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)
                
                with self._lock:
                    self._latest_rgb = rgb_img
                    self._latest_depth = depth_img
                    self._latest_intrinsics = intrinsic_matrix
                    self._latest_frame_2d_3d = frame2d_3d
            except Exception:
                pass
    
    def start(self):
        """Start capture thread"""
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        """Stop capture thread"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
    
    def get_latest_frame(self):
        """Get latest captured frame (non-blocking)"""
        with self._lock:
            if self._latest_rgb is None:
                return None, None, None, None
            return (self._latest_rgb.copy(), 
                    self._latest_depth.copy() / DEPTH_SCALE, 
                    self._latest_intrinsics.copy(),
                    self._latest_frame_2d_3d)


def compute_features(depth_img, intrinsic_matrix):
    """Compute geometric features"""
    organized_pcd, valid_mask = generate_organized_pcd(depth_img, intrinsic_matrix)
    normals = compute_normals_organized(organized_pcd, valid_mask)
    curvature = compute_curvature(normals, valid_mask, window_size=3)
    depth_diff = compute_depth_discontinuity(depth_img, valid_mask)
    return organized_pcd, valid_mask, normals, curvature, depth_diff


def run_capture(output_dir, count, set_ip=False, interface="eno1", ip="192.168.1.31", netmask="24"):
    """Main capture workflow"""
    print("=" * 60)
    print("MechMind Camera Real Data Capture")
    print("=" * 60)
    
    if set_ip:
        set_local_ip(interface, ip, netmask)
    
    camera = connect_camera()
    if camera is None:
        return
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output dir: {output_dir}")
    print(f"Capture count: {count}")
    
    stream = CameraStream(camera)
    stream.start()
    
    cv2.namedWindow("Live Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Live Preview", 1280, 960)
    
    saved_count = 0
    frame_count = 0
    fps_start = time.time()
    last_save_time = 0
    processing = False
    processing_lock = threading.Lock()
    
    print("\nLive preview started:")
    print("  Space - Capture current frame")
    print("  q - Quit")
    
    def process_and_save(depth_img, rgb_img, intrinsics, frame_dir, index):
        """Background thread: compute features and save"""
        nonlocal saved_count, processing
        try:
            organized_pcd, valid_mask, normals, curvature, depth_diff = \
                compute_features(depth_img, intrinsics)
            
            np.save(os.path.join(frame_dir, "valid_mask.npy"), valid_mask)
            np.save(os.path.join(frame_dir, "normals.npy"), normals)
            np.save(os.path.join(frame_dir, "curvature.npy"), curvature)
            np.save(os.path.join(frame_dir, "depth_diff.npy"), depth_diff)
            
            points = organized_pcd[valid_mask].reshape(-1, 3)
            colors = rgb_img[valid_mask].reshape(-1, 3) / 255.0
            
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            o3d.io.write_point_cloud(os.path.join(frame_dir, "point_cloud.ply"), pcd)
            
            valid_count = valid_mask.sum()
            print(f"  Valid points: {valid_count}")
            saved_count += 1
        except Exception as e:
            import traceback
            print(f"  Capture failed: {e}")
            traceback.print_exc()
        finally:
            with processing_lock:
                processing = False
    
    while saved_count < count:
        rgb_img, depth_img, intrinsics, frame_2d_3d = stream.get_latest_frame()
        
        if rgb_img is not None:
            display = rgb_img.copy()
            frame_count += 1
            
            if frame_count % 30 == 0:
                fps = frame_count / (time.time() - fps_start)
                cv2.putText(display, f"FPS: {fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.putText(display, f"Captured: {saved_count}/{count}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            with processing_lock:
                if processing:
                    cv2.putText(display, "PROCESSING...", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(display, "Space=Capture | q=Quit", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow("Live Preview", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            with processing_lock:
                if processing:
                    print("  Busy processing, please wait...")
                    continue
            
            current_time = time.time()
            if current_time - last_save_time < 0.5:
                print("  Please wait 0.5s between captures")
                continue
            last_save_time = current_time
            
            if depth_img is not None:
                print(f"\n[{saved_count+1}/{count}] Capturing...")
                with processing_lock:
                    processing = True
                
                frame_dir = os.path.join(output_dir, f"frame_{saved_count:04d}")
                os.makedirs(frame_dir, exist_ok=True)
                
                np.save(os.path.join(frame_dir, "depth.npy"), depth_img)
                cv2.imwrite(os.path.join(frame_dir, "rgb.png"), cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))
                
                intrinsic_data = {
                    'fx': float(intrinsics[0, 0]),
                    'fy': float(intrinsics[1, 1]),
                    'cx': float(intrinsics[0, 2]),
                    'cy': float(intrinsics[1, 2]),
                    'width': depth_img.shape[1],
                    'height': depth_img.shape[0]
                }
                with open(os.path.join(frame_dir, "intrinsics.json"), 'w') as f:
                    json.dump(intrinsic_data, f, indent=2)
                
                # from mecheye.area_scan_3d_camera import Frame2DAnd3D
                # from mecheye.shared import FileFormat_PLY
                # frame_for_save = Frame2DAnd3D()
                # if camera.capture_2d_and_3d(frame_for_save).is_ok():
                #     camera_pcd_path = os.path.join(frame_dir, "point_cloud_camera.ply")
                #     frame_for_save.save_textured_point_cloud(FileFormat_PLY, camera_pcd_path)
                #     print(f"  Saved camera direct point cloud: {camera_pcd_path}")
                # else:
                #     print("  Warning: Failed to capture camera direct point cloud")
                
                threading.Thread(
                    target=process_and_save,
                    args=(depth_img.copy(), rgb_img.copy(), intrinsics.copy(), frame_dir, saved_count),
                    daemon=True
                ).start()
        
        elif key == ord('q'):
            print("\nUser exited")
            break
    
    with processing_lock:
        while processing:
            print("  Waiting for processing to finish...")
            time.sleep(0.1)
    
    stream.stop()
    cv2.destroyWindow("Live Preview")
    camera.disconnect()
    
    print("\nCamera disconnected")
    print(f"Capture finished! Saved {saved_count} frames to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="MechMind Camera Real Data Capture")
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--count', type=int, default=10, help='Number of captures')
    parser.add_argument('--set-ip', action='store_true', help='Set network interface IP')
    parser.add_argument('--interface', type=str, default='eno1', help='Network interface name')
    parser.add_argument('--ip', type=str, default='192.168.1.31', help='Target IP')
    parser.add_argument('--netmask', type=str, default='24', help='Subnet mask')
    
    args = parser.parse_args()
    run_capture(args.output, args.count, args.set_ip, args.interface, args.ip, args.netmask)


if __name__ == '__main__':
    main()
