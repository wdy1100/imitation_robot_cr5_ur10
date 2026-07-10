#!/usr/bin/env python3
# With this sample program, you can read and visualize PLY point cloud files
# with optimal viewing angle similar to capture perspective.

import numpy as np
import open3d as o3d
import os
import argparse
from pathlib import Path

def load_ply_point_cloud(file_path):
    """
    Load PLY point cloud file using Open3D
    
    Args:
        file_path (str): Path to the PLY file
        
    Returns:
        o3d.geometry.PointCloud: Loaded point cloud object
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PLY file not found: {file_path}")
    
    print(f"Loading point cloud from: {file_path}")
    point_cloud = o3d.io.read_point_cloud(file_path)
    
    if len(point_cloud.points) == 0:
        raise ValueError("Point cloud is empty!")
    
    print(f"Loaded {len(point_cloud.points)} points")
    return point_cloud

def get_optimal_view_params(point_cloud):
    """
    Calculate optimal viewing parameters based on point cloud bounding box
    This mimics the typical capture perspective of industrial 3D cameras.
    
    Args:
        point_cloud (o3d.geometry.PointCloud): Input point cloud
        
    Returns:
        dict: Camera parameters for optimal viewing
    """
    # Get bounding box
    bbox = point_cloud.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_extent()
    
    # Calculate optimal distance based on scene size
    max_extent = np.max(extent)
    camera_distance = max_extent * 2.5  # Distance multiplier for good view
    
    # Industrial camera typical viewing angle:
    # - Looking down slightly from above (Z-axis up)
    # - Front view along Y-axis
    # - Slight elevation angle (15-30 degrees)
    
    # Camera position: elevated front view
    camera_pos = np.array([
        center[0],           # Same X as center
        center[1] - camera_distance * 0.8,  # In front of object
        center[2] + camera_distance * 0.4   # Elevated above
    ])
    
    # Look at the center of the point cloud
    look_at = center
    
    # Up vector (Z-axis up)
    up_vector = np.array([0, 0, 1])
    
    return {
        'camera_pos': camera_pos,
        'look_at': look_at,
        'up_vector': up_vector,
        'fov': 60.0  # Field of view in degrees
    }

def visualize_point_cloud(point_cloud, view_params=None, window_name="Point Cloud Viewer"):
    """
    Visualize point cloud with optimal viewing angle
    
    Args:
        point_cloud (o3d.geometry.PointCloud): Point cloud to visualize
        view_params (dict): Optional custom view parameters
        window_name (str): Window title
    """
    # Create visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1280, height=720)
    
    # Add point cloud
    vis.add_geometry(point_cloud)
    
    # Set optimal view
    ctr = vis.get_view_control()
    
    if view_params is None:
        view_params = get_optimal_view_params(point_cloud)
    
    # Set camera parameters
    ctr.set_lookat(view_params['look_at'])
    ctr.set_up(view_params['up_vector'])
    ctr.set_front(view_params['camera_pos'] - view_params['look_at'])
    ctr.set_zoom(0.8)  # Adjust zoom level
    
    # Improve rendering quality
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])  # Dark background
    opt.point_size = 2.0  # Point size
    opt.show_coordinate_frame = True  # Show coordinate axes
    
    print("Point cloud visualization started.")
    print("Controls:")
    print("  - Mouse left drag: Rotate")
    print("  - Mouse right drag: Pan")  
    print("  - Mouse wheel: Zoom")
    print("  - Press 'Q' or close window to exit")
    
    # Run visualization
    vis.run()
    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description='Read and visualize PLY point cloud files')
    parser.add_argument('--ply_file', nargs='?', default='UntexturedPointCloud.ply',
                       help='Path to PLY file (default: UntexturedPointCloud.ply)')
    parser.add_argument('--custom-view', action='store_true',
                       help='Use custom view parameters instead of optimal ones')
    
    args = parser.parse_args()
    
    try:
        # Load point cloud
        point_cloud = load_ply_point_cloud(args.ply_file)
        
        # Visualize with optimal viewing angle
        if args.custom_view:
            print("Using default Open3D view...")
            o3d.visualization.draw_geometries([point_cloud],
                                            window_name="Point Cloud Viewer",
                                            width=1280, height=720,
                                            show_coordinate_frame=True)
        else:
            view_params = get_optimal_view_params(point_cloud)
            visualize_point_cloud(point_cloud, view_params)
            
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())