import numpy as np
import cv2
import os
import glob
import argparse
import re
import shutil
import open3d as o3d

# ============================================
# 相机内参（MechMind相机示例）
# ============================================
INTRINSIC_MATRIX = np.array([
    [1070.0, 0.0, 640.0],   # fx, 0, cx
    [0.0, 1070.0, 480.0],   # 0, fy, cy
    [0.0, 0.0, 1.0]         # 0, 0, 1
])

# ============================================
# 参数配置
# ============================================
DEPTH_SCALE = 1000.0  # 如果深度图是毫米单位，需要除以1000转换为米
NOISE_STD = 0.001     # 高斯噪声标准差（米）
DROPOUT_RATE = 0.01   # 随机丢弃率

# ============================================
# 核心函数
# ============================================
def read_exr_depth(filepath):
    """读取EXR深度图"""
    import OpenEXR
    import Imath
    
    exr_file = OpenEXR.InputFile(filepath)
    header = exr_file.header()
    
    # 获取通道列表，尝试常见的深度通道名称
    channels = list(header['channels'].keys())
    
    # 尝试不同的通道名称（Blender可能使用不同的命名）
    depth_channel_name = None
    for ch in ['Z', 'Depth', 'R', 'G', 'B']:
        if ch in channels:
            depth_channel_name = ch
            break
    
    if depth_channel_name is None:
        # 使用第一个可用的通道
        depth_channel_name = channels[0] if channels else None
    
    if depth_channel_name is None:
        raise ValueError(f"EXR文件中没有找到任何通道: {filepath}")
    
    # 获取通道数据
    depth_channel = exr_file.channel(depth_channel_name, Imath.PixelType(Imath.PixelType.FLOAT))
    depth_data = np.frombuffer(depth_channel, dtype=np.float32)
    
    # 获取分辨率
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    
    depth_img = depth_data.reshape((height, width))
    return depth_img

def read_depth(filepath):
    """读取深度图（支持EXR和PNG格式）"""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.exr':
        return read_exr_depth(filepath)
    else:
        # 尝试用OpenCV读取（如果是PNG格式）
        depth_img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            raise ValueError(f"无法读取深度图: {filepath}")
        # 如果是16位PNG（单位：毫米），转换为米
        if depth_img.dtype == np.uint16:
            depth_img = depth_img.astype(np.float32) / DEPTH_SCALE
        elif depth_img.dtype == np.float32:
            pass  # 已经是浮点格式
        else:
            depth_img = depth_img.astype(np.float32)
        return depth_img

def generate_organized_pcd(depth_img, intrinsic_matrix):
    """从深度图生成有序点云"""
    H, W = depth_img.shape
    
    # 提取内参
    fx = intrinsic_matrix[0, 0]
    fy = intrinsic_matrix[1, 1]
    cx = intrinsic_matrix[0, 2]
    cy = intrinsic_matrix[1, 2]
    
    # 生成像素坐标网格
    u = np.arange(0, W, 1).astype(np.float32)
    v = np.arange(0, H, 1).astype(np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 无效值处理（深度为0或负数表示无效）
    # 注意：Blender的深度图单位可能是Blender单位，需要根据实际情况调整阈值
    valid_mask = (depth_img > 0) & (depth_img < 100.0)  # 100 Blender单位以内为有效
    depth_img = np.where(valid_mask, depth_img, 0.0)
    
    # 反投影计算
    z = depth_img
    x = (u_grid - cx) * z / fx
    y = (v_grid - cy) * z / fy
    
    # 组装有序点云 (H, W, 3)
    organized_pcd = np.stack((x, y, z), axis=-1)
    
    return organized_pcd, valid_mask

def generate_edge_mask(label_img):
    """生成边缘掩码"""
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(label_img, kernel, iterations=1)
    edge_mask = (dilated != label_img).astype(np.float32)
    return edge_mask

def add_noise(depth_img, noise_std=NOISE_STD, dropout_rate=DROPOUT_RATE):
    """添加噪声模拟真实相机数据"""
    # 添加高斯噪声
    noise = np.random.normal(0, noise_std, depth_img.shape)
    depth_img_noisy = depth_img + noise
    
    # 添加随机dropout（模拟反光丢失）
    dropout_mask = np.random.random(depth_img.shape) < dropout_rate
    depth_img_noisy[dropout_mask] = 0.0
    
    return depth_img_noisy

def save_debug_images(depth_raw, depth_noisy, label_img, pcd, edge_mask, valid_mask, debug_dir, rgb_img=None):
    """保存调试图像到temp目录"""
    os.makedirs(debug_dir, exist_ok=True)
    
    # 处理深度图中的异常值（将过大的值设为0）
    depth_raw = np.where(depth_raw > 100.0, 0.0, depth_raw)
    depth_noisy = np.where(depth_noisy > 100.0, 0.0, depth_noisy)
    
    # 打印深度图统计信息
    print(f"\n[Debug] 深度图统计信息:")
    valid_depth = depth_raw[depth_raw > 0]
    if len(valid_depth) > 0:
        print(f"  原始深度图 - 最小值: {valid_depth.min():.4f}, 最大值: {valid_depth.max():.4f}, 平均值: {valid_depth.mean():.4f}")
    else:
        print(f"  原始深度图 - 无有效数据")
    print(f"  有效像素比例: {valid_mask.sum() / valid_mask.size * 100:.2f}%")
    
    # 检查轴和孔区域的深度值
    bg_mask = (label_img == 0)
    peg_mask = (label_img == 1)
    hole_mask = (label_img == 2)
    
    if peg_mask.sum() > 0:
        peg_depth = depth_raw[peg_mask]
        valid_peg = peg_depth[peg_depth > 0]
        peg_mean = valid_peg.mean() if len(valid_peg) > 0 else 0.0
        print(f"  轴区域深度 - 像素数: {peg_mask.sum()}, 有效: {len(valid_peg)}, 平均: {peg_mean:.4f}")
    if hole_mask.sum() > 0:
        hole_depth = depth_raw[hole_mask]
        valid_hole = hole_depth[hole_depth > 0]
        hole_mean = valid_hole.mean() if len(valid_hole) > 0 else 0.0
        print(f"  孔区域深度 - 像素数: {hole_mask.sum()}, 有效: {len(valid_hole)}, 平均: {hole_mean:.4f}")
    if bg_mask.sum() > 0:
        bg_depth = depth_raw[bg_mask]
        valid_bg = bg_depth[bg_depth > 0]
        bg_mean = valid_bg.mean() if len(valid_bg) > 0 else 0.0
        print(f"  背景区域深度 - 像素数: {bg_mask.sum()}, 有效: {len(valid_bg)}, 平均: {bg_mean:.4f}")
    
    # 1. 保存原始深度图（使用对数归一化，更好地显示深度差异）
    depth_raw_vis = np.where(depth_raw > 0, depth_raw, 0)
    if depth_raw_vis.max() > 0:
        # 使用对数归一化，让深度差异更明显
        depth_log = np.log1p(depth_raw_vis)
        depth_log_vis = (depth_log / depth_log.max() * 255).astype(np.uint8)
    else:
        depth_log_vis = np.zeros_like(depth_raw_vis, dtype=np.uint8)
    cv2.imwrite(os.path.join(debug_dir, "01_depth_raw.png"), depth_log_vis)
    
    # 2. 保存添加噪声后的深度图
    depth_noisy_vis = np.where(depth_noisy > 0, depth_noisy, 0)
    if depth_noisy_vis.max() > 0:
        depth_noisy_log = np.log1p(depth_noisy_vis)
        depth_noisy_vis = (depth_noisy_log / depth_noisy_log.max() * 255).astype(np.uint8)
    else:
        depth_noisy_vis = np.zeros_like(depth_noisy_vis, dtype=np.uint8)
    cv2.imwrite(os.path.join(debug_dir, "02_depth_noisy.png"), depth_noisy_vis)
    
    # 3. 保存标签图（彩色可视化）
    label_color = np.zeros((label_img.shape[0], label_img.shape[1], 3), dtype=np.uint8)
    label_color[label_img == 0] = [128, 128, 128]  # 背景 - 灰色
    label_color[label_img == 1] = [255, 0, 0]        # 轴 - 红色
    label_color[label_img == 2] = [0, 255, 0]        # 孔 - 绿色
    cv2.imwrite(os.path.join(debug_dir, "03_label.png"), label_color)
    
    # 4. 保存点云深度图（从点云提取Z值）
    pcd_depth = pcd[:, :, 2]
    pcd_depth_vis = np.where(pcd_depth > 0, pcd_depth, 0)
    if pcd_depth_vis.max() > 0:
        pcd_depth_log = np.log1p(pcd_depth_vis)
        pcd_depth_vis = (pcd_depth_log / pcd_depth_log.max() * 255).astype(np.uint8)
    else:
        pcd_depth_vis = np.zeros_like(pcd_depth_vis, dtype=np.uint8)
    cv2.imwrite(os.path.join(debug_dir, "04_pcd_depth.png"), pcd_depth_vis)
    
    # 5. 保存边缘掩码
    edge_vis = (edge_mask * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(debug_dir, "05_edge_mask.png"), edge_vis)
    
    # 6. 保存有效掩码
    valid_vis = (valid_mask.astype(np.float32) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(debug_dir, "06_valid_mask.png"), valid_vis)
    
    # 7. 保存深度差异图（显示轴/孔与背景的深度差异）
    depth_diff = np.zeros((label_img.shape[0], label_img.shape[1]), dtype=np.float32)
    if bg_mask.sum() > 0 and (peg_mask.sum() > 0 or hole_mask.sum() > 0):
        bg_valid = depth_raw[bg_mask][depth_raw[bg_mask] > 0]
        bg_mean_depth = bg_valid.mean() if len(bg_valid) > 0 else 0
        # 计算每个像素与背景平均深度的差异
        depth_diff = np.abs(depth_raw - bg_mean_depth)
        depth_diff_vis = np.where(depth_diff > 0, depth_diff, 0)
        if depth_diff_vis.max() > 0:
            depth_diff_vis = (depth_diff_vis / depth_diff_vis.max() * 255).astype(np.uint8)
        else:
            depth_diff_vis = np.zeros_like(depth_diff_vis, dtype=np.uint8)
        cv2.imwrite(os.path.join(debug_dir, "08_depth_diff.png"), depth_diff_vis)
    
    # 8. 保存标签统计信息
    unique_labels, counts = np.unique(label_img, return_counts=True)
    with open(os.path.join(debug_dir, "07_label_stats.txt"), 'w') as f:
        f.write("标签统计:\n")
        for label, count in zip(unique_labels, counts):
            total_pixels = label_img.shape[0] * label_img.shape[1]
            percentage = count / total_pixels * 100
            label_name = {0: "背景", 1: "轴", 2: "孔"}.get(label, f"未知({label})")
            f.write(f"  Label {label} ({label_name}): {count} 像素 ({percentage:.2f}%)\n")
        
        f.write(f"\n深度统计:\n")
        if len(valid_depth) > 0:
            f.write(f"  整体平均深度: {valid_depth.mean():.4f}\n")
        if peg_mask.sum() > 0:
            valid_peg = depth_raw[peg_mask][depth_raw[peg_mask] > 0]
            peg_avg = valid_peg.mean() if len(valid_peg) > 0 else 0.0
            f.write(f"  轴区域平均深度: {peg_avg:.4f}\n")
        if hole_mask.sum() > 0:
            valid_hole = depth_raw[hole_mask][depth_raw[hole_mask] > 0]
            hole_avg = valid_hole.mean() if len(valid_hole) > 0 else 0.0
            f.write(f"  孔区域平均深度: {hole_avg:.4f}\n")
        if bg_mask.sum() > 0:
            valid_bg = depth_raw[bg_mask][depth_raw[bg_mask] > 0]
            bg_avg = valid_bg.mean() if len(valid_bg) > 0 else 0.0
            f.write(f"  背景区域平均深度: {bg_avg:.4f}\n")
    
    print(f"调试图像已保存到: {debug_dir}")


def save_pcd_with_labels(pcd, label_img, valid_mask, output_path, rgb_img=None):
    """保存带语义标签的点云为PCD格式。优先使用 RGB 图像上色。"""
    H, W = pcd.shape[:2]
    
    # 提取有效点
    valid_indices = np.where(valid_mask)
    points = pcd[valid_indices]
    labels = label_img[valid_indices]
    
    # 创建Open3D点云
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    
    # 根据 RGB 图像分配颜色，便于与渲染结果对照
    if rgb_img is not None and rgb_img.shape[:2] == label_img.shape[:2]:
        colors = rgb_img[valid_indices].astype(np.float32)
        if colors.max() > 1.0:
            colors = colors / 255.0
    else:
        colors = np.zeros((len(points), 3))
        colors[labels == 0] = [0.5, 0.5, 0.5]  # 背景 - 灰色
        colors[labels == 1] = [1.0, 0.0, 0.0]    # 轴 - 红色
        colors[labels == 2] = [0.0, 1.0, 0.0]    # 孔 - 绿色
    cloud.colors = o3d.utility.Vector3dVector(colors)
    
    # 保存PCD文件
    o3d.io.write_point_cloud(output_path, cloud, write_ascii=False)
    print(f"点云已保存到: {output_path} (共 {len(points)} 个点)")


def build_pointnext_array(pcd, label_img, valid_mask, include_rgb=True):
    """将有序点云转换为 PointNeXt 可直接读取的逐点数组。"""
    valid_indices = np.where(valid_mask)
    points = np.asarray(pcd[valid_indices], dtype=np.float32)
    labels = np.asarray(label_img[valid_indices], dtype=np.float32).reshape(-1, 1)

    if include_rgb:
        colors = np.zeros((points.shape[0], 3), dtype=np.float32)
        return np.concatenate([points, colors, labels], axis=1)

    return np.concatenate([points, labels], axis=1)


def save_pointnext_npy(pcd, label_img, valid_mask, output_path, include_rgb=True):
    """保存为 PointNeXt/S3DIS 风格的 .npy 文件。"""
    data = build_pointnext_array(pcd, label_img, valid_mask, include_rgb=include_rgb)
    np.save(output_path, data.astype(np.float32, copy=False))
    print(f"PointNeXt 数据已保存到: {output_path} (shape={data.shape})")

def process_single_sample(depth_path, label_path, intrinsic_matrix, add_noise_flag=True, debug_mode=False, debug_dir=None, rgb_path=None):
    """处理单个样本"""
    # 读取深度图
    depth_img = read_depth(depth_path)
    
    # 保存原始深度图（用于debug）
    depth_raw = depth_img.copy()
    
    # 添加噪声
    if add_noise_flag:
        depth_img = add_noise(depth_img)
    
    # 读取标签图
    label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label_img is None:
        raise ValueError(f"无法读取标签图: {label_path}")

    rgb_img = None
    if rgb_path is not None and os.path.exists(rgb_path):
        rgb_img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if rgb_img is not None:
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
    
    # 生成有序点云
    organized_pcd, valid_mask = generate_organized_pcd(depth_img, intrinsic_matrix)
    
    # 生成边缘掩码
    edge_mask = generate_edge_mask(label_img)
    
    # Debug模式：保存中间结果
    if debug_mode and debug_dir:
        save_debug_images(depth_raw, depth_img, label_img, organized_pcd, edge_mask, valid_mask, debug_dir, rgb_img=rgb_img)
        save_pcd_with_labels(organized_pcd, label_img, valid_mask, os.path.join(debug_dir, "pointcloud.pcd"), rgb_img=rgb_img)
    
    return organized_pcd, label_img, edge_mask, valid_mask

# ============================================
# 批量处理
# ============================================
def batch_process(input_dir, output_dir, intrinsic_matrix, add_noise_flag=True, debug_mode=False):
    """批量处理所有样本"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # Debug目录（只保留最后一个样本的处理结果）
    debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp") if debug_mode else None
    if debug_mode and debug_dir:
        # 清空之前的debug文件
        if os.path.exists(debug_dir):
            shutil.rmtree(debug_dir)
        os.makedirs(debug_dir, exist_ok=True)
    
    # 查找所有深度图，兼容 assets/dataset/<blend>/<timestamp>/depth 这种嵌套结构
    depth_files = sorted(glob.glob(os.path.join(input_dir, "**", "depth", "*.exr"), recursive=True))
    if not depth_files:
        depth_files = sorted(glob.glob(os.path.join(input_dir, "**", "depth", "*.png"), recursive=True))
    
    print(f"找到 {len(depth_files)} 个深度图文件")
    
    for idx, depth_path in enumerate(depth_files):
        # 提取文件名前缀
        filename = os.path.basename(depth_path)
        base_name = os.path.splitext(filename)[0]
        sample_root = os.path.dirname(os.path.dirname(depth_path))
        rel_root = os.path.relpath(sample_root, input_dir)
        if rel_root == ".":
            rel_root = ""
        sample_output_dir = os.path.join(output_dir, rel_root)
        os.makedirs(sample_output_dir, exist_ok=True)
        label_path = None
        rgb_path = None

        # 新格式: depth/Image0001.exr -> semantic/Image0001.png
        m = re.fullmatch(r"Image(\d+)", base_name)
        if m:
            frame_id = m.group(1)
            output_name = f"frame_{frame_id}"
            rgb_path = os.path.join(sample_root, "rgb", f"frame_{frame_id}.png")
            label_path = os.path.join(sample_root, "semantic", f"Image{frame_id}.png")
        else:
            # 兼容旧格式
            if base_name.endswith("_depth0001"):
                stem = base_name.replace("_depth0001", "")
                output_name = stem
                rgb_path = os.path.join(sample_root, "rgb", f"{stem}.png")
                label_path = os.path.join(sample_root, "semantic", f"{stem}_semantic0001.png")
            elif base_name.endswith("_depth"):
                stem = base_name[:-6]
                output_name = stem
                rgb_path = os.path.join(sample_root, "rgb", f"{stem}.png")
                label_path = os.path.join(sample_root, "semantic", f"{stem}_semantic.png")
            else:
                output_name = base_name
                rgb_path = os.path.join(sample_root, "rgb", f"{base_name}.png")
                label_path = os.path.join(sample_root, "semantic", f"{base_name}.png")
        
        if not os.path.exists(label_path):
            print(f"警告: 标签文件不存在 {label_path}")
            continue
        
        try:
            # Debug模式：只处理最后一个样本
            is_last_sample = (idx == len(depth_files) - 1)
            should_debug = debug_mode and is_last_sample
            
            # 处理单个样本
            pcd, labels, edge_mask, valid_mask = process_single_sample(
                depth_path, label_path, intrinsic_matrix, add_noise_flag,
                debug_mode=should_debug, debug_dir=debug_dir, rgb_path=rgb_path
            )
            
            # 保存 PointNeXt 可直接读取的逐点数据
            npy_output_path = os.path.join(sample_output_dir, f"{output_name}.npy")
            save_pointnext_npy(pcd, labels, valid_mask, npy_output_path, include_rgb=True)

            print(f"已保存: {npy_output_path}")
            
            if should_debug:
                print(f"[Debug] 已保存最后一个样本的调试信息到: {debug_dir}")
            
        except Exception as e:
            print(f"处理失败 {depth_path}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("批量处理完成！")

# ============================================
# 主函数
# ============================================
def main():
    parser = argparse.ArgumentParser(description="深度图转有序点云后处理脚本")
    parser.add_argument('--input-dir', type=str, 
                        default="/home/wdy/workspace/persornal_work/unified_one_peg_hole/assets/dataset",
                        help="输入目录（包含rgb, depth, semantic文件夹）")
    parser.add_argument('--output-dir', type=str, 
                        default="/home/wdy/workspace/persornal_work/unified_one_peg_hole/assets/pointnext_dataset",
                        help="输出目录（保存PointNeXt可用的NPY文件）")
    parser.add_argument('--no-noise', action='store_true', help="禁用噪声添加")
    parser.add_argument('--debug', action='store_true', help="启用调试模式（保存最后一个样本的中间结果到temp目录）")
    parser.add_argument('--fx', type=float, default=INTRINSIC_MATRIX[0, 0], help="焦距fx")
    parser.add_argument('--fy', type=float, default=INTRINSIC_MATRIX[1, 1], help="焦距fy")
    parser.add_argument('--cx', type=float, default=INTRINSIC_MATRIX[0, 2], help="主点cx")
    parser.add_argument('--cy', type=float, default=INTRINSIC_MATRIX[1, 2], help="主点cy")
    
    args = parser.parse_args()
    
    # 构建内参矩阵
    intrinsic_matrix = np.array([
        [args.fx, 0.0, args.cx],
        [0.0, args.fy, args.cy],
        [0.0, 0.0, 1.0]
    ])
    
    # 执行批量处理
    batch_process(args.input_dir, args.output_dir, intrinsic_matrix, not args.no_noise, args.debug)

if __name__ == "__main__":
    main()
