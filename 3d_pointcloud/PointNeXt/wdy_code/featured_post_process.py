"""
富特征后处理脚本：从Blender深度图生成含几何先验的轴孔点云数据集

输出NPY格式（共12列）：
    col 0-2:   x, y, z           坐标（保留原始）
    col 3-5:   r, g, b           RGB颜色（保留原始，来自Blender渲染）
    col 6-8:   nx, ny, nz        表面法向量（organized邻域叉积）
    col 9:     curvature         表面曲率（法向量局部方差）
    col 10:    depth_discontinuity 深度突变（深度图梯度幅值）
    col 11:    label              语义标签（0=背景/background, 1=轴/peg, 2=孔/hole）

用法：
    conda activate u-arm
    python featured_post_process.py --input-dir ../assets/datasets --output-dir ../assets/datasets_npy

与原始post_process.py的关系：
    - 不修改任何源文件
    - 输出是超集：包含原始所有列（xyz+rgb+label）外加几何特征
    - 兼容现有PegHole数据集读取器（只读前7列，新增列被忽略）
"""
import os
import re
import glob
import shutil
import argparse
import numpy as np
import cv2


# ============================================
# 相机内参（MechMind相机，与原始post_process一致）
# ============================================
INTRINSIC_MATRIX = np.array([
    [1070.0, 0.0, 640.0],
    [0.0, 1070.0, 480.0],
    [0.0, 0.0, 1.0]
])

# ============================================
# 参数配置
# ============================================
DEPTH_SCALE = 1000.0       # 深度图单位转换（毫米→米）
NOISE_STD = 0.001          # 高斯噪声标准差（米）
DROPOUT_RATE = 0.01       # 随机丢弃率
MAX_DEPTH = 100.0          # 最大有效深度（Blender单位）


# ============================================
# EXR深度图读取
# ============================================
def read_exr_depth(filepath):
    """读取EXR深度图"""
    import OpenEXR
    import Imath
    exr_file = OpenEXR.InputFile(filepath)
    header = exr_file.header()
    channels = list(header['channels'].keys())
    depth_channel_name = None
    for ch in ['Z', 'Depth', 'R', 'G', 'B']:
        if ch in channels:
            depth_channel_name = ch
            break
    if depth_channel_name is None:
        depth_channel_name = channels[0] if channels else None
    if depth_channel_name is None:
        raise ValueError(f"EXR文件中没有找到任何通道: {filepath}")
    depth_channel = exr_file.channel(
        depth_channel_name,
        Imath.PixelType(Imath.PixelType.FLOAT)
    )
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    depth_img = np.frombuffer(depth_channel, dtype=np.float32).reshape((height, width))
    return depth_img


def read_depth(filepath):
    """读取深度图（支持EXR和PNG格式）"""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.exr':
        return read_exr_depth(filepath)
    else:
        depth_img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            raise ValueError(f"无法读取深度图: {filepath}")
        if depth_img.dtype == np.uint16:
            depth_img = depth_img.astype(np.float32) / DEPTH_SCALE
        elif depth_img.dtype == np.float32:
            pass
        else:
            depth_img = depth_img.astype(np.float32)
        return depth_img


# ============================================
# 几何特征计算
# ============================================
def compute_normals_organized(pcd_organized, valid_mask):
    """
    从organized点云( H, W, 3 ) 计算表面法向量。
    使用右上邻域叉积法：n = (v_right - v) × (v_bottom - v)
    返回 (H, W, 3)，无效像素的法向量为 (0,0,0)。
    """
    H, W, _ = pcd_organized.shape
    normals = np.zeros((H, W, 3), dtype=np.float32)

    # 只对有效像素计算
    valid = valid_mask.copy()

    # 向右和向下的位移向量
    right = np.zeros_like(pcd_organized)
    bottom = np.zeros_like(pcd_organized)

    # v_right = pcd[i, j+1] - pcd[i, j]
    right[:, :-1, :] = pcd_organized[:, 1:, :] - pcd_organized[:, :-1, :]
    # v_bottom = pcd[i+1, j] - pcd[i, j]
    bottom[:-1, :, :] = pcd_organized[1:, :, :] - pcd_organized[:-1, :, :]

    # 叉积：n = right × bottom
    nx = right[:, :, 1] * bottom[:, :, 2] - right[:, :, 2] * bottom[:, :, 1]
    ny = right[:, :, 2] * bottom[:, :, 0] - right[:, :, 0] * bottom[:, :, 2]
    nz = right[:, :, 0] * bottom[:, :, 1] - right[:, :, 1] * bottom[:, :, 0]

    normals[:, :, 0] = nx
    normals[:, :, 1] = ny
    normals[:, :, 2] = nz

    # 归一化到单位长度
    n_norm = np.linalg.norm(normals, axis=2)
    n_norm[n_norm < 1e-6] = 1.0  # 避免除0
    normals = normals / n_norm[:, :, np.newaxis]

    # 矫正方向：法向量应指向相机（z轴正方向）
    # 如果法向量的z分量为负，翻转整个法向量
    flip_mask = normals[:, :, 2] < 0
    normals[flip_mask] = -normals[flip_mask]

    # 只有有效像素 + 右侧/下侧都有有效邻域的才保留法向量
    # 边界像素：没有right或bottom邻域，法向量置0
    edge_mask = np.ones((H, W), dtype=bool)
    edge_mask[:, -1] = False  # 最右一列没有右邻域
    edge_mask[-1, :] = False  # 最下一行没有下邻域
    normals = normals * edge_mask[:, :, np.newaxis]

    # 邻域无效的也清空（邻域点必须是有效的）
    right_valid = np.ones((H, W), dtype=bool)
    right_valid[:, :-1] = valid[:, 1:] & valid[:, :-1]
    right_valid[:, -1] = False
    bottom_valid = np.ones((H, W), dtype=bool)
    bottom_valid[:-1, :] = valid[1:, :] & valid[:-1, :]
    bottom_valid[-1, :] = False
    neighbor_valid = right_valid & bottom_valid
    normals = normals * neighbor_valid[:, :, np.newaxis]

    return normals.astype(np.float32)


def compute_curvature(normals, valid_mask, window_size=3):
    """
    计算表面曲率：局部窗口内法向量变化的标准差。
    曲率越大 → 表面越弯曲（边缘/角点）。
    返回 (H, W)，无效像素曲率为0。
    """
    H, W, _ = normals.shape

    pad_size = window_size // 2
    normals_padded = np.pad(normals, ((pad_size, pad_size), (pad_size, pad_size), (0, 0)), mode='reflect')
    valid_padded = np.pad(valid_mask, ((pad_size, pad_size), (pad_size, pad_size)), mode='constant', constant_values=False)

    curvature = np.zeros((H, W), dtype=np.float32)
    total_weight = np.zeros((H, W), dtype=np.float32)

    for i in range(-pad_size, pad_size + 1):
        for j in range(-pad_size, pad_size + 1):
            if i == 0 and j == 0:
                continue
            shifted = normals_padded[pad_size + i:pad_size + i + H, pad_size + j:pad_size + j + W]
            shifted_valid = valid_padded[pad_size + i:pad_size + i + H, pad_size + j:pad_size + j + W]
            diff = normals - shifted
            dist_sq = np.sum(diff ** 2, axis=2)
            curvature += dist_sq * shifted_valid
            total_weight += shifted_valid.astype(np.float32)

    total_weight[total_weight < 1] = 1.0
    curvature = curvature / total_weight

    curvature[~valid_mask] = 0.0

    max_curv = curvature.max()
    if max_curv > 1e-6:
        curvature = curvature / max_curv

    return curvature.astype(np.float32)


def compute_depth_discontinuity(depth_img, valid_mask):
    """
    计算深度突变：深度图的梯度幅值。
    使用中心差分法计算 ∂d/∂x 和 ∂d/∂y，性能可靠不依赖OpenCV。
    返回 (H, W)，无效区域为0。
    """
    depth_filled = depth_img.copy()
    depth_filled[~valid_mask] = np.nan

    grad_x = np.zeros_like(depth_filled)
    grad_y = np.zeros_like(depth_filled)
    grad_x[:, 1:-1] = (depth_filled[:, 2:] - depth_filled[:, :-2]) * 0.5
    grad_y[1:-1, :] = (depth_filled[2:, :] - depth_filled[:-2, :]) * 0.5
    grad_x[:, 0] = depth_filled[:, 1] - depth_filled[:, 0]
    grad_x[:, -1] = depth_filled[:, -1] - depth_filled[:, -2]
    grad_y[0, :] = depth_filled[1, :] - depth_filled[0, :]
    grad_y[-1, :] = depth_filled[-1, :] - depth_filled[-2, :]

    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    grad_mag[np.isnan(grad_mag)] = 0.0

    grad_mag[~valid_mask] = 0.0
    max_grad = grad_mag.max()
    if max_grad > 1e-6:
        grad_mag = grad_mag / max_grad

    return grad_mag.astype(np.float32)


# ============================================
# 核心处理
# ============================================
def generate_organized_pcd(depth_img, intrinsic_matrix):
    """从深度图生成有序点云"""
    H, W = depth_img.shape
    fx = intrinsic_matrix[0, 0]
    fy = intrinsic_matrix[1, 1]
    cx = intrinsic_matrix[0, 2]
    cy = intrinsic_matrix[1, 2]

    u = np.arange(0, W, 1).astype(np.float32)
    v = np.arange(0, H, 1).astype(np.float32)
    u_grid, v_grid = np.meshgrid(u, v)

    valid_mask = (depth_img > 0) & (depth_img < MAX_DEPTH)
    depth_img = np.where(valid_mask, depth_img, 0.0)

    z = depth_img
    x = (u_grid - cx) * z / fx
    y = (v_grid - cy) * z / fy

    organized_pcd = np.stack((x, y, z), axis=-1)
    return organized_pcd, valid_mask


def add_noise(depth_img, noise_std=NOISE_STD, dropout_rate=DROPOUT_RATE):
    """添加噪声模拟真实相机"""
    noise = np.random.normal(0, noise_std, depth_img.shape)
    depth_img_noisy = depth_img + noise
    dropout_mask = np.random.random(depth_img.shape) < dropout_rate
    depth_img_noisy[dropout_mask] = 0.0
    return depth_img_noisy


def generate_edge_mask(label_img):
    """生成语义边缘掩码（训练时做标签腐蚀膨胀检测边界）"""
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(label_img, kernel, iterations=1)
    edge_mask = (dilated != label_img).astype(np.float32)
    return edge_mask


def process_single_sample(depth_path, label_path, intrinsic_matrix,
                          add_noise_flag=True, rgb_path=None):
    """
    处理单个样本，返回含几何先验的逐点数据。

    Returns:
        np.ndarray: shape (N, 12), [x,y,z, r,g,b, nx,ny,nz, curvature, depth_diff, label]
    """
    # 1. 读深度图
    depth_img = read_depth(depth_path)

    # 2. 添加噪声
    if add_noise_flag:
        depth_img = add_noise(depth_img)

    # 3. 读语义标签
    label_img = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label_img is None:
        raise ValueError(f"无法读取标签图: {label_path}")

    # 4. 读RGB（如果提供）
    rgb_img = None
    if rgb_path is not None and os.path.exists(rgb_path):
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if rgb is not None:
            rgb_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    # 5. 生成organized点云
    organized_pcd, valid_mask = generate_organized_pcd(depth_img, intrinsic_matrix)
    H, W = organized_pcd.shape[:2]

    # 6. 计算几何特征（在organized grid上）
    normals = compute_normals_organized(organized_pcd, valid_mask)
    curvature = compute_curvature(normals, valid_mask, window_size=3)
    depth_diff = compute_depth_discontinuity(depth_img, valid_mask)

    # 7. Flatten有效像素到逐点格式
    valid_indices = np.where(valid_mask)
    n_valid = len(valid_indices[0])

    points = organized_pcd[valid_indices].astype(np.float32)  # (N, 3)

    if rgb_img is not None:
        rgb_flat = rgb_img[valid_indices].astype(np.float32) / 255.0
    else:
        rgb_flat = np.zeros((n_valid, 3), dtype=np.float32)

    normals_flat = normals[valid_indices].astype(np.float32)
    curvature_flat = curvature[valid_indices].astype(np.float32).reshape(-1, 1)
    depth_diff_flat = depth_diff[valid_indices].astype(np.float32).reshape(-1, 1)
    labels_flat = label_img[valid_indices].astype(np.int64).reshape(-1, 1)

    # 8. 拼接为完整记录
    # [x,y,z, r,g,b, nx,ny,nz, curvature, depth_diff, label]
    sample_data = np.concatenate([
        points,          # 0-2
        rgb_flat,        # 3-5
        normals_flat,    # 6-8
        curvature_flat,  # 9
        depth_diff_flat, # 10
        labels_flat,     # 11
    ], axis=1)

    return sample_data


# ============================================
# 批量处理
# ============================================
def batch_process(input_dir, output_dir, intrinsic_matrix,
                  add_noise_flag=True, skip_existing=False):
    """
    批量处理所有样本。

    目录结构：
        input_dir/<shape>/<timestamp>/depth/ImageXXXX.exr
        input_dir/<shape>/<timestamp>/semantic/ImageXXXX.png
        input_dir/<shape>/<timestamp>/rgb/frame_XXXX.png
    ->
        output_dir/<shape>/<timestamp>/frame_XXXX.npy
    """
    # 查找所有深度图
    depth_files = sorted(glob.glob(
        os.path.join(input_dir, "**", "depth", "*.exr"), recursive=True
    ))
    if not depth_files:
        depth_files = sorted(glob.glob(
            os.path.join(input_dir, "**", "depth", "*.png"), recursive=True
        ))

    if not depth_files:
        print(f"错误: 在 {input_dir} 下未找到深度图文件")
        return

    print(f"找到 {len(depth_files)} 个深度图文件")

    for idx, depth_path in enumerate(depth_files):
        try:
            # 解析文件路径信息
            filename = os.path.basename(depth_path)
            base_name = os.path.splitext(filename)[0]
            sample_root = os.path.dirname(os.path.dirname(depth_path))  # <shape>/<timestamp>
            rel_root = os.path.relpath(sample_root, input_dir)
            if rel_root == ".":
                rel_root = ""

            # 输出目录
            sample_output_dir = os.path.join(output_dir, rel_root)
            os.makedirs(sample_output_dir, exist_ok=True)

            # 确定RGB和标签路径
            rgb_path = None
            label_path = None

            m = re.fullmatch(r"Image(\d+)", base_name)
            if m:
                frame_id = m.group(1)
                output_name = f"frame_{frame_id}"
                rgb_path = os.path.join(sample_root, "rgb", f"frame_{frame_id}.png")
                label_path = os.path.join(sample_root, "semantic", f"Image{frame_id}.png")
            else:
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

            if label_path is None or not os.path.exists(label_path):
                print(f"  警告: 标签文件不存在 {label_path}，跳过")
                continue

            output_path = os.path.join(sample_output_dir, f"{output_name}.npy")

            # 跳过已存在的文件
            if skip_existing and os.path.exists(output_path):
                if idx < 5 or (idx + 1) % 500 == 0:
                    print(f"  [{idx+1}/{len(depth_files)}] 跳过（已存在）: {output_path}")
                continue

            # 处理单个样本
            sample_data = process_single_sample(
                depth_path, label_path, intrinsic_matrix,
                add_noise_flag=add_noise_flag, rgb_path=rgb_path
            )

            # 保存NPY
            np.save(output_path, sample_data.astype(np.float32, copy=False))

            if idx < 5 or (idx + 1) % 500 == 0:
                print(f"  [{idx+1}/{len(depth_files)}] 已保存: {output_path} "
                      f"(shape={sample_data.shape},")
                  

        except Exception as e:
            import traceback
            print(f"  处理失败: {depth_path}")
            print(f"    错误: {str(e)}")
            traceback.print_exc()

    print(f"\n批量处理完成！输出目录: {output_dir}")


# ============================================
# 主函数
# ============================================
def main():
    parser = argparse.ArgumentParser(
        description="富特征后处理：从Blender深度图生成几何先验点云（含法向量/曲率/深度突变）"
    )
    parser.add_argument(
        '--input-dir', type=str,
        default='/home/wdy/workspace/persornal_work/unified_one_peg_hole/assets/datasets',
        help='输入目录（包含rgb, depth, semantic子文件夹）'
    )
    parser.add_argument(
        '--output-dir', type=str,
        default='/home/wdy/workspace/persornal_work/unified_one_peg_hole/assets/datasets_npy',
        help='输出目录（覆盖当前位置，直接生成含几何特征的NPY）'
    )
    parser.add_argument(
        '--no-noise', action='store_true',
        help='禁用噪声添加'
    )
    parser.add_argument(
        '--skip-existing', action='store_true',
        help='跳过已存在的输出文件'
    )
    parser.add_argument(
        '--fx', type=float, default=INTRINSIC_MATRIX[0, 0],
        help='焦距fx'
    )
    parser.add_argument(
        '--fy', type=float, default=INTRINSIC_MATRIX[1, 1],
        help='焦距fy'
    )
    parser.add_argument(
        '--cx', type=float, default=INTRINSIC_MATRIX[0, 2],
        help='主点cx'
    )
    parser.add_argument(
        '--cy', type=float, default=INTRINSIC_MATRIX[1, 2],
        help='主点cy'
    )
    args = parser.parse_args()

    # 构建内参矩阵
    intrinsic_matrix = np.array([
        [args.fx, 0.0, args.cx],
        [0.0, args.fy, args.cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    print("=" * 60)
    print("富特征后处理：轴孔装配数据集生成")
    print("=" * 60)
    print(f"输入: {args.input_dir}")
    print(f"输出: {args.output_dir}")
    print(f"内参: fx={args.fx}, fy={args.fy}, cx={args.cx}, cy={args.cy}")
    print(f"噪声: {'禁用' if args.no_noise else '启用(σ=%.3f, drop=%.2f)' % (NOISE_STD, DROPOUT_RATE)}")
    print(f"跳过已存在: {'是' if args.skip_existing else '否'}")
    print(f"输出列数: 12 [xyz(3) + rgb(3) + normals(3) + curvature(1) + depth_diff(1) + label(1)]")
    print("=" * 60)

    batch_process(
        args.input_dir, args.output_dir, intrinsic_matrix,
        add_noise_flag=not args.no_noise,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
