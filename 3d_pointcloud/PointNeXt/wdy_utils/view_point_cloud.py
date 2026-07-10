#!/usr/bin/env python3
"""
点云查看与格式转换工具（支持 .npy/.npz/.ply/.pcd）。

功能：
- 可视化点云（依赖 open3d）
- 在 `PointNeXt/temp` 或自定义输出目录中保存为 .ply 或 .pcd

用法示例：
    python view_point_cloud.py /path/to/pointcloud.npy --visualize
    python view_point_cloud.py /path/to/pcd_or_ply.ply --save-format pcd --outdir /tmp/output
"""
import argparse
from pathlib import Path
import numpy as np
import sys

try:
    import open3d as o3d
except Exception:
    o3d = None


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_from_npy(p: Path):
    data = np.load(str(p), allow_pickle=True)
    # if archive with multiple arrays (.npz)
    if isinstance(data, np.lib.npyio.NpzFile):
        # try common keys
        keys = list(data.keys())
        if 'points' in keys:
            pts = data['points']
        else:
            pts = data[keys[0]]
    else:
        pts = data

    # if structured or dict-like
    if isinstance(pts, np.ndarray) and pts.dtype == object:
        # try to extract first element
        if pts.size > 0:
            el = pts.flat[0]
            if isinstance(el, dict) and 'points' in el:
                pts = el['points']

    # if dict
    if isinstance(pts, dict):
        if 'points' in pts:
            pts = pts['points']
        elif 'xyz' in pts:
            pts = pts['xyz']
        else:
            # try first array-like value
            for v in pts.values():
                if isinstance(v, np.ndarray):
                    pts = v
                    break

    pts = np.asarray(pts)
    if pts.ndim == 1 and pts.dtype.type is np.void:
        # structured array fallback
        try:
            fields = pts.dtype.names
            if fields and 'x' in fields:
                pts = np.vstack([pts[field] for field in ('x','y','z')]).T
        except Exception:
            pass

    if pts.ndim == 2 and pts.shape[1] >= 3:
        xyz = pts[:, :3].astype(np.float32)
        colors = None
        if pts.shape[1] >= 6:
            colors = pts[:, 3:6]
        return xyz, colors

    raise ValueError('无法从 npy 中解析点云 (需要 Nx>=3 数组)')


def load_point_cloud(path: Path):
    s = path.suffix.lower()
    if s in ('.npy', '.npz'):
        xyz, colors = load_from_npy(path)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        if colors is not None:
            # normalize if floats
            cols = np.asarray(colors)
            if np.issubdtype(cols.dtype, np.floating):
                cols = np.clip(cols, 0.0, 1.0)
            else:
                cols = (cols / 255.0).clip(0.0, 1.0)
            pcd.colors = o3d.utility.Vector3dVector(cols[:, :3])
        return pcd

    if s in ('.ply', '.pcd'):
        return o3d.io.read_point_cloud(str(path))

    raise ValueError(f'不支持的文件格式: {s}')


def save_point_cloud(pcd, out_path: Path, fmt: str):
    fmt = fmt.lower()
    if fmt not in ('ply', 'pcd'):
        raise ValueError('保存格式必须为 ply 或 pcd')
    out_path = out_path.with_suffix('.' + fmt)
    ok = o3d.io.write_point_cloud(str(out_path), pcd)
    if not ok:
        raise RuntimeError(f'写出点云失败: {out_path}')
    return out_path


def main():
    parser = argparse.ArgumentParser(description='View and convert point clouds (npy/npz/ply/pcd)')
    parser.add_argument('--path', help='point cloud file (.npy/.npz/.ply/.pcd)')
    parser.add_argument('--visualize', action='store_true', help='visualize the point cloud')
    parser.add_argument('--save-format', choices=['ply', 'pcd'], help='save converted point cloud to this format')
    parser.add_argument('--outdir', help='output directory (default: PointNeXt/temp)')
    args = parser.parse_args()

    if o3d is None:
        print('未安装 open3d，先通过 `pip install open3d` 安装后重试。')
        sys.exit(1)

    p = Path(args.path)
    if not p.exists():
        print(f'文件不存在: {p}')
        sys.exit(1)

    root = Path(__file__).resolve().parents[1]
    default_out = root / 'temp'
    outdir = Path(args.outdir) if args.outdir else default_out
    ensure_dir(outdir)

    try:
        pcd = load_point_cloud(p)
    except Exception as e:
        print(f'加载点云失败: {e}')
        sys.exit(1)

    if args.visualize:
        o3d.visualization.draw_geometries([pcd])

    if args.save_format:
        outname = p.stem
        out_path = outdir / f"{outname}_converted.{args.save_format}"
        try:
            saved = save_point_cloud(pcd, out_path, args.save_format)
            print(f'已保存: {saved}')
        except Exception as e:
            print(f'保存失败: {e}')


if __name__ == '__main__':
    main()
