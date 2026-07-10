#!/usr/bin/env python3
"""
检查并导出 .npy 数据集内容为可查看格式（.ply/.txt 等）。

用法:
    # 查看单个文件
    python inspect_and_export_npy.py --path assets/datasets_npy/xxx/frame_0000.npy

    # 批量查看整个目录
    python inspect_and_export_npy.py --path assets/datasets_npy/xxx/

    # 指定输出目录
    python inspect_and_export_npy.py --path xxx.npy --outdir /tmp/out

默认输出目录: PointNeXt/temp
"""
import argparse
import os
import sys
import struct
import numpy as np
from pathlib import Path

try:
    from PIL import Image
except Exception:
    Image = None


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def is_point_cloud(arr: np.ndarray) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 2
        and arr.shape[1] >= 3
        and np.issubdtype(arr.dtype, np.floating)
    )


def is_image(arr: np.ndarray) -> bool:
    if not isinstance(arr, np.ndarray):
        return False
    if arr.ndim == 2:
        return True
    if arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
        return True
    return False


def is_label(arr: np.ndarray) -> bool:
    return isinstance(arr, np.ndarray) and (arr.ndim == 1 or (arr.ndim == 2 and arr.dtype == np.int32) or np.issubdtype(arr.dtype, np.integer))


def summary_of(obj):
    if isinstance(obj, np.ndarray):
        try:
            mn = np.min(obj) if obj.size > 0 and np.issubdtype(obj.dtype, np.number) else None
            mx = np.max(obj) if obj.size > 0 and np.issubdtype(obj.dtype, np.number) else None
            return f"ndarray shape={obj.shape} dtype={obj.dtype} min={mn} max={mx}"
        except Exception:
            return f"ndarray shape={obj.shape} dtype={obj.dtype}"
    return f"{type(obj)}"


def analyze_array(arr: np.ndarray):
    """Return detailed per-column stats and guesses for meanings."""
    arr = np.asarray(arr)
    info_lines = []
    if arr.ndim == 1:
        # simple vector
        if np.issubdtype(arr.dtype, np.number):
            mn = float(np.min(arr))
            mx = float(np.max(arr))
            uniq = None
            try:
                uniq = np.unique(arr).shape[0]
            except Exception:
                uniq = None
            info_lines.append(f"vector len={arr.shape[0]} dtype={arr.dtype} min={mn} max={mx} unique={uniq}")
        return info_lines, {}

    if arr.ndim == 2:
        n, d = arr.shape
        guesses = {}
        info_lines.append(f"2D array rows={n} cols={d} dtype={arr.dtype}")
        for c in range(d):
            col = arr[:, c]
            colf = None
            try:
                if np.issubdtype(col.dtype, np.number):
                    mn = float(np.min(col))
                    mx = float(np.max(col))
                    mean = float(np.mean(col))
                    std = float(np.std(col))
                    # unique count if not too large
                    uniq = None
                    if n <= 100000 or np.issubdtype(col.dtype, np.integer):
                        try:
                            uniq = int(np.unique(col).shape[0])
                        except Exception:
                            uniq = None
                    info_lines.append(f"  col[{c}]: dtype={col.dtype} min={mn} max={mx} mean={mean:.3f} std={std:.3f} unique={uniq}")

                    # guesses
                    if np.issubdtype(col.dtype, np.integer) and uniq is not None and uniq <= 256:
                        guesses[c] = 'label/enum(?)'
                    elif mn >= 0 and mx <= 255:
                        # could be color or 8-bit intensity
                        guesses[c] = '0-255 (color/intensity?)'
                    elif mn >= 0.0 and mx <= 1.0:
                        guesses[c] = '0-1 (normalized color/intensity?)'
                    elif mn >= -1.0 and mx <= 1.0 and abs(mean) < 0.5:
                        guesses[c] = 'normal_component(?)'
                else:
                    info_lines.append(f"  col[{c}]: dtype={col.dtype} (non-numeric)")
            except Exception as e:
                info_lines.append(f"  col[{c}]: error analyzing: {e}")
        # check consecutive triples for color or normals
        for start in range(0, max(0, d - 2)):
            tri = arr[:, start:start + 3]
            try:
                mn = float(np.min(tri))
                mx = float(np.max(tri))
                if mn >= 0 and mx <= 255:
                    guesses[f"{start}-{start+2}"] = 'rgb_0-255?'
                if mn >= 0.0 and mx <= 1.0:
                    guesses[f"{start}-{start+2}"] = 'rgb_0-1?'
                if mn >= -1.0 and mx <= 1.0:
                    # could be normals
                    guesses[f"{start}-{start+2}"] = 'normal_xyz?'
            except Exception:
                pass
        return info_lines, guesses



def write_ply(path: Path, points: np.ndarray, colors: np.ndarray = None, normals: np.ndarray = None):
    points = np.asarray(points)
    n = points.shape[0]
    header_lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if normals is not None:
        header_lines += ["property float nx", "property float ny", "property float nz"]
    if colors is not None:
        header_lines += ["property uchar red", "property uchar green", "property uchar blue"]
    header_lines.append("end_header")

    with open(path, "w") as f:
        f.write("\n".join(header_lines) + "\n")
        for i in range(n):
            vals = [f"{points[i,0]:.6f}", f"{points[i,1]:.6f}", f"{points[i,2]:.6f}"]
            if normals is not None:
                vals += [f"{normals[i,0]:.6f}", f"{normals[i,1]:.6f}", f"{normals[i,2]:.6f}"]
            if colors is not None:
                c = np.asarray(colors[i])
                # handle float colors that may be either 0-1 or 0-255
                if np.issubdtype(c.dtype, np.floating):
                    cmax = float(np.max(c))
                    if cmax > 1.5:
                        # assume 0-255 floats
                        c_int = np.clip(c, 0, 255).astype(int)
                    else:
                        # assume 0-1 floats
                        c_int = (np.clip(c, 0.0, 1.0) * 255.0).astype(int)
                else:
                    c_int = np.clip(c.astype(int), 0, 255)
                vals += [str(int(c_int[0])), str(int(c_int[1])), str(int(c_int[2]))]
            f.write(" ".join(vals) + "\n")


def write_pcd(path: Path, points: np.ndarray, colors: np.ndarray = None, normals: np.ndarray = None):
    """Write an ASCII PCD file."""
    points = np.asarray(points)
    n = points.shape[0]

    fields = ["x", "y", "z"]
    sizes = [4, 4, 4]
    types = ["F", "F", "F"]
    counts = [1, 1, 1]

    if normals is not None:
        fields += ["normal_x", "normal_y", "normal_z"]
        sizes += [4, 4, 4]
        types += ["F", "F", "F"]
        counts += [1, 1, 1]

    if colors is not None:
        fields += ["rgb"]
        sizes += [4]
        types += ["F"]
        counts += [1]

    header_lines = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        f"FIELDS {' '.join(fields)}",
        f"SIZE {' '.join(map(str, sizes))}",
        f"TYPE {' '.join(types)}",
        f"COUNT {' '.join(map(str, counts))}",
        f"WIDTH {n}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {n}",
        "DATA ascii",
    ]

    with open(path, "w") as f:
        f.write("\n".join(header_lines) + "\n")
        for i in range(n):
            vals = [f"{points[i,0]:.6f}", f"{points[i,1]:.6f}", f"{points[i,2]:.6f}"]
            if normals is not None:
                vals += [f"{normals[i,0]:.6f}", f"{normals[i,1]:.6f}", f"{normals[i,2]:.6f}"]
            if colors is not None:
                c = np.asarray(colors[i])
                if np.issubdtype(c.dtype, np.floating):
                    cmax = float(np.max(c))
                    if cmax > 1.5:
                        c_int = np.clip(c, 0, 255).astype(np.uint8)
                    else:
                        c_int = (np.clip(c, 0.0, 1.0) * 255.0).astype(np.uint8)
                else:
                    c_int = np.clip(c.astype(np.uint8), 0, 255)
                rgb_int = (int(c_int[0]) << 16) | (int(c_int[1]) << 8) | int(c_int[2])
                rgb_float = struct.unpack('f', struct.pack('I', rgb_int))[0]
                vals.append(f"{rgb_float:.6f}")
            f.write(" ".join(vals) + "\n")


def save_image(path: Path, arr: np.ndarray):
    if Image is None:
        print("Pillow not available; cannot save images.")
        return
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            a = (np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            a = a.astype(np.uint8)
    if a.ndim == 2:
        im = Image.fromarray(a, mode='L')
    elif a.ndim == 3 and a.shape[2] == 3:
        im = Image.fromarray(a, mode='RGB')
    elif a.ndim == 3 and a.shape[2] == 4:
        im = Image.fromarray(a, mode='RGBA')
    else:
        im = Image.fromarray(a.astype(np.uint8))
    im.save(str(path))


def save_label(path_base: Path, arr: np.ndarray):
    # 保存标签为文本文件而非 .npy
    save_txt(path_base, arr)
    if Image is None:
        print("Pillow not available; cannot save label as image.")
        return
    a = np.asarray(arr)
    if a.ndim > 2:
        a2 = a.squeeze()
    else:
        a2 = a
    if a2.dtype != np.uint16 and np.max(a2) > 255:
        a2img = a2.astype(np.uint16)
    else:
        a2img = a2.astype(np.uint8)
    try:
        im = Image.fromarray(a2img)
        im.save(str(path_base) + ".png")
    except Exception as e:
        print(f"无法以图像保存标签: {e}")


def save_txt(path_base: Path, arr, header: str = None):
    """Save numeric 1D/2D arrays as text; otherwise save repr to .txt.

    If `header` provided, it will be written as the first line (no comment prefix).
    """
    out_path = Path(str(path_base) + ".txt")
    a = np.asarray(arr)
    try:
        if a.ndim <= 2 and np.issubdtype(a.dtype, np.number):
            fmt = '%d' if np.issubdtype(a.dtype, np.integer) else '%.6f'
            if header is not None:
                # use numpy.savetxt with header but remove comment char
                np.savetxt(out_path, a, fmt=fmt, header=header, comments='')
            else:
                np.savetxt(out_path, a, fmt=fmt)
        else:
            with open(out_path, 'w') as f:
                if header is not None:
                    f.write(header + "\n")
                f.write(repr(a))
    except Exception:
        # fallback to repr
        with open(out_path, 'w') as f:
            if header is not None:
                f.write(header + "\n")
            f.write(repr(a))
    return out_path


def export_point_cloud(path_base: Path, points: np.ndarray, colors: np.ndarray = None, normals: np.ndarray = None, fmt: str = "ply"):
    fmt = fmt.lower()
    if fmt not in {"ply", "pcd"}:
        raise ValueError("cloud format must be ply or pcd")
    out_path = Path(str(path_base) + f".{fmt}")
    if fmt == "ply":
        write_ply(out_path, points, colors=colors, normals=normals)
    else:
        write_pcd(out_path, points, colors=colors, normals=normals)
    return out_path


def label_name(label_value: int) -> str:
    return {
        0: "background",
        1: "peg",
        2: "hole",
    }.get(int(label_value), f"label_{int(label_value)}")


def export_labeled_point_clouds(arr: np.ndarray, out_base: Path, fmt: str = "ply"):
    """Split a labeled point cloud array into separate clouds per label."""
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return []

    points = arr[:, :3]
    colors = arr[:, 3:6] if arr.shape[1] >= 6 else None
    normals = arr[:, 6:9] if arr.shape[1] >= 12 else None
    labels = arr[:, -1]

    saved_paths = []
    unique_labels = np.unique(labels)
    for lab in unique_labels:
        mask = labels == lab
        if not np.any(mask):
            continue
        obj_points = points[mask]
        obj_colors = colors[mask] if colors is not None else None
        obj_normals = normals[mask] if normals is not None else None
        suffix_name = f"label_{int(lab)}_{label_name(int(lab))}"
        obj_base = out_base.with_name(f"{out_base.name}__{suffix_name}")
        saved_paths.append(export_point_cloud(obj_base, obj_points, colors=obj_colors, normals=obj_normals, fmt=fmt))
    return saved_paths


def inspect_and_export(file_path: Path, out_dir: Path, cloud_format: str = "ply"):
    print(f"Inspecting: {file_path}")
    try:
        data = np.load(str(file_path), allow_pickle=True)
    except Exception as e:
        print(f"Failed to load {file_path}: {e}")
        return

    ensure_dir(out_dir)

    base = file_path.stem

    def handle_item(name: str, obj):
        print(f"- {name}: {summary_of(obj)}")
        out_base = out_dir / f"{base}__{name}"
        if isinstance(obj, np.ndarray):
            # detailed analysis (print only)
            try:
                info_lines, guesses = analyze_array(obj)
                for ln in info_lines:
                    print("  ", ln)
                if guesses:
                    print("  Guesses:")
                    for k, v in guesses.items():
                        print(f"    {k}: {v}")
            except Exception as e:
                print(f"  analysis failed: {e}")

            # Save everything as .txt (no label inference, no .ply/.png)
            # add header with column names based on dataset format
            header = None
            try:
                if obj.ndim == 2 and obj.shape[1] == 7:
                    labels_col = obj[:, -1]
                    unique_labs = np.unique(labels_col).astype(int)
                    legend = '  |  '.join(f'{lv}={label_name(lv)}' for lv in sorted(unique_labs))
                    header = f'x y z r g b label  (label: {legend})'
                elif obj.ndim == 2 and obj.shape[1] == 12:
                    labels_col = obj[:, -1]
                    unique_labs = np.unique(labels_col).astype(int)
                    legend = '  |  '.join(f'{lv}={label_name(lv)}' for lv in sorted(unique_labs))
                    header = f'x y z r g b nx ny nz curvature depth_diff label  (label: {legend})'
            except Exception:
                header = None

            txt_path = save_txt(out_base, obj, header=header)
            print(f"  saved array -> {txt_path}")
            # additionally save the full cloud and then labeled sub-clouds
            try:
                if obj.ndim == 2 and obj.shape[1] >= 4:
                    points = obj[:, :3]
                    colors = obj[:, 3:6] if obj.shape[1] >= 6 else None
                    normals = obj[:, 6:9] if obj.shape[1] >= 12 else None
                    
                    full_cloud_path = export_point_cloud(
                        out_base.with_name(f"{out_base.name}__cloud"),
                        points,
                        colors=colors,
                        normals=normals,
                        fmt=cloud_format,
                    )
                    print(f"  saved point cloud -> {full_cloud_path}")

                    saved_clouds = export_labeled_point_clouds(obj, out_base, fmt=cloud_format)
                    for cloud_path in saved_clouds:
                        print(f"  saved labeled point cloud -> {cloud_path}")
            except Exception:
                import traceback
                traceback.print_exc()
        else:
            try:
                txt_path = save_txt(out_base, obj)
                print(f"  saved object -> {txt_path}")
            except Exception as e:
                print(f"  cannot save object: {e}")

    if isinstance(data, dict):
        print("Contents: dict keys ->", list(data.keys()))
        for k, v in data.items():
            handle_item(str(k), v)
        return

    if hasattr(data, 'dtype') and data.dtype.names is not None:
        print("Structured ndarray with fields:", data.dtype.names)
        for name in data.dtype.names:
            handle_item(name, data[name])
        return

    if isinstance(data, np.ndarray) and data.dtype == object:
        print(f"Object ndarray, length={data.shape[0]}")
        for i, el in enumerate(data):
            handle_item(f"elem_{i}", el)
        return

    handle_item(base, data)


def main():
    parser = argparse.ArgumentParser(description="Inspect and export .npy dataset contents to viewable formats")
    parser.add_argument('--path', help='.npy file or directory containing .npy files')
    parser.add_argument('--outdir', help='output directory (defaults to PointNeXt/temp)', default=None)
    parser.add_argument('--cloud-format', choices=['ply', 'pcd'], default='ply', help='format used for exported point clouds')
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]  # PointNeXt/utils -> PointNeXt
    default_out = root / 'temp'
    outdir = Path(args.outdir) if args.outdir else default_out
    ensure_dir(outdir)

    p = Path(args.path)
    if p.is_dir():
        npy_files = list(p.glob('*.npy'))
        if not npy_files:
            print(f"No .npy files under {p}")
            return
        for f in npy_files:
            inspect_and_export(f, outdir, cloud_format=args.cloud_format)
    else:
        inspect_and_export(p, outdir, cloud_format=args.cloud_format)


if __name__ == '__main__':
    main()
