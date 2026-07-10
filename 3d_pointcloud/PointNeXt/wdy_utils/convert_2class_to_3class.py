#!/usr/bin/env python3
# coding: utf-8
"""
将两类数据集（peg=0, hole=1, background=255）转换为三类数据集（background=0, peg=1, hole=2）

支持两种格式：
  - 7列格式：(N, 7) = xyz + rgb + label
  - 12列格式：(N, 12) = xyz + rgb + normals + curvature + depth_diff + label

转换规则：
  - 原标签 255 (背景) → 新标签 0 (背景)
  - 原标签 0   (peg)   → 新标签 1 (peg)
  - 原标签 1   (hole)  → 新标签 2 (hole)

用法：
  # 转换单个文件
  python convert_2class_to_3class.py /path/to/frame_0000.npy

  # 转换整个目录（递归查找所有.npy文件）
  python convert_2class_to_3class.py /path/to/dataset_dir/

  # 转换多个目录
  python convert_2class_to_3class.py /path/to/dir1 /path/to/dir2

  # 只检查不修改
  python convert_2class_to_3class.py /path/to/dataset/ --dry-run

注意：转换会覆盖原文件，请先备份！
"""
import os
import sys
import glob
import argparse
import numpy as np


def convert_labels(labels):
    """
    将两类标签转换为三类标签
    
    原标签: 0=peg, 1=hole, 255=background
    新标签: 0=background, 1=peg, 2=hole
    """
    new_labels = labels.copy()
    
    new_labels[labels == 255] = 0
    new_labels[labels == 0] = 1
    new_labels[labels == 1] = 2
    
    return new_labels


def convert_file(file_path, dry_run=False):
    """转换单个npy文件"""
    if not os.path.exists(file_path):
        print(f"跳过: {file_path} - 文件不存在")
        return
    
    try:
        data = np.load(file_path)
    except Exception as e:
        print(f"跳过: {file_path} - 加载失败: {e}")
        return
    
    if data.ndim != 2:
        print(f"跳过: {file_path} - 不是二维数组 (shape={data.shape})")
        return
    
    num_cols = data.shape[1]
    
    if num_cols == 7:
        label_col = 6
        fmt_name = "7列格式"
    elif num_cols == 12:
        label_col = 11
        fmt_name = "12列格式"
    else:
        print(f"跳过: {file_path} - 不支持的列数 ({num_cols}列)")
        return
    
    labels = data[:, label_col].astype(np.int64)
    unique_before = np.unique(labels)
    
    if not set(unique_before).issubset({0, 1, 255}):
        print(f"跳过: {file_path} - 标签值不匹配两类格式 (标签: {unique_before})")
        return
    
    if dry_run:
        counts_before = {v: np.sum(labels == v) for v in sorted(unique_before)}
        print(f"\n文件: {file_path}")
        print(f"  格式: {fmt_name} (shape={data.shape})")
        print(f"  转换前标签分布:")
        for v in sorted(unique_before):
            name = {0: "peg", 1: "hole", 255: "background"}[v]
            print(f"    标签{v} ({name}): {counts_before[v]} 点")
        
        new_labels = convert_labels(labels)
        unique_after = np.unique(new_labels)
        counts_after = {v: np.sum(new_labels == v) for v in sorted(unique_after)}
        print(f"  转换后标签分布:")
        for v in sorted(unique_after):
            name = {0: "background", 1: "peg", 2: "hole"}[v]
            print(f"    标签{v} ({name}): {counts_after[v]} 点")
    else:
        new_labels = convert_labels(labels)
        data[:, label_col] = new_labels
        np.save(file_path, data)
        
        unique_after = np.unique(new_labels)
        counts_after = {v: np.sum(new_labels == v) for v in sorted(unique_after)}
        print(f"转换完成: {file_path}")
        print(f"  格式: {fmt_name}")
        print(f"  转换后标签:")
        for v in sorted(unique_after):
            name = {0: "background", 1: "peg", 2: "hole"}[v]
            print(f"    标签{v} ({name}): {counts_after[v]} 点")


def main():
    parser = argparse.ArgumentParser(
        description='将两类数据集转换为三类数据集',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('paths', nargs='+', help='npy文件路径或目录路径')
    parser.add_argument('--dry-run', action='store_true', help='只检查不修改')
    parser.add_argument('--force', action='store_true', help='跳过确认提示，直接转换')
    args = parser.parse_args()
    
    print("=" * 60)
    print("两类数据集 → 三类数据集 转换器")
    print("=" * 60)
    print(f"转换规则:")
    print(f"  原标签 255 (背景) → 新标签 0 (背景)")
    print(f"  原标签 0   (peg)   → 新标签 1 (peg)")
    print(f"  原标签 1   (hole)  → 新标签 2 (hole)")
    print(f"模式: {'检查模式' if args.dry_run else '转换模式（会覆盖原文件！）'}")
    print("=" * 60)
    
    all_files = []
    
    for path in args.paths:
        if os.path.isfile(path) and path.endswith('.npy'):
            all_files.append(path)
        elif os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, '**', '*.npy'), recursive=True))
            all_files.extend(files)
        else:
            print(f"警告: {path} 不是有效的文件或目录")
    
    if not all_files:
        print("错误: 未找到任何.npy文件")
        sys.exit(1)
    
    print(f"\n共找到 {len(all_files)} 个.npy文件")
    
    if not args.dry_run and not args.force:
        confirm = input("\n即将覆盖这些文件，确定继续吗？(y/N): ")
        if confirm.lower() != 'y':
            print("取消操作")
            sys.exit(0)
    
    for file_path in all_files:
        convert_file(file_path, dry_run=args.dry_run)
    
    print(f"\n完成！共处理 {len(all_files)} 个文件")


if __name__ == '__main__':
    main()
