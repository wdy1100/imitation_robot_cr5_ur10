"""
recursively print the H5 file structure
"""
import h5py
import os
import re
import argparse

def parse_h5_file(file_path):
    # check if file exists
    if not os.path.exists(file_path):
        print(f"Error: file '{file_path}' does not exist.")
        return

    try:
        with h5py.File(file_path, 'r') as f:
            print(f"\nParsing H5 file: {file_path}")
            print("="*60)

            # recursive function to print structure (fallback full print)
            def print_structure(group, prefix=""):
                for key in group.keys():
                    item = group[key]
                    if isinstance(item, h5py.Dataset):
                        print(f"{prefix}Dataset: {key} -> shape: {item.shape}, type: {item.dtype}")
                    elif isinstance(item, h5py.Group):
                        print(f"{prefix}Group: {key}")
                    # print attributes (if any)
                    if item.attrs:
                        for attr_name, attr_value in item.attrs.items():
                            print(f"{prefix}  Attribute: {key}.{attr_name} = {attr_value}")
                    # recursive call for subgroup
                    if isinstance(item, h5py.Group):
                        print_structure(item, prefix + "  ")

            # helper: natural sort key (e.g., demo_2 < demo_10)
            def natural_key(s):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

            # find the parent group that holds demos: "data_frames" or "data"
            demo_parent = None
            parent_name = None
            for name in ("data_frames", "data"):
                if name in f and isinstance(f[name], h5py.Group):
                    demo_parent = f[name]
                    parent_name = name
                    break
            # if not found, try to detect a group that has children starting with "demo_"
            if demo_parent is None:
                for name, item in f.items():
                    if isinstance(item, h5py.Group):
                        demo_keys_probe = [k for k in item.keys() if k.startswith("demo_")]
                        if demo_keys_probe:
                            demo_parent = item
                            parent_name = name
                            break

            if demo_parent is None:
                print("未找到包含 demo_* 的父分组，打印完整结构：")
                print_structure(f)
                return

            # collect demo_* children and select first/last
            demo_keys = [k for k in demo_parent.keys() if k.startswith("demo_") and isinstance(demo_parent[k], h5py.Group)]
            if not demo_keys:
                print(f"在父分组 '{parent_name}' 下未找到以 'demo_' 开头的子分组，打印该分组结构：")
                print_structure(demo_parent)
                return

            demo_keys.sort(key=natural_key)
            selected = [demo_keys[0]]
            if len(demo_keys) > 1:
                selected.append(demo_keys[-1])

            # print parent group and attributes
            print(f"Group: {parent_name}")
            if demo_parent.attrs:
                for attr_name, attr_value in demo_parent.attrs.items():
                    print(f"  Attribute: {parent_name}.{attr_name} = {attr_value}")

            # print only the first and last demo_* groups
            def print_structure_under(group, prefix="  "):
                for key in group.keys():
                    item = group[key]
                    if isinstance(item, h5py.Dataset):
                        print(f"{prefix}Dataset: {key} -> shape: {item.shape}, type: {item.dtype}")
                    elif isinstance(item, h5py.Group):
                        print(f"{prefix}Group: {key}")
                    if item.attrs:
                        for attr_name, attr_value in item.attrs.items():
                            print(f"{prefix}  Attribute: {key}.{attr_name} = {attr_value}")
                    if isinstance(item, h5py.Group):
                        print_structure_under(item, prefix + "  ")

            print(f"仅显示 '{parent_name}' 下以 'demo_' 开头的第一个与最后一个分组： {selected}")
            for dk in selected:
                demo_group = demo_parent[dk]
                print(f"  Group: {dk}")
                if demo_group.attrs:
                    for attr_name, attr_value in demo_group.attrs.items():
                        print(f"    Attribute: {dk}.{attr_name} = {attr_value}")
                print_structure_under(demo_group, prefix="    ")

    except Exception as e:
        print(f"Error parsing H5 file: {e}")

# main function
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect H5 file structure.")
    parser.add_argument("--path", type=str, help="Path to the H5 file to inspect.")
    args = parser.parse_args()
    parse_h5_file(args.path)
    # path = "/home/wdy02/wdy_program/simulation_plus/IsaacLab/InduMan/robomimic_data/original_dataset/ONEPEGHOLE_200_2.h5"
    # parse_h5_file(path)