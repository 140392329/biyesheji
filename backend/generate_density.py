"""
批量密度图生成工具。

为数据集中每张图片从 .mat 标注生成对应的 .h5 密度图文件，
供训练脚本直接加载，避免每次训练重复计算。

用法：
    python backend/generate_density.py --data_dir data/UCFCrowdCountingDataset
    python backend/generate_density.py --data_dir data/UCF-QNRF_ECCV18
"""

import os
import sys
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.density import generate_density_file


def process_directory(data_dir, split_name):
    """处理一个 split（train 或 test）"""
    img_dir = os.path.join(data_dir, split_name, 'images')
    gt_dir = os.path.join(data_dir, split_name, 'ground_truth')
    out_dir = os.path.join(data_dir, split_name, 'densities')

    if not os.path.isdir(img_dir):
        print(f"[SKIP] 目录不存在: {img_dir}")
        return 0, 0

    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(
        glob.glob(os.path.join(img_dir, '*.jpg'))
        + glob.glob(os.path.join(img_dir, '*.png'))
        + glob.glob(os.path.join(img_dir, '*.jpeg'))
    )

    success = 0
    skip = 0

    for img_path in img_paths:
        basename = os.path.splitext(os.path.basename(img_path))[0]
        mat_path = os.path.join(gt_dir, basename + '.mat')
        h5_path = os.path.join(out_dir, basename + '.h5')

        # 跳过已生成的
        if os.path.exists(h5_path):
            skip += 1
            continue

        if not os.path.exists(mat_path):
            print(f"[WARN] 标注文件不存在: {mat_path}")
            continue

        try:
            count, density_sum = generate_density_file(img_path, mat_path, h5_path)
            success += 1
            if success % 20 == 0:
                print(f"  已处理 {success} 张...")
        except Exception as e:
            print(f"[ERROR] 处理失败 {basename}: {e}")

    return success, skip


def main():
    parser = argparse.ArgumentParser(description='批量生成密度图')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据集根目录')
    args = parser.parse_args()

    data_dir = args.data_dir
    print(f"[INFO] 数据目录: {data_dir}")

    total_success = 0
    total_skip = 0

    # 检查目录结构
    has_train = os.path.isdir(os.path.join(data_dir, 'train', 'images'))
    has_test = os.path.isdir(os.path.join(data_dir, 'test', 'images'))

    if has_train:
        print(f"\n[INFO] 处理 train 集...")
        s, k = process_directory(data_dir, 'train')
        total_success += s
        total_skip += k

    if has_test:
        print(f"\n[INFO] 处理 test 集...")
        s, k = process_directory(data_dir, 'test')
        total_success += s
        total_skip += k

    # 单目录模式（无 train/test 子目录）
    if not has_train and not has_test:
        img_dir = os.path.join(data_dir, 'images')
        if os.path.isdir(img_dir):
            # 视为 test 目录处理
            print(f"\n[INFO] 单目录模式，处理 images/...")
            s, k = process_directory(data_dir, 'test' if os.path.isdir(
                os.path.join(data_dir, 'ground_truth')) else '')
            # 对于单目录，手动处理
            gt_dir = os.path.join(data_dir, 'ground_truth')
            out_dir = os.path.join(data_dir, 'densities')
            if os.path.isdir(gt_dir):
                os.makedirs(out_dir, exist_ok=True)
                img_paths = sorted(
                    glob.glob(os.path.join(img_dir, '*.jpg'))
                    + glob.glob(os.path.join(img_dir, '*.png'))
                )
                success = 0
                skip = 0
                for img_path in img_paths:
                    basename = os.path.splitext(os.path.basename(img_path))[0]
                    mat_path = os.path.join(gt_dir, basename + '.mat')
                    h5_path = os.path.join(out_dir, basename + '.h5')
                    if os.path.exists(h5_path):
                        skip += 1
                        continue
                    if not os.path.exists(mat_path):
                        continue
                    try:
                        generate_density_file(img_path, mat_path, h5_path)
                        success += 1
                    except Exception as e:
                        print(f"[ERROR] {basename}: {e}")
                total_success += success
                total_skip += skip

    print(f"\n{'='*40}")
    print(f"完成! 新生成: {total_success} 张, 跳过(已存在): {total_skip} 张")
    print(f"{'='*40}")


if __name__ == '__main__':
    main()
