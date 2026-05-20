"""
CSRNet 模型评估脚本。

计算 MAE、MSE、SSIM 指标，并可选保存密度图可视化结果。

用法：
    python backend/evaluate.py --data_dir data/UCFCrowdCountingDataset --weights backend/ckpts/best_model.pth.tar
    python backend/evaluate.py --data_dir data/UCF-QNRF_ECCV18 --weights backend/ckpts/best_model.pth.tar --save_vis
"""

import os
import sys
import json
import argparse

import cv2
import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model import CSRNet
from utils.dataset import CrowdDataset


def parse_args():
    parser = argparse.ArgumentParser(description='CSRNet 模型评估')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据集根目录')
    parser.add_argument('--weights', type=str, required=True,
                        help='模型权重路径')
    parser.add_argument('--save_vis', action='store_true',
                        help='是否保存密度图可视化结果')
    parser.add_argument('--vis_dir', type=str, default='density_vis',
                        help='可视化结果保存目录')
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, dataset, device, save_vis=False, vis_dir=None):
    """
    在测试集上逐图评估。

    Returns:
        metrics: dict with 'mae', 'mse', 'ssim'
    """
    model.eval()

    if save_vis:
        os.makedirs(vis_dir, exist_ok=True)

    mae_list = []
    mse_list = []
    ssim_list = []

    for idx in range(len(dataset)):
        img, gt_density = dataset[idx]
        img_input = img.unsqueeze(0).to(device)

        # 推理
        pred_density = model(img_input).squeeze().cpu().numpy()
        gt_density_np = gt_density.squeeze().numpy()

        # 计数
        pred_count = max(0, pred_density.sum())
        gt_count = gt_density_np.sum()

        mae_list.append(abs(pred_count - gt_count))
        mse_list.append((pred_count - gt_count) ** 2)

        # SSIM（需归一化到 [0, 1]）
        pred_norm = pred_density.copy()
        gt_norm = gt_density_np.copy()
        if pred_norm.max() > 0:
            pred_norm = pred_norm / pred_norm.max()
        if gt_norm.max() > 0:
            gt_norm = gt_norm / gt_norm.max()

        # 统一尺寸用于 SSIM 计算
        min_h = min(pred_norm.shape[0], gt_norm.shape[0])
        min_w = min(pred_norm.shape[1], gt_norm.shape[1])
        pred_resized = cv2.resize(pred_norm, (min_w, min_h))
        gt_resized = cv2.resize(gt_norm, (min_w, min_h))

        win_size = min(7, min_h, min_w)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size >= 3:
            ssim_val = ssim(pred_resized, gt_resized, win_size=win_size,
                            data_range=1.0)
            ssim_list.append(ssim_val)

        # 保存可视化
        if save_vis:
            img_path = dataset.img_paths[idx]
            basename = os.path.splitext(os.path.basename(img_path))[0]
            _save_density_vis(pred_density, gt_density_np, img_path,
                              os.path.join(vis_dir, f'{basename}_vis.jpg'))

        if (idx + 1) % 10 == 0:
            print(f"  已评估 {idx + 1}/{len(dataset)} 张图片, "
                  f"当前 MAE: {np.mean(mae_list):.2f}")

    mae = np.mean(mae_list)
    mse = np.sqrt(np.mean(mse_list))  # RMSE
    avg_ssim = np.mean(ssim_list) if ssim_list else 0.0

    metrics = {
        'mae': round(float(mae), 2),
        'mse': round(float(mse), 2),
        'ssim': round(float(avg_ssim), 4)
    }

    return metrics


def _save_density_vis(pred_density, gt_density, img_path, save_path):
    """将原图、GT 密度图、预测密度图拼接保存"""
    img = cv2.imread(img_path)
    if img is None:
        return

    h, w = img.shape[:2]

    # 归一化并转热力图
    def to_heatmap(dm):
        dm_vis = dm.copy()
        if dm_vis.max() > 0:
            dm_vis = dm_vis / dm_vis.max()
        dm_vis = (dm_vis * 255).astype(np.uint8)
        return cv2.applyColorMap(dm_vis, cv2.COLORMAP_JET)

    pred_heatmap = cv2.resize(to_heatmap(pred_density), (w, h))
    gt_heatmap = cv2.resize(to_heatmap(gt_density), (w, h))

    # 添加标题
    def add_label(image, text):
        labeled = image.copy()
        cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        return labeled

    img_labeled = add_label(img, f'Original (GT: {gt_density.sum():.0f})')
    gt_labeled = add_label(gt_heatmap, f'Ground Truth')
    pred_labeled = add_label(pred_heatmap, f'Predicted: {pred_density.sum():.0f}')

    # 水平拼接
    combined = np.hstack([img_labeled, gt_labeled, pred_labeled])
    cv2.imwrite(save_path, combined)


def main():
    args = parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 使用设备: {device}")

    # 加载模型
    if not os.path.exists(args.weights):
        print(f"[ERROR] 权重文件不存在: {args.weights}")
        sys.exit(1)

    model = CSRNet(training=False)
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    model.to(device)
    model.eval()
    print(f"[INFO] 模型已加载: {args.weights}")

    # 加载数据集
    # 尝试使用 test 目录，如果不存在则用根目录
    if os.path.isdir(os.path.join(args.data_dir, 'test', 'images')):
        eval_dir = args.data_dir
    else:
        eval_dir = args.data_dir

    dataset = CrowdDataset(eval_dir, split='test', is_train=False)
    print(f"[INFO] 测试集大小: {len(dataset)} 张图片")

    # 评估
    print("[INFO] 开始评估...")
    metrics = evaluate(
        model, dataset, device,
        save_vis=args.save_vis,
        vis_dir=args.vis_dir
    )

    # 输出结果
    print(f"\n{'='*40}")
    print(f"评估结果:")
    print(f"  MAE  (平均绝对误差): {metrics['mae']}")
    print(f"  MSE  (均方根误差):   {metrics['mse']}")
    print(f"  SSIM (结构相似性):   {metrics['ssim']}")
    print(f"{'='*40}")

    # 保存到 JSON
    metrics_path = os.path.join(os.path.dirname(args.data_dir), 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f)
    print(f"[INFO] 结果已保存到: {metrics_path}")


if __name__ == '__main__':
    main()
