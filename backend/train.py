"""
CSRNet 人群计数模型训练脚本。

支持两种模式：
1. 标准模式：data_dir 下有 train/ 和 test/ 子目录
2. K-fold 模式：只有单个目录（如 UCFCrowdCountingDataset），使用 --fold 进行交叉验证

用法：
    # 标准训练
    python backend/train.py --data_dir data/UCF-QNRF_ECCV18 --epochs 200

    # K-fold 交叉验证（50 张小数据集）
    python backend/train.py --data_dir data/UCFCrowdCountingDataset --epochs 200 --fold 0

    # 断点续训
    python backend/train.py --data_dir data/UCFCrowdCountingDataset --resume backend/ckpts/checkpoint_epoch_50.pth.tar
"""

import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model import CSRNet
from utils.dataset import CrowdDataset, CrowdSubset, get_kfold_splits


def parse_args():
    parser = argparse.ArgumentParser(description='CSRNet 人群计数训练')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据集根目录')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--crop_size', type=int, default=256,
                        help='训练裁剪尺寸')
    parser.add_argument('--fold', type=int, default=-1,
                        help='K-fold 交叉验证折数 (-1 表示使用标准 train/test 划分)')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='K-fold 总折数')
    parser.add_argument('--save_dir', type=str, default='backend/ckpts',
                        help='模型保存目录')
    parser.add_argument('--save_interval', type=int, default=50,
                        help='每隔多少 epoch 保存一次 checkpoint')
    parser.add_argument('--resume', type=str, default='',
                        help='恢复训练的 checkpoint 路径')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader 工作线程数')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--patience', type=int, default=30,
                        help='早停耐心值（验证MAE无改善的连续epoch数）')
    return parser.parse_args()


def set_seed(seed):
    """设置随机种子，保证可复现"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(args):
    """构建训练和验证的 DataLoader"""
    use_kfold = args.fold >= 0
    has_train_test = (os.path.isdir(os.path.join(args.data_dir, 'train', 'images'))
                      and os.path.isdir(os.path.join(args.data_dir, 'test', 'images')))

    if use_kfold or not has_train_test:
        # K-fold 模式
        if args.fold < 0:
            args.fold = 0
        print(f"[INFO] 使用 {args.n_folds}-fold 交叉验证，当前折: {args.fold}")

        # 创建完整数据集（训练模式）
        full_dataset = CrowdDataset(
            args.data_dir, split='test', crop_size=args.crop_size, is_train=True
        )

        # 获取 fold 划分
        splits, _ = get_kfold_splits(args.data_dir, n_folds=args.n_folds, seed=args.seed)
        train_idx, val_idx = splits[args.fold]

        print(f"[INFO] 训练集: {len(train_idx)} 张, 验证集: {len(val_idx)} 张")

        # 创建子集
        train_dataset = CrowdSubset(full_dataset, train_idx)
        val_full = CrowdDataset(args.data_dir, split='test', crop_size=args.crop_size, is_train=False)
        val_dataset = CrowdSubset(val_full, val_idx)

    else:
        # 标准 train/test 模式
        print("[INFO] 使用标准 train/test 划分")
        train_dataset = CrowdDataset(
            args.data_dir, split='train', crop_size=args.crop_size, is_train=True
        )
        val_dataset = CrowdDataset(
            args.data_dir, split='test', crop_size=args.crop_size, is_train=False
        )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def resize_density(target, output_size):
    """
    将目标密度图下采样到与模型输出相同的尺寸，
    保持密度积分守恒（总人数不变）。

    Args:
        target: (B, 1, H, W) 目标密度图
        output_size: (h, w) 模型输出尺寸
    """
    import torch.nn.functional as F
    h, w = output_size
    target_h, target_w = target.shape[2], target.shape[3]
    scale_h = target_h // h
    scale_w = target_w // w
    if scale_h > 1 or scale_w > 1:
        target = F.avg_pool2d(target, kernel_size=(scale_h, scale_w), stride=(scale_h, scale_w))
        target = target * scale_h * scale_w
    if target.shape[2] != h or target.shape[3] != w:
        target = F.interpolate(target, size=(h, w), mode='bilinear', align_corners=False)
        target = target * (target_h * target_w) / (h * w)
    return target


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    mae_sum = 0.0
    n_samples = 0

    for batch_idx, (images, targets) in enumerate(train_loader):
        images = images.to(device)
        targets = targets.to(device)

        # 前向传播
        outputs = model(images)
        # 对齐目标密度图尺寸
        targets_resized = resize_density(targets, outputs.shape[2:])
        loss = criterion(outputs, targets_resized)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        # MAE: 比较下采样后密度图的总和
        for i in range(batch_size):
            pred_count = outputs[i].sum().item()
            gt_count = targets_resized[i].sum().item()
            mae_sum += abs(pred_count - gt_count)
            n_samples += 1

        if (batch_idx + 1) % 10 == 0:
            avg_loss = running_loss / n_samples
            avg_mae = mae_sum / n_samples
            print(f"  Batch [{batch_idx + 1}/{len(train_loader)}] "
                  f"Loss: {avg_loss:.4f} MAE: {avg_mae:.2f}")

    epoch_loss = running_loss / n_samples
    epoch_mae = mae_sum / n_samples
    return epoch_loss, epoch_mae


@torch.no_grad()
def validate(model, val_loader, criterion, device):
    """验证一个 epoch"""
    model.eval()
    running_loss = 0.0
    mae_sum = 0.0
    mse_sum = 0.0
    n_samples = 0

    for images, targets in val_loader:
        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)
        targets_resized = resize_density(targets, outputs.shape[2:])
        loss = criterion(outputs, targets_resized)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        for i in range(batch_size):
            pred_count = outputs[i].sum().item()
            gt_count = targets_resized[i].sum().item()
            mae_sum += abs(pred_count - gt_count)
            mse_sum += (pred_count - gt_count) ** 2
            n_samples += 1

    epoch_loss = running_loss / n_samples
    epoch_mae = mae_sum / n_samples
    epoch_mse = np.sqrt(mse_sum / n_samples)  # RMSE
    return epoch_loss, epoch_mae, epoch_mse


def save_checkpoint(model, optimizer, epoch, mae, save_path):
    """保存 checkpoint"""
    state = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_mae': mae,
    }
    torch.save(state, save_path)
    print(f"[INFO] Checkpoint 已保存: {save_path}")


def main():
    args = parse_args()
    set_seed(args.seed)

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 使用设备: {device}")

    # 构建数据集
    train_loader, val_loader = build_dataloaders(args)

    # 构建模型
    model = CSRNet(training=True)
    model = model.to(device)
    print(f"[INFO] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数 & 优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    # 恢复训练
    start_epoch = 0
    best_mae = float('inf')
    patience_counter = 0
    train_log = {'train_mae': [], 'val_mae': []}

    if args.resume and os.path.exists(args.resume):
        print(f"[INFO] 恢复训练: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_mae = ckpt.get('best_mae', float('inf'))
        print(f"[INFO] 从 epoch {start_epoch} 继续, 当前最佳 MAE: {best_mae:.2f}")

    # 训练循环
    print(f"\n{'='*60}")
    print(f"开始训练 | epochs: {args.epochs} | batch_size: {args.batch_size} | lr: {args.lr}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # 训练
        train_loss, train_mae = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 验证
        val_loss, val_mae, val_rmse = validate(
            model, val_loader, criterion, device
        )

        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        elapsed = time.time() - t0

        # 记录日志
        train_log['train_mae'].append(round(train_mae, 4))
        train_log['val_mae'].append(round(val_mae, 4))

        print(f"\nEpoch [{epoch + 1}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train MAE: {train_mae:.2f} | "
              f"Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f} | "
              f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

        # 保存最优模型 + 早停
        if val_mae < best_mae:
            best_mae = val_mae
            patience_counter = 0
            best_path = os.path.join(args.save_dir, 'best_model.pth.tar')
            save_checkpoint(model, optimizer, epoch, best_mae, best_path)
            print(f"  >> 新最优模型! MAE: {best_mae:.2f}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n早停触发：验证 MAE 已连续 {args.patience} 个 epoch 无改善")
                break

        # 定期保存
        if (epoch + 1) % args.save_interval == 0:
            ckpt_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch + 1}.pth.tar')
            save_checkpoint(model, optimizer, epoch, val_mae, ckpt_path)

        # 保存训练日志（兼容前端 loss_data.json 格式）
        log_path = os.path.join(os.path.dirname(args.data_dir), 'loss_data.json')
        with open(log_path, 'w') as f:
            json.dump(train_log, f)

    print(f"\n{'='*60}")
    print(f"训练完成! 最佳验证 MAE: {best_mae:.2f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
