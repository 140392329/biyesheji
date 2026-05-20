"""
在官方预训练权重基础上微调 CSRNet。

用法：
    python backend/finetune.py --data_dir data/UCFCrowdCountingDataset --pretrained backend/ckpts/PartAmodel_best.pth.tar --epochs 100
"""
import os, sys, time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.model import CSRNet
from utils.dataset import CrowdDataset, CrowdSubset, get_kfold_splits


def resize_density(target, output_size):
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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--pretrained', type=str, default='backend/ckpts/PartAmodel_best.pth.tar')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--patience', type=int, default=15,
                        help='早停耐心值')
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--save_dir', type=str, default='backend/ckpts')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 设备: {device}")

    # 加载预训练权重
    model = CSRNet(training=False).to(device)
    if os.path.exists(args.pretrained):
        ckpt = torch.load(args.pretrained, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        print(f"[INFO] 已加载预训练权重: {args.pretrained}")
    else:
        print(f"[WARN] 预训练权重不存在: {args.pretrained}，从头训练")

    criterion = nn.MSELoss()
    # 前端用更小的学习率（已有 VGG16 特征），后端用正常学习率
    optimizer = torch.optim.SGD([
        {'params': model.frontend.parameters(), 'lr': args.lr * 0.1},
        {'params': model.backend.parameters(), 'lr': args.lr},
        {'params': model.output_layer.parameters(), 'lr': args.lr},
    ], momentum=0.9, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    # 优先用标准 train/test 划分，否则 K-fold
    has_train_test = (os.path.isdir(os.path.join(args.data_dir, 'train', 'images'))
                      and os.path.isdir(os.path.join(args.data_dir, 'test', 'images')))

    if has_train_test:
        train_set = CrowdDataset(args.data_dir, split='train', crop_size=args.crop_size, is_train=True)
        val_set = CrowdDataset(args.data_dir, split='test', crop_size=args.crop_size, is_train=False)
    else:
        full_dataset = CrowdDataset(args.data_dir, split='test', crop_size=args.crop_size, is_train=True)
        val_dataset = CrowdDataset(args.data_dir, split='test', crop_size=args.crop_size, is_train=False)
        splits, _ = get_kfold_splits(args.data_dir, n_folds=5, seed=args.seed)
        train_idx, val_idx = splits[0]
        train_set = CrowdSubset(full_dataset, train_idx)
        val_set = CrowdSubset(val_dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=True)

    print(f"[INFO] 训练: {len(train_set)} 张 | 验证: {len(val_set)} 张")

    best_mae = float('inf')
    patience_counter = 0
    log = {'train_loss': [], 'val_mae': []}

    print(f"\n开始微调 | {args.epochs} epochs | lr={args.lr}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        # 训练
        model.train()
        running_loss = 0.0
        n = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            targets_resized = resize_density(targets, outputs.shape[2:])
            loss = criterion(outputs, targets_resized)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            n += images.size(0)

        scheduler.step()
        train_loss = running_loss / n

        # 验证
        model.eval()
        mae_sum = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                outputs = model(images)
                pred_count = outputs.sum().item()
                gt_count = targets.sum().item()
                mae_sum += abs(pred_count - gt_count)

        val_mae = mae_sum / len(val_set)
        elapsed = time.time() - t0

        log['train_loss'].append(round(train_loss, 6))
        log['val_mae'].append(round(val_mae, 2))

        print(f"Epoch [{epoch+1}/{args.epochs}] "
              f"Loss: {train_loss:.4f} | Val MAE: {val_mae:.2f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | Time: {elapsed:.1f}s")

        if val_mae < best_mae:
            best_mae = val_mae
            patience_counter = 0
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_mae': best_mae,
            }
            torch.save(state, os.path.join(args.save_dir, 'finetuned_best.pth.tar'))
            print(f"  >> 新最优! MAE: {best_mae:.2f}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n早停: Val MAE 已连续 {args.patience} 轮无改善，停在最优轮次")
                break

    with open(os.path.join(os.path.dirname(args.data_dir), 'loss_data.json'), 'w') as f:
        json.dump(log, f)

    print(f"\n微调完成! 最佳 Val MAE: {best_mae:.2f}")
    print(f"权重: {args.save_dir}/finetuned_best.pth.tar")


if __name__ == '__main__':
    main()
