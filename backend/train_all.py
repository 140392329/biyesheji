"""
用全部数据训练 CSRNet（不划分验证集），最大化训练数据利用率。
训练完后直接用输出 sum 作为人数，不需要任何缩放系数。

用法：
    python backend/train_all.py --data_dir data/UCFCrowdCountingDataset --epochs 200
"""
import os, sys, time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.model import CSRNet
from utils.dataset import CrowdDataset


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
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--save_dir', type=str, default='backend/ckpts')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 设备: {device}")

    # 用全部数据训练（裁剪+数据增强）
    dataset = CrowdDataset(args.data_dir, split='test',
                           crop_size=args.crop_size, is_train=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)
    print(f"[INFO] 训练样本数: {len(dataset)} | 裁剪: {args.crop_size}x{args.crop_size}")

    # 模型
    model = CSRNet(training=True).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    best_loss = float('inf')
    log = {'loss': []}

    print(f"\n开始训练 | {args.epochs} epochs | batch={args.batch_size} | lr={args.lr}\n")

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        n = 0
        t0 = time.time()

        for images, targets in loader:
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
        avg_loss = running_loss / n
        elapsed = time.time() - t0
        log['loss'].append(round(avg_loss, 6))

        print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}  "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}  Time: {elapsed:.1f}s")

        # 保存最优
        if avg_loss < best_loss:
            best_loss = avg_loss
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'loss': best_loss,
            }
            torch.save(state, os.path.join(args.save_dir, 'best_model.pth.tar'))
            print(f"  >> 保存最优模型 (loss={best_loss:.4f})")

        # 每 50 轮保存一次
        if (epoch + 1) % 50 == 0:
            torch.save(state, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth.tar'))

    # 保存训练日志
    with open(os.path.join(os.path.dirname(args.data_dir), 'loss_data.json'), 'w') as f:
        json.dump(log, f)

    print(f"\n训练完成! 最优 loss: {best_loss:.4f}")
    print(f"权重保存在: {args.save_dir}/best_model.pth.tar")


if __name__ == '__main__':
    main()
