import os
import glob

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat

from utils.density import generate_density_map


class CrowdDataset(Dataset):
    """
    人群计数数据集加载器。

    支持两种数据目录结构：
    1. 标准模式：data_dir/train/images/, data_dir/test/images/
    2. 单目录模式：data_dir/images/, data_dir/ground_truth/
       （配合 K-fold 交叉验证使用）
    """

    def __init__(self, data_dir, split='train', crop_size=256,
                 transform=None, is_train=True):
        """
        Args:
            data_dir: 数据集根目录
            split: 'train' 或 'test'
            crop_size: 训练时随机裁剪的尺寸
            transform: 额外的数据增强（暂未使用）
            is_train: 是否为训练模式（训练时做裁剪+翻转增强）
        """
        self.crop_size = crop_size
        self.is_train = is_train
        self.transform = transform

        # 判断目录结构
        train_img_dir = os.path.join(data_dir, 'train', 'images')
        test_img_dir = os.path.join(data_dir, 'test', 'images')

        if os.path.isdir(train_img_dir) and os.path.isdir(test_img_dir):
            # 标准 train/test 划分
            img_dir = train_img_dir if split == 'train' else test_img_dir
            gt_dir = os.path.join(data_dir, split, 'ground_truth')
        elif os.path.isdir(test_img_dir):
            # 只有 test 子目录（如 UCFCrowdCountingDataset）
            img_dir = test_img_dir
            gt_dir = os.path.join(data_dir, 'test', 'ground_truth')
        else:
            # 单目录模式（data_dir/images/, data_dir/ground_truth/）
            img_dir = os.path.join(data_dir, 'images')
            gt_dir = os.path.join(data_dir, 'ground_truth')

        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"图片目录不存在: {img_dir}")

        # 收集所有图片路径
        self.img_paths = sorted(
            glob.glob(os.path.join(img_dir, '*.jpg'))
            + glob.glob(os.path.join(img_dir, '*.png'))
            + glob.glob(os.path.join(img_dir, '*.jpeg'))
        )

        # 构建 ground truth 路径映射
        self.gt_paths = {}
        self.h5_paths = {}
        densities_dir = os.path.join(os.path.dirname(gt_dir), 'densities')

        for img_path in self.img_paths:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            # .mat 标注路径（兼容 _ann 后缀）
            mat_path = os.path.join(gt_dir, basename + '.mat')
            if not os.path.exists(mat_path):
                mat_path = os.path.join(gt_dir, basename + '_ann.mat')
            if os.path.exists(mat_path):
                self.gt_paths[img_path] = mat_path
            # 预生成 .h5 密度图路径
            h5_path = os.path.join(densities_dir, basename + '.h5')
            if os.path.exists(h5_path):
                self.h5_paths[img_path] = h5_path

        # 只保留有标注的图片
        self.img_paths = [p for p in self.img_paths if p in self.gt_paths]

        print(f"[Dataset] 加载 {split} 集: {len(self.img_paths)} 张图片")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]

        # 读取图片
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 获取密度图
        density = self._get_density_map(img_path)

        # 训练模式：随机裁剪 + 翻转 + 颜色增强
        if self.is_train:
            img, density = self._random_crop(img, density)
            img, density = self._random_flip(img, density)
            img = self._color_jitter(img)

        # 归一化图片：[0, 255] -> [-1, 1]
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img).float()

        # 密度图：HWC -> 1HW
        density = torch.from_numpy(density).float().unsqueeze(0)

        return img, density

    def _get_density_map(self, img_path):
        """获取密度图：优先加载预生成的 .h5，否则从 .mat 在线生成"""
        # 优先使用预生成的 .h5 密度图
        if img_path in self.h5_paths:
            h5_path = self.h5_paths[img_path]
            with h5py.File(h5_path, 'r') as f:
                density = np.array(f['density'], dtype=np.float64)
            return density

        # 从 .mat 标注在线生成
        mat_path = self.gt_paths[img_path]
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        # 读取点标注
        mat = loadmat(mat_path)
        if 'annPoints' in mat:
            points = np.array(mat['annPoints'], dtype=np.float64)
            if points.ndim == 1:
                points = np.zeros((0, 2), dtype=np.float64)
        else:
            points = np.zeros((0, 2), dtype=np.float64)

        density = generate_density_map((h, w), points)
        return density

    def _random_crop(self, img, density):
        """随机裁剪 256×256 的 patch"""
        h, w = img.shape[:2]
        crop_h, crop_w = self.crop_size, self.crop_size

        # 图片比裁剪尺寸小则 pad
        if h < crop_h or w < crop_w:
            pad_h = max(crop_h - h, 0)
            pad_w = max(crop_w - w, 0)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
            density = np.pad(density, ((0, pad_h), (0, pad_w)), mode='constant')
            h, w = img.shape[:2]

        # 随机选择裁剪起点（偏向人多的区域）
        y = np.random.randint(0, h - crop_h + 1)
        x = np.random.randint(0, w - crop_w + 1)

        img_crop = img[y:y + crop_h, x:x + crop_w]
        density_crop = density[y:y + crop_h, x:x + crop_w]

        return img_crop, density_crop

    @staticmethod
    def _random_flip(img, density):
        """随机水平翻转"""
        if np.random.random() < 0.5:
            img = np.fliplr(img).copy()
            density = np.fliplr(density).copy()
        return img, density

    @staticmethod
    def _color_jitter(img, brightness=0.2, contrast=0.2):
        """随机亮度和对比度扰动（在归一化之前，img 为 uint8 范围）"""
        if np.random.random() < 0.5:
            # 亮度扰动
            factor = 1.0 + np.random.uniform(-brightness, brightness)
            img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        if np.random.random() < 0.5:
            # 对比度扰动
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            mean_val = gray.mean()
            factor = 1.0 + np.random.uniform(-contrast, contrast)
            img = np.clip((img.astype(np.float32) - mean_val) * factor + mean_val, 0, 255).astype(np.uint8)
        return img


def get_kfold_splits(data_dir, n_folds=5, seed=42):
    """
    对单目录数据集进行 K-fold 划分。

    Returns:
        list of (train_indices, val_indices) tuples
    """
    img_dir = os.path.join(data_dir, 'images')
    if not os.path.isdir(img_dir):
        img_dir = os.path.join(data_dir, 'test', 'images')

    all_images = sorted(
        glob.glob(os.path.join(img_dir, '*.jpg'))
        + glob.glob(os.path.join(img_dir, '*.png'))
    )

    n = len(all_images)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)
    fold_size = n // n_folds

    splits = []
    for i in range(n_folds):
        val_start = i * fold_size
        val_end = val_start + fold_size if i < n_folds - 1 else n
        val_idx = indices[val_start:val_end]
        train_idx = np.concatenate([indices[:val_start], indices[val_end:]])
        splits.append((train_idx.tolist(), val_idx.tolist()))

    return splits, all_images


class CrowdSubset(Dataset):
    """从 CrowdDataset 中选取子集（用于 K-fold 划分）"""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        # 复用父数据集的属性
        self.crop_size = dataset.crop_size
        self.is_train = dataset.is_train
        self.img_paths = [dataset.img_paths[i] for i in indices]
        self.gt_paths = dataset.gt_paths
        self.h5_paths = dataset.h5_paths

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_index = self.indices[index]
        return self.dataset[real_index]
