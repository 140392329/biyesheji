import numpy as np
import h5py
import cv2
from scipy.io import loadmat
from scipy.spatial import KDTree


def generate_density_map(image_shape, points, k=4):
    """
    从人头点标注生成密度图。

    Args:
        image_shape: (height, width) 图像尺寸
        points: np.ndarray, shape (N, 2), 每行为 (x, y) 坐标
        k: int, 用于计算自适应 sigma 的最近邻数

    Returns:
        density: np.ndarray, shape (height, width), 密度图
    """
    h, w = image_shape
    density = np.zeros((h, w), dtype=np.float64)

    if len(points) == 0:
        return density

    if len(points) == 1:
        # 只有一个点时使用默认 sigma
        sigma = 15.0
        points_with_sigma = [(points[0], sigma)]
    else:
        # 自适应 sigma：每个点到最近 K 个邻居的平均距离
        tree = KDTree(points)
        points_with_sigma = []
        for pt in points:
            distances, _ = tree.query(pt, k=min(k + 1, len(points)))
            # distances[0] 是到自身的距离(0)，取后面 k 个的均值
            avg_dist = np.mean(distances[1:])
            sigma = max(avg_dist / 2.0, 1.0)  # sigma = avg_knn_dist / 2，保底 1
            points_with_sigma.append((pt, sigma))

    # 对每个点施加高斯核
    for (x, y), sigma in points_with_sigma:
        # 生成高斯核的范围（限制在 3*sigma 内减少计算量）
        kernel_size = int(min(6 * sigma + 1, min(h, w)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        half_k = kernel_size // 2

        # 计算高斯核在图像上的有效区域
        x_int, y_int = int(round(x)), int(round(y))
        x_min = max(0, x_int - half_k)
        x_max = min(w, x_int + half_k + 1)
        y_min = max(0, y_int - half_k)
        y_max = min(h, y_int + half_k + 1)

        if x_min >= x_max or y_min >= y_max:
            continue

        # 生成局部高斯
        gy, gx = np.mgrid[y_min:y_max, x_min:x_max]
        gaussian = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2.0 * sigma ** 2))
        gaussian_sum = gaussian.sum()

        if gaussian_sum > 0:
            # 归一化使积分 = 1（每个点贡献 1 个人）
            gaussian = gaussian / gaussian_sum
            density[y_min:y_max, x_min:x_max] += gaussian

    return density


def load_mat_points(mat_path):
    """
    从 .mat 标注文件加载人头点坐标。

    Args:
        mat_path: .mat 文件路径

    Returns:
        points: np.ndarray, shape (N, 2), 每行为 (x, y)
    """
    mat = loadmat(mat_path)
    # UCF-QNRF 格式：annPoints 字段
    if 'annPoints' in mat:
        points = np.array(mat['annPoints'], dtype=np.float64)
        if points.ndim == 1 and len(points) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        return points
    # 尝试其他常见字段名
    for key in mat:
        if not key.startswith('__'):
            data = np.array(mat[key], dtype=np.float64)
            if data.ndim == 2 and data.shape[1] == 2:
                return data
    return np.zeros((0, 2), dtype=np.float64)


def generate_density_file(img_path, mat_path, output_path):
    """
    为单张图片生成密度图并保存为 .h5 文件。

    Args:
        img_path: 图片路径
        mat_path: .mat 标注路径
        output_path: 输出 .h5 文件路径
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {img_path}")

    h, w = img.shape[:2]
    points = load_mat_points(mat_path)
    density = generate_density_map((h, w), points)

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('density', data=density)

    count = len(points)
    return count, density.sum()
