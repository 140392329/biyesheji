from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper_figures"
OUT_DIR.mkdir(exist_ok=True)


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf" if bold else r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = font(34, True)
F_HEAD = font(24, True)
F_BODY = font(20)
F_SMALL = font(17)


def rounded_box(draw, xy, fill, outline="#2D3748", radius=16, width=3):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def centered_text(draw, box, text, fnt, fill="#111827", line_gap=6):
    x1, y1, x2, y2 = box
    lines = text.split("\n")
    heights = [draw.textbbox((0, 0), line, font=fnt)[3] for line in lines]
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    y = y1 + (y2 - y1 - total_h) / 2
    for line, h in zip(lines, heights):
        bbox = draw.textbbox((0, 0), line, font=fnt)
        w = bbox[2] - bbox[0]
        draw.text((x1 + (x2 - x1 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + line_gap


def arrow(draw, start, end, color="#374151", width=4):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        s = 12 if x2 >= x1 else -12
        pts = [(x2, y2), (x2 - s, y2 - 8), (x2 - s, y2 + 8)]
    else:
        s = 12 if y2 >= y1 else -12
        pts = [(x2, y2), (x2 - 8, y2 - s), (x2 + 8, y2 - s)]
    draw.polygon(pts, fill=color)


def generate_model_architecture():
    img = Image.new("RGB", (1800, 1050), "#FFFFFF")
    d = ImageDraw.Draw(img)
    d.text((70, 42), "多尺度人群计数模型总体架构", font=F_TITLE, fill="#111827")
    d.text((70, 92), "输入图像经特征提取、空洞卷积密度回归后输出密度图，并通过积分得到预测人数", font=F_BODY, fill="#4B5563")

    y = 235
    boxes = [
        ((70, y, 300, y + 150), "#E0F2FE", "输入图像\nRGB / 视频帧"),
        ((385, y, 655, y + 150), "#DBEAFE", "预处理\n尺寸统一\n归一化"),
        ((745, y, 1055, y + 150), "#EDE9FE", "前端特征提取\nVGG16 前端\n输出 1/8 特征图"),
        ((1150, y, 1465, y + 150), "#FCE7F3", "后端密度回归\n空洞卷积\n扩大感受野"),
        ((1555, y, 1730, y + 150), "#DCFCE7", "密度图\n单通道输出"),
    ]
    for xy, fill, text in boxes:
        rounded_box(d, xy, fill)
        centered_text(d, xy, text, F_BODY)
    for a, b in [((300, y + 75), (385, y + 75)), ((655, y + 75), (745, y + 75)), ((1055, y + 75), (1150, y + 75)), ((1465, y + 75), (1555, y + 75))]:
        arrow(d, a, b)

    # Multi-scale detail band.
    band = (735, 500, 1485, 820)
    rounded_box(d, band, "#F9FAFB", "#6B7280", radius=18, width=2)
    d.text((770, 525), "多尺度特征增强模块（可扩展）", font=F_HEAD, fill="#111827")
    branch_y = 605
    branch_boxes = [
        ((780, branch_y, 930, branch_y + 80), "#FEF3C7", "d = 1\n细节"),
        ((965, branch_y, 1115, branch_y + 80), "#FEF3C7", "d = 2\n局部"),
        ((1150, branch_y, 1300, branch_y + 80), "#FEF3C7", "d = 3\n中尺度"),
        ((1335, branch_y, 1450, branch_y + 80), "#FEF3C7", "d = 6\n上下文"),
    ]
    for xy, fill, text in branch_boxes:
        rounded_box(d, xy, fill, "#92400E", radius=10, width=2)
        centered_text(d, xy, text, F_SMALL)
    merge = (970, 735, 1305, 790)
    rounded_box(d, merge, "#E0E7FF", "#3730A3", radius=10, width=2)
    centered_text(d, merge, "Concat + 1×1 Conv + Residual / SE", F_SMALL)
    for xy, _, _ in branch_boxes:
        arrow(d, ((xy[0] + xy[2]) // 2, xy[3]), ((1138, 735)), color="#92400E", width=3)

    # Output explanation.
    rounded_box(d, (1420, 650, 1728, 790), "#ECFDF5", "#166534", radius=14, width=3)
    centered_text(d, (1420, 650, 1728, 790), "人数估计\nCount = Σ Density Map\n热力图可视化", F_BODY)
    arrow(d, (1642, y + 150), (1574, 650), color="#166534", width=4)

    d.text((70, 955), "说明：图中 d 表示空洞卷积膨胀率；密度图求和得到预测人数。", font=F_SMALL, fill="#4B5563")
    img.save(OUT_DIR / "fig_3_1_model_architecture_original.png", quality=95)


def generate_density_flow():
    img = Image.new("RGB", (1800, 1050), "#FFFFFF")
    d = ImageDraw.Draw(img)
    d.text((70, 42), "密度图生成流程", font=F_TITLE, fill="#111827")
    d.text((70, 92), "由人头点标注生成连续密度图，作为模型训练的监督信号", font=F_BODY, fill="#4B5563")

    # Panel boxes
    panels = [
        (70, 205, 450, 760, "原始图像"),
        (530, 205, 910, 760, "点标注"),
        (990, 205, 1370, 760, "自适应高斯核"),
        (1450, 205, 1730, 760, "真值密度图"),
    ]
    for x1, y1, x2, y2, title in panels:
        rounded_box(d, (x1, y1, x2, y2), "#F9FAFB", "#9CA3AF", radius=18, width=2)
        d.text((x1 + 20, y1 + 20), title, font=F_HEAD, fill="#111827")

    # Original image stylized crowd.
    for i in range(34):
        x = 115 + (i % 7) * 45 + (i // 7) * 5
        y = 360 + (i // 7) * 52
        d.ellipse((x, y, x + 18, y + 18), fill="#2563EB")
        d.rectangle((x + 5, y + 18, x + 13, y + 45), fill="#60A5FA")
    d.rectangle((100, 675, 420, 705), fill="#D1D5DB")
    d.text((125, 690), "场景中存在不同尺度和密度的人群", font=F_SMALL, fill="#374151")

    # Dot annotations.
    dots = []
    for i in range(34):
        x = 590 + (i % 7) * 45 + (i // 7) * 5
        y = 360 + (i // 7) * 52
        dots.append((x + 9, y + 9))
        d.ellipse((x + 5, y + 5, x + 15, y + 15), fill="#DC2626")
    d.text((565, 690), "每个红点表示一个人头中心标注", font=F_SMALL, fill="#374151")

    # Gaussian kernels.
    import math
    for cx, cy in dots[::2]:
        cx += 460
        for r, alpha in [(38, "#FDE68A"), (26, "#F59E0B"), (13, "#DC2626")]:
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=alpha, outline=None)
    d.text((1030, 690), "根据邻近距离调整 σ，密集处核更窄", font=F_SMALL, fill="#374151")

    # Density heatmap stylized.
    heat = Image.new("RGB", (230, 360), "#0B1220")
    hd = ImageDraw.Draw(heat)
    for cx, cy in [(60, 70), (120, 95), (160, 145), (95, 210), (150, 260), (70, 295)]:
        for r, col in [(52, "#1D4ED8"), (35, "#06B6D4"), (23, "#FACC15"), (11, "#EF4444")]:
            hd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    img.paste(heat, (1475, 330))
    d.text((1475, 710), "对密度图求和 = 标注人数", font=F_SMALL, fill="#374151")

    for a, b in [((450, 482), (530, 482)), ((910, 482), (990, 482)), ((1370, 482), (1450, 482))]:
        arrow(d, a, b)

    formula = "D(x) = Σ Gσ(x - xi),    Count = Σ D(x)"
    rounded_box(d, (420, 835, 1380, 915), "#EFF6FF", "#1D4ED8", radius=14, width=2)
    centered_text(d, (420, 835, 1380, 915), formula, F_HEAD, fill="#1E3A8A")
    d.text((70, 955), "说明：xi 为第 i 个人头标注点，Gσ 为归一化高斯核。", font=F_SMALL, fill="#4B5563")
    img.save(OUT_DIR / "fig_3_2_density_map_generation_original.png", quality=95)


if __name__ == "__main__":
    generate_model_architecture()
    generate_density_flow()
    print(OUT_DIR / "fig_3_1_model_architecture_original.png")
    print(OUT_DIR / "fig_3_2_density_map_generation_original.png")
