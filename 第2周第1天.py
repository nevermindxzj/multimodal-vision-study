import numpy as np
from PIL import Image
sizes = np.array([
    [1920, 1080],
    [640, 480],
    [1280, 720],
    [1080, 1920],
    [0, 720],
    [2560, 600],
    [-100, 720],
])
widths = sizes[:, 0]
heights = sizes[:, 1]
valid = (widths > 0) & (heights > 0)
print(f"图片形状{sizes.shape}, 图片维度{sizes.ndim}, 图片大小{sizes.size}, 图片数据类型{sizes.dtype}")
# quality = np.where(valid, np.where((widths >= 1080) & (heights >= 720), "合格", "不合格"), "无效")
quality = (widths >= 1280) & (heights >= 720)
count_all = widths.size
count_valid = np.sum(valid)
count_invalid = np.sum(~valid)
count_qualified = np.sum(quality & valid)
count_unqualified = np.sum(~quality & valid)
print(f"总数: {count_all}, 有效数: {count_valid}, 无效数: {count_invalid}, 合格数: {count_qualified}, 不合格数: {count_unqualified}")

if count_valid > 0:
    valid_sizes = sizes[valid]
    qualified_sizes = sizes[quality & valid]
    pixel = valid_sizes[:, 0] * valid_sizes[:, 1]
    mean_pixel = np.mean(pixel)  #np.mean(pixel) 和 pixel.mean() 都可以计算平均值
    print(f"有效图片的宽高：\n{valid_sizes}, \n{pixel}, 有效图片平均像素数: {mean_pixel}")
    rate = count_qualified / count_valid 
    print(f"有效图片中合格图片的比例: {rate:.2%}")
else:
    print("没有有效图片，无法计算合格比例。")

