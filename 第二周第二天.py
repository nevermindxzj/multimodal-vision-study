import sys
import torch

sizes = torch.tensor([
    [1920, 1080],
    [640, 480],
    [1280, 720],
    [1080, 1920],
    [0, 720],
    [2560, 600],
    [-100, 720],
])

print(f"图片形状{sizes.shape}, 图片维度{sizes.ndim}, 图片元素个数{sizes.numel()}, 图片数据类型{sizes.dtype}, 设备类型{sizes.device}")
widths = sizes[:, 0]
heights = sizes[:, 1]
valid = (widths > 0) & (heights > 0)
quality = (widths >= 1280) & (heights >= 720)
print(f"总数: {sizes.size(0)}, 有效数: {valid.sum().item()}, 无效数: {(~valid).sum().item()}, 合格数: {(quality & valid).sum().item()}, 不合格数: {(~quality & valid).sum().item()}")
sizes_valid = sizes[valid]
if sizes_valid.size(0) > 0:
    pexel = sizes_valid[:,0] * sizes_valid[:,1]
    pexel_mean = pexel.float().mean()
    rate = (quality & valid).sum().float()/valid.sum().float()
    print(f"有效图片的宽高：\n{sizes_valid}, \n{pexel}, 有效图片平均像素数: {pexel_mean}, 有效图片中合格图片的比例: {rate:.2%}")
else:
    print("没有有效图片，无法计算合格比例。")

x = torch.tensor([      # 带.是float32，不带是int64    
    [1., 2., 3.],
    [4., 5., 6.],
])

w = torch.tensor([
    [1.],
    [0.],
    [-1.],
])

z = x @ w

print(z)
print(z.shape)