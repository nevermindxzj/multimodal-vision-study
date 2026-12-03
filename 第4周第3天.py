from pathlib import Path
import csv

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

def calculate_iou(box_a,box_b):
     # 交集左上角：取较大的坐标
    left = max(box_a[0],box_b[0])
    top = max(box_a[1],box_b[1])
     # 交集右下角：取较小的坐标
    right = min(box_a[2],box_b[2])
    bottom = min(box_a[3],box_b[3])

     # 不相交时，交集宽或高按0处理
    intersection_width = max(0,right - left)
    intersection_height = max(0,bottom - top)

    intersection = intersection_width*intersection_height

    area_a = (box_a[2] - box_a[0])*(box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0])*(box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection/union


def detect_image(model, preprocess, categories, image_path, output_dir, threshold):

    with Image.open(image_path) as source: #打开图片，将它转换为RGB格式，并在结束后自动关闭原图片文件
        image = source.convert("RGB")

    image_tensor = preprocess(image)

    with torch.no_grad():
        # 输入是图片张量的列表
        # 输出也是列表，[0]取得第一张图片的检测结果
        prediction = model([image_tensor])[0]

    print(f"\n图片:{image_path.name}")
    print(f"输入张量形状:{image_tensor.shape}")
    print(f"框数组形状:{prediction['boxes'].shape}")  #外面双引号，里面单引号

    #先复制图片，再创建一个可以在副本上画图、写字的工具。
    result_image = image.copy()
    draw = ImageDraw.Draw(result_image)

    records = []

    for box, lable, score in zip(prediction["boxes"], prediction["labels"], prediction["scores"]):
        if score.item() < threshold:
            continue

        x1, y1, x2, y2 = box.tolist()
        class_name = categories[lable.item()]

        print(f"类别：{class_name}"
              f"分数：{score.item():.3f}"
              f"坐标：{x1,y1,x2,y2}")

        draw.rectangle([x1,y1,x2,y2], outline="red", width = 3,)       
        draw.text((x1, max(0,y1-12)), f"{class_name}{score.item():.2f}", fill="red")

        records.append({
            "filename":image_path.name,
            "class_name":class_name,
            "score":score.item(),
            "x1":x1,
            "y1":y1,
            "x2":x2,
            "y2":y2,
        })

    output_dir.mkdir(parents = True, exist_ok = True)

    image_output = output_dir/f"{image_path.stem}{threshold}_detected.jpg" #image_path.stem 取文件名，去掉最后的扩展名：
    csv_output = output_dir/f"{image_path.stem}{threshold}_detected.csv"
    result_image.save(image_output)

    with open(csv_output, "w", newline="", encoding="utf-8-sig",) as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "class_name", "score", "x1", "y1", "x2", "y2"],)

        writer.writeheader()
        writer.writerows(records)

    print("保留的检测数量：", len(records))
    print("结果图片：", image_output)
    print("检测记录：", csv_output)

    return records


def main():
    base_dir = Path(__file__).resolve().parent

    image_dir = base_dir/"分类实验"/"val"/"cat"

    image_paths = sorted(path 
                         for path in image_dir.iterdir()
                         if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})

    if not image_paths:
        raise ValueError(f"没有找到图片:{image_dir}")

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT

    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()

    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    detect_image(model, preprocess, categories, image_path=image_paths[0], output_dir=base_dir/"第四周第三天输出", threshold=0.7,)


if __name__ == "__main__":
    main()


#检测：这一帧中有两只猫，各自在什么位置。
#实例分割：分别标出两只猫占据的像素。
#跟踪：连续判断哪只是猫1、哪只是猫2，形成轨迹。

# score是模型输出的置信分数，用于筛选检测结果。
# IoU是两个区域的交集面积除以并集面积，用于衡量重叠程度。
# 高分不等于高IoU，也不等于实际准确率高。