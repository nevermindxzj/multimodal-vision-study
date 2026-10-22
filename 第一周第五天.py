import csv
from PIL import Image,UnidentifiedImageError   #PIL是处理图片的 Python 库
from pathlib import Path  #表示从 Python 自带的 pathlib 模块中导入 Path
def find_images(folder_path):
    folder = Path(folder_path)
    image_paths = []
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                image_paths.append(path)
    else:
        print(f"文件夹不存在或路径不是文件夹：{folder}")
        
    return image_paths

def check_image(width, height, minwidth=1080, minheight=720):
    if width <= 0 or height <= 0:
        return "无效"
    if width < minwidth or height < minheight:
        return "不合格"
    else:
        return "合格"


def read_image_info(image_path):
    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            #print(f"图片信息读取成功：{image_path}")
            return {"filename": image_path.name, 
                    "width": width, 
                    "height": height}
    except UnidentifiedImageError:
        print(f"无法识别的图片文件：{image_path}")
        return None
    except OSError as error:
        print(f"无法打开图片文件：{image_path}, 错误信息: {error}")
        return None

fail_count = 0
Success_count =0
count = {"合格": 0, "不合格": 0, "无效": 0}
records = []

image_paths = find_images(r"C:\Users\NeverMind\Desktop\大疆\练习图片")
for path in image_paths:
    info = read_image_info(path)
    if info is None:
        fail_count += 1
        continue
    Success_count += 1
    result = check_image(info["width"], info["height"])
    info["result"] = result
    count[result] += 1
    records.append(info)
    #print(f"{info['filename']},{info['width']}x{info['height']}, {info['result']}")


def save_records(records, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "width", "height", "result"])
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    return len(records)

output_path = Path(r"C:\Users\NeverMind\Desktop\大疆\图片检查结果.csv")
length = save_records(records, output_path)

read_count = 0
qualified_count = 0

with open(output_path, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for row in reader:
        print(row)  
        width = int(row["width"])
        height = int(row["height"])
        print(f"{row['filename']}: 图片宽度: {width}, 图片高度: {height},图片像素: {width * height}")
        if row["result"] == "合格":
            qualified_count += 1
        read_count += 1

print(f"总共读取了 {read_count} 张图片，其中合格的图片有 {qualified_count} 张。")
if read_count == length:
    print("读取的记录数与保存的记录数一致。")
if qualified_count == count["合格"]:
    print("合格的图片数量与统计结果一致。")