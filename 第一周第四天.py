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
    print(f"{info['filename']},{info['width']}x{info['height']}, {info['result']}")

if len(image_paths) == 0:
    print("没有图片")

print(f"总计: 成功 {Success_count}, 失败 {fail_count}")
print(f"合格：{count['合格']} 张")
print(f"不合格：{count['不合格']} 张")  
print(f"无效：{count['无效']} 张")
total = Success_count
qualified = count["合格"]

if Success_count == 0:
    print("没有可用于尺寸检查的图片")
else:
    qualification_rate = qualified / total
    print(f"合格比例: {qualification_rate:.1%}")
