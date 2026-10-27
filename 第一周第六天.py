import csv
from pathlib import Path
from PIL import Image, UnidentifiedImageError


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

def check_image(width, height, minwidth, minheight):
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
    
def save_records(records, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "width", "height", "result"])
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    return len(records)

def main():
    folder_path = Path(
        r"C:\Users\NeverMind\Desktop\大疆\练习图片"
    )
    output_path = Path(
        r"C:\Users\NeverMind\Desktop\大疆\图片检查结果.csv"
    )

    min_width = 1080
    min_height = 720

    records = []
    fail_count = 0
    counts = {"合格": 0, "不合格": 0, "无效": 0}

    if not folder_path.is_dir():
        print(f"文件夹路径无效：{folder_path}")
        return

    image_paths = find_images(folder_path)

    for path in image_paths:
        info = read_image_info(path)
        if info is None:
            fail_count += 1
            continue
        else:
            result = check_image(info["width"], info["height"], min_width, min_height)
            info["result"] = result
            counts[result] += 1
            records.append(info)

    success_count = len(records)
    print(f"候选数: {len(image_paths)}, 成功数: {success_count}, 失败数: {fail_count}")
    for category, count in counts.items():
        print(f"{category}: {count}")
 
    if success_count > 0:
        qualified_ratio = counts["合格"] / success_count
        print(f"合格比例: {qualified_ratio:.1%}")
    else:
        print("没有可用于尺寸检查的图片")

    save_count = save_records(records, output_path)
    # 8. 调用 save_records，保存到 output_path
    print(f"已保存 {save_count} 条记录：{output_path}")

if __name__ == "__main__":
    main()

#选文件夹，点击想提交的修改文件，点击提交，输入提交信息，点击提交按钮即可。（提交到本地git）
#点击提交并同步可以同步到远程仓库（github）