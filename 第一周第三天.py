from pathlib import Path


def find_images(folder_path):
    folder = Path(folder_path)
    image_paths = []
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}

    # 1. 判断 folder 是否为存在的文件夹
    #    如果不是：打印提示，返回 []

    # 2. 遍历 folder 中的条目

    # 3. 判断是否为文件，后缀是否符合要求

    # 4. 把符合要求的路径加入 image_paths
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                image_paths.append(path)
    else:
        print(f"文件夹不存在或路径不是文件夹：{folder}")
        
    return image_paths


image_paths = find_images(
    r"C:\Users\NeverMind\Desktop\大疆\练习图片"   #r 用来避免反斜杠被当作转义符
)

# 输出每个图片文件的名称和后缀
for image_path in image_paths:
    print(f"文件名: {image_path.name}, 后缀: {image_path.suffix}")
# 输出图片总数
print(f"图片总数: {len(image_paths)}")
