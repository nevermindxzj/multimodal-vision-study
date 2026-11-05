# 第一周第五天：图片尺寸检查、CSV 保存与重新读取核对。

# csv 是 Python 自带的模块，用于读写 CSV 表格文件。
import csv
# Pillow 安装时叫 Pillow，导入时叫 PIL；Image 用于读取图片，异常类型用于识别失败的处理。
from PIL import Image,UnidentifiedImageError   #PIL是处理图片的 Python 库
from pathlib import Path
# Path 将文件路径包装成对象，方便检查文件、遍历目录和获取文件名。from pathlib import Path  #表示从 Python 自带的 pathlib 模块中导入 Path
# 查找当前目录中后缀符合要求的文件，返回 Path 对象列表；不进入子文件夹。
def find_images(folder_path):
    # 把传入的路径转换成 Path 对象；这一步不会创建文件夹。
    folder = Path(folder_path)
    # 空列表用于收集候选图片路径，必须在循环外创建，避免每轮清空。
    image_paths = []
    # 集合保存允许的后缀；后缀包含点，例如 .jpg。
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    # 路径必须是一个存在的文件夹，才能进行遍历。
    if folder.is_dir():
        # 每次拿到当前目录中的一个条目，它可能是文件，也可能是文件夹。
        for path in folder.iterdir():
            # 只保留普通文件；lower() 让 .JPG 等大写后缀也能通过筛选。
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                # append 在列表末尾加入路径；此时尚未检查图片内容能否读取。
                image_paths.append(path)
    else:
        print(f"文件夹不存在或路径不是文件夹：{folder}")
        
    # 把收集结果交给调用者；路径无效时列表仍为空。
    return image_paths

# 根据尺寸返回分类字符串；默认要求宽至少 1080、高至少 720。
def check_image(width, height, minwidth=1080, minheight=720):
    # 任一尺寸非正数就无效；return 会立即结束本次函数调用。
    if width <= 0 or height <= 0:
        return "无效"
    # or 表示任一尺寸低于标准就不合格，等于标准可以通过。
    if width < minwidth or height < minheight:
        return "不合格"
    else:
        return "合格"


# 成功返回图片信息字典，失败返回 None；参数应为 Path 对象。
def read_image_info(image_path):
    # 尝试读取图片；遇到下方匹配的异常时转入对应 except。
    try:
        # with 管理文件资源，离开代码块时自动关闭；return 时也会完成清理。
        with Image.open(image_path) as img:
            # open 先识别文件，load 主动读取像素，便于发现读取时才出现的问题。
            img.load()
            # 拆包得到宽、高，Pillow 的 size 顺序是（宽，高）。
            width, height = img.size
            #print(f"图片信息读取成功：{image_path}")
            # 返回字典保存这张图片的信息；.name 只取文件名，不含目录。
            return {"filename": image_path.name, 
                    "width": width, 
                    "height": height}
    # 文件虽然后缀像图片，但实际内容无法被识别时，在这里处理。
    except UnidentifiedImageError:
        print(f"无法识别的图片文件：{image_path}")
        return None
    # 处理其他文件读取错误；error 保存具体错误信息。
    except OSError as error:
        print(f"无法打开图片文件：{image_path}, 错误信息: {error}")
        return None

# 下面是主流程：初始化计数器和结果列表。
fail_count = 0
# 记录读取成功的数量；成功读取不代表尺寸合格。
Success_count =0
# 字典的键必须与 check_image 返回的分类文字完全一致，包括空格。
count = {"合格": 0, "不合格": 0, "无效": 0}
# 只收集读取成功的图片信息，用于后续 CSV 导出。
records = []

# image_paths 是候选路径列表，其中可能包含读取失败的假图片。
image_paths = find_images(r"C:\Users\NeverMind\Desktop\大疆\练习图片")
# 逐个尝试读取候选文件，而不是把后缀符合要求等同于图片有效。
for path in image_paths:
    # info 是函数返回的字典，失败时则是 None。
    info = read_image_info(path)
    # 读取失败就记录失败数，不再进行尺寸检查。
    if info is None:
        fail_count += 1
        # 跳过本轮剩余代码，继续处理下一张；不会从 image_paths 删除路径。
        continue
    Success_count += 1
    # 按宽高判断分类，使用函数定义时设置的默认标准。
    result = check_image(info["width"], info["height"])
    # 向信息字典添加 result 字段，它会成为 CSV 中的一列。
    info["result"] = result
    # 用分类字符串定位对应计数，例如 result 为“合格”时更新该键。
    count[result] += 1
    # 将完整信息加入结果列表；读取失败的文件不会走到这里。
    records.append(info)
    #print(f"{info['filename']},{info['width']}x{info['height']}, {info['result']}")


# 将字典列表保存为 CSV；返回写入的记录数，供外部核对。
def save_records(records, output_path):
    # w 会创建文件或覆盖原内容；newline="" 将换行交给 csv 模块处理。
    # utf-8 支持中文，后续读取使用相同编码；with 退出时关闭文件。
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        # 创建字典写入器：列名和顺序由 fieldnames 指定，需与字典字段对应。
        writer = csv.DictWriter(file, fieldnames=["filename", "width", "height", "result"])
        # 只写一次表头，所以放在逐条写入的循环外。
        writer.writeheader()
        # records 是字典列表，每次 record 是其中一张图片的信息字典。
        for record in records:
            # 将当前字典写为一行；csv 模块会处理字段中的逗号、引号。
            writer.writerow(record)
    # 返回记录条数，不负责写文件；没有记录时为 0，但文件仍会有表头。
    return len(records)

# 指定结果文件位置；父文件夹需要已经存在。
output_path = Path(r"C:\Users\NeverMind\Desktop\大疆\图片检查结果.csv")
# 调用保存函数，length 接住返回的记录条数。
length = save_records(records, output_path)

# 重新读取保存结果，独立统计，用于核对读写过程。
read_count = 0
qualified_count = 0

# r 表示读取模式，文件必须存在；编码应与写入时匹配。
with open(output_path, "r", encoding="utf-8") as file:
    # 默认将第一行作为列名，后续每一行读成一个字典。
    reader = csv.DictReader(file)
    # row 是 CSV 的一条记录；默认读出的字段值是字符串。
    for row in reader:
        print(row)  
        # 字符串宽度转成整数，才能进行数值运算。
        width = int(row["width"])
        # 高度同样需要转换；宽乘高是像素数量，不是文件字节大小。
        height = int(row["height"])
        print(f"{row['filename']}: 图片宽度: {width}, 图片高度: {height},图片像素: {width * height}")
        # 根据已保存的分类文字重新统计合格数量。
        if row["result"] == "合格":
            qualified_count += 1
        # 每条数据记录都计数，表头不属于 DictReader 迭代的数据行。
        read_count += 1

print(f"总共读取了 {read_count} 张图片，其中合格的图片有 {qualified_count} 张。")
# 核对读取的行数是否等于保存函数返回的行数。
if read_count == length:
    print("读取的记录数与保存的记录数一致。")
# 核对 CSV 中的合格数是否与原始统计一致。
if qualified_count == count["合格"]:
    print("合格的图片数量与统计结果一致。")
