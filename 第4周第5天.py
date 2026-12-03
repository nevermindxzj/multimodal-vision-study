import numpy as np
from pathlib import Path
import csv

import cv2
import numpy as np
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# mask = np.array([
#     [False, True,  True ],
#     [False, False, True ],
# ])

# ys, xs = np.where(mask)
# print("行号 y：", ys)  # [0 0 1]
# print("列号 x：", xs)  # [1 2 2]
# #表示三个True分别在（0，1）（0，2）（1，2）
# print("面积：", xs.size)#xs.size表示 NumPy 数组 xs 里一共有多少个元素。
# print(f"中心：({xs.mean():.2f}, {ys.mean():.2f})")


def measure_mask(mask):
    ys,xs = np.where(mask)

    if xs.size == 0:
        return 0,None,None
    return xs.size, xs.mean(),ys.mean()

def main():
    project = Path(__file__).resolve().parent
    source = project/"第4周第4天输出"
    output = project/"第4周第5天输出"
    output.mkdir(exist_ok=True)

    with (source/"tracking_records.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # tracking_records.csv，把每一帧的记录读成一个字典，再把这些字典放进列表 rows。

    if len(rows) < 2:
        raise ValueError("需要至少两条采样记录，才能计算回放帧率。")

    interval = float(rows[1]["estimated_time"]) - float(rows[0]["estimated_time"])
    video_path = output/"trajectory.mp4"
    csv_path = output/"trajectory.csv"
    segments = []
    previous_point = None
    writer = None

    try:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        #也可以写成with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            table = csv.writer(f)
            table.writerow(["frame_index", "time_s", "status", "center_x", "center_y", "area_px"])
            for row in rows:
                index = int(row["frame_index"])
                stem = f"frame_{index:06d}"

                # mask 用来算目标的位置，`frame` 用来把这个位置画出来。
                with Image.open(source / f"{stem}_mask.png") as image: #打开掩码图片
                    mask = np.asarray(image.convert("L")) > 0         
                    # gray = image.convert("L")  # 转成灰度图，每个像素用一个亮度值表示
                    # pixels = np.asarray(gray)  # 转成二维 NumPy 数组，形状是 (高度, 宽度)
                    # mask = pixels > 0          # 对每个像素分别判断，得到同样形状的布尔数组

                with Image.open(source / f"{stem}_overlay.jpg") as image:
                    frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)

                area, cx, cy = measure_mask(mask)
                # 当前这一帧的结果写进 trajectory.csv
                table.writerow([index, row["estimated_time"], row["status"], cx, cy, area])
                if index == 24 and area > 0:
                    print(f"第24帧原图中心点坐标:{cx * 720 / 270:.2f},{cy * 1280 / 480:.2f}")
                point = None
                if area > 0:
                    point = (round(cx), round(cy))
                    if previous_point is not None:
                        segments.append((previous_point, point))
                previous_point = point

                for start, end in segments:
                    cv2.line(frame, start ,end ,(0,255,255), 2)
                    #`(0, 255, 255)` 按 OpenCV 的 BGR 顺序表示黄色，`2` 表示线宽为 2 个像素。

                if point is not None:
                    cv2.circle(frame, point, 3,(0,0,255), -1)
                    #这一段在当前帧有中心点时画一个圆。-1 表示填满圆的内部

                if writer is None:
                    h, w = mask.shape
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 1/interval, (w,h))
                #这段代码只在第一次处理画面时执行，用来创建视频写入器 writer。后面每处理好一张画面，就用同一个 writer 把它写进 trajectory.mp4。
                # 下面是一条记录的写入方式，上面是一张图片的写入方式
                # with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                # writer = csv.DictWriter(file, fieldnames=fieldnames)  # 创建一次
                # writer.writeheader()
                # for record in records:
                #     writer.writerow(record)   

                    if not writer.isOpened():
                        raise ValueError(f"写入器打开失败:{video_path}")

                writer.write(frame)
    finally:
        if writer is not None:
            writer.release() #让 OpenCV 把剩余数据写完并关闭视频文件。writer.release()	结束写入; cap.release()	结束读取
    print(f"轨迹记录:{csv_path}")
    print(f"采样帧回访:{video_path}")

if __name__ == "__main__":
    main()


    