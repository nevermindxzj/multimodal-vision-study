from pathlib import Path
from PIL import Image
import cv2
import csv

def extract_frames(video_path, output_dir, interval=1.0):
    video_path = Path(video_path)               #"文件夹" / "图片.jpg"        # 两个字符串，报错   
    output_dir = Path(output_dir)               #Path("文件夹") / "图片.jpg"  # 正确：拼接路径
    output_dir.mkdir(parents=True, exist_ok=True) #parents=True：缺少上级目录时一起创建,exist_ok=True：目录已经存在时不报错，不会清空原有内容。
    if not video_path.is_file():
        print(f"文件不存在或者不是普通文件：{video_path}")
        return []

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        cap.release()
        return []   #最终成功执行return的是列表records，后面用了len(records)，所以这里也返回列表

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        print(f"帧率无效，无法估算时长")
        cap.release()
        return []
    else:
        duration = frame_count / fps
        print(f"估计时长：{duration:.2f} 秒")

    if interval < 1 / fps:
        print(f"本次只支持 interval >= 1 / fps, 采样速度超过视频帧")
        cap.release()
        return []
    read_count = 0 
    next_target = 0.0
    saved_count = 0
    records = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index = read_count
        estimated_time = frame_index / fps
        if estimated_time >= next_target:
            filename = f"frame_{saved_count:04d}.jpg"
            image_path = output_dir / filename
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb_frame).save(image_path)

            records.append({"filename":filename, "frame_index":frame_index, "target_time":next_target, "estimated_time":estimated_time})

            saved_count += 1
            next_target += interval
        

        read_count +=1
    print(f"实际读取帧数: {read_count}、保存图片数: {saved_count}")
    cap.release()
    return records

def save_records(records, output_dir):
    output_dir = Path(output_dir)
    cvs_path = output_dir / "frames.csv"
    with open(cvs_path,"w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "frame_index", "target_time", "estimated_time"], )
        writer.writeheader()
        writer.writerows(records) #一次写入整个列表，多一个 s：writerows
        return cvs_path


records = extract_frames(
    r"C:\Users\NeverMind\Desktop\大疆\练习视频\demo.mp4",
    r"C:\Users\NeverMind\Desktop\大疆\抽帧结果_第一次",
    interval=1.0,
)

if len(records) > 0:
    cvs_path = save_records(records, r"C:\Users\NeverMind\Desktop\大疆\抽帧结果_第一次")
    print(f"CSV 路径: {cvs_path}")

# cap.release    # 获取方法，没有执行
# cap.release()  # 执行释放操作

# return         # 返回 None
# return []      # 返回空列表，可以使用 len()