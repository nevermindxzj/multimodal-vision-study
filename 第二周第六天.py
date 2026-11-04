import cv2
from pathlib import Path


def inspect_video(video_path):
    video_path = Path(video_path)

    if not video_path.is_file():
        print(f"文件不存在或不是普通文件：{video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))  #创建一个视频读取对象，命名为 cap。`str()` 把路径对象转成字符串。

    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        cap.release()
        return
    # 获取并输出视频属性
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  #get() 返回数值时通常是浮点数，因此宽、高和帧数使用 int() 转换
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"分辨率：{width} × {height}")
    print(f"帧率：{fps:.3f} FPS")
    print(f"报告帧数：{frame_count}")
    # 判断 FPS，估算时长
    if fps > 0:
        duration = frame_count / fps
        print(f"估算时长：{duration:.2f} 秒")
    else:
        print(f"帧率无效，无法估算时长")
    # 逐帧读取并计数
    read_count = 0
    while True:
        ret , frame = cap.read() #ret：这次成功读取到一帧。frame：读取到的画面，是 NumPy 数组。
        if not ret:
            break
        frame_index = read_count

        if frame_index < 3:  #读取前三帧
            print(f"帧编号：{frame_index}"
                f"帧形状：{frame.shape}"
                f"帧数据类型：{frame.dtype}")
        read_count += 1  
    print(f"实际获取帧数：{read_count}")
    # 比较报告帧数与实际读取帧数
    if read_count == frame_count:
        print(f"报告帧数与实际读取帧数相同")
    else:
        print(f"报告帧数与实际读取帧数不同")
    cap.release()


inspect_video(
    r"C:\Users\NeverMind\Desktop\大疆\练习视频\demo.mp4"
)