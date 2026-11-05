import json
import subprocess #启动 ffprobe
import csv
from pathlib import Path

#记录csv的函数
def save_records(records, csv_path):
    with open(csv_path,"w", newline="", encoding = "utf-8") as file:
        writer = csv.DictWriter(file, fieldnames= ["frame_index", "timestamp_time", "relative_time"])
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    return len(records)

# ffprobe 查看信息
ffprobe_path = Path(r"D:\tools\ffmpeg\bin\ffprobe.exe") #ffprobe 查看信息

video_path = Path(r"C:\Users\NeverMind\Desktop\大疆\练习视频\demo.mp4")


ffprobe_command = [str(ffprobe_path),#要运行哪个程序。`Path` 转成字符串后传入。
               "-v","error", #减少日志，只显示错误级别的日志。
               "-select_streams","v:0",  #选择第一个视频流。一个 MP4 文件可能同时包含视频流、音频流等，今天只处理画面。
               "-show_frames", #要求输出解码帧的信息。
               "-show_entries","frame=best_effort_timestamp_time", #只关注帧信息中的这个时间字段。某个帧是视频的第几秒 
               "-of","json",  #让结果按 JSON 格式输出，方便 Python 解析。
               str(video_path),]  #指定输入视频。
#先掌握：程序位置、输入文件、要求输出哪些信息、用什么格式输出


# 调用外部程序，获取 JSON 文本
result = subprocess.run(ffprobe_command,
                        capture_output = True,
                        text = True,
                        encoding = "utf-8",
                        check = True,)


data = json.loads(result.stdout) #字符串转换成 Python 的字典和列表
# data                         # 最外层字典
# data["frames"]               # 帧信息列表
# data["frames"][0]            # 第一帧的字典
# data["frames"][0]["best_effort_timestamp_time"]
#                              # 第一帧的时间字符,也就是第一帧的时候是视频的第几秒记为timestamp

frames = data["frames"]

first_timestamp = None
previous_timestamp = None
records = []

for index, frame in enumerate(frames):#enumerate()：同时取得编号和元素 ，frames([:5]):前五帧


    if "best_effort_timestamp_time" not in frame:
        print(f"第 {index} 帧缺少时间信息")
        records.append({"frame_index" : index, "timestamp_time":  "", "relative_time": ""}) #记录数据到records
        previous_timestamp = None #中间有一帧缺失，就不能用上一帧的时间了
        continue
    
    timestamp = float(frame["best_effort_timestamp_time"]) #timestamp 是从 ffprobe 返回的当前帧信息字典 frame 中取出的时间值，需要先定义
    if first_timestamp is None:
        first_timestamp = timestamp
    relative_time = timestamp - first_timestamp
    records.append({"frame_index" : index, "timestamp_time": timestamp, "relative_time": relative_time}) #记录数据到records
   
    if index < 5:
        print(f"帧编号{index}"
              f"显示时间{timestamp:.6f}秒"
              f"相对时间{relative_time:.6f}秒")
        if previous_timestamp is not None:
            gap = timestamp - previous_timestamp
            print(f"与上一帧间隔{gap:.6f}秒")

    previous_timestamp = timestamp


#导出 CSV，先保存csv在抽帧
csv_path = video_path.parent / "帧时间记录.csv"
count = save_records(records,csv_path)
print(f"已保存 {count} 条帧时间记录：{csv_path}")



#ffmpeg 抽帧时
ffmpeg_path = Path(r"D:\tools\ffmpeg\bin\ffmpeg.exe") #抽帧时使用 ffmpeg
output_dir = video_path.parent / "FFmpeg抽帧_第一次" #这一行只生成路径，不会创建文件夹
#等效于
#output_dir = Path(r"C:\Users\NeverMind\Desktop\大疆\练习视频\FFmpeg抽帧_第一次")
output_dir.mkdir(parents=True, exist_ok=True) 

ffmpeg_command = [str(ffmpeg_path),#列表第一项是程序路径，后面是它的参数。
           "-hide_banner",       # 隐藏版本、编译配置等信息
           "-loglevel", "error", # 只显示错误，不显示普通日志和进度
           "-n", #	如果已有同名输出文件，不覆盖并退出
           "-i",str(video_path), #-i 指定输入，后面跟视频路径
           "-vf","fps=1",#使用视频滤镜，将输出采样频率设为每秒一帧
           str(output_dir/"frame_%04d.jpg"),] #指定输出目录与图片命名规则

subprocess.run(ffmpeg_command, check=True)


