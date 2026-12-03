from pathlib import Path
import csv

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from 第四周第三天 import calculate_iou


def choose_target(prediction, target_id, previous_box):
    # 保留指定类别、分数至少0.7的候选
    valid = (
        (prediction["labels"] == target_id)
        & (prediction["scores"] >= 0.7)
    )

    candidates = torch.where(valid)[0].tolist()    #(tensor([1, 3]),)-->tensor([1, 3])--> [1, 3]
    #[0] 表示第一维的索引张量
    #torch.where(条件)                # 返回True所在的位置
    #torch.where(条件, 成立时取值, 不成立时取值)  # 返回选择后的数值
    if not candidates:
        return None, None

    if not previous_box:
        selected =  max(candidates, key = lambda i : prediction["scores"][i].item(),)
        #它不是选择最大的索引，而是根据 key 指定的规则选择候选。
        # key=：指定按什么比较大小。
        # lambda i:：定义一个简短函数，输入是候选索引 i。
        # prediction["scores"][i]：取第 i 个目标的置信度。
        # 比较候选目标时，以每个目标的置信度作为比较依据。
        # 候选索引1 → 分数0.80; 候选索引3 → 分数0.95     max()返回的是候选索引 3，不是分数 0.95。
        return selected, None

    selected = max(candidates, key = lambda i:calculate_iou(previous_box, prediction["boxes"][i].tolist(),),)#返回的是个数字
    match_iou = calculate_iou(previous_box, prediction["boxes"][selected].tolist())

    if match_iou < 0.1:
        return None, match_iou

    return selected, match_iou


def main():
    base_dir = Path(__file__).resolve().parent
    video_path = base_dir / "练习视频"/"subject.mp4"
    output_dir = base_dir / "第四周第四天输出"
    output_dir.mkdir(parents=True, exist_ok=True)

    target_name = "person"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"推理设备：{device}")

    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    categories = weights.meta["categories"]   # 从预训练权重的信息中，取出类别名称列表，保存为 categories。
    target_id = categories.index(target_name) # 查找 "target_name" 在列表中的位置，得到模型使用的类别编号。

    model = maskrcnn_resnet50_fpn(
        weights = weights,
        min_size = 320,
        max_size = 480,
        box_detections_per_img = 10,#每张图片最多保留10个输出实例。
    ).to(device)
    # min_size=320 是内部缩放的短边目标，`max_size=480` 是长边限制；两者需要共同满足，所以不是把所有画面强制变成320×480。
    
    model.eval()
    preprocess = weights.transforms()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError(f"视频无法打开：{video_path}")

    records = []
    previous_box = None
    frame_index = 0
    sampled_count = 0

    try: #try尝试执行下面的代码；如果发生指定的错误，就交给 except 处理。finally 表示：无论正常结束还是发生异常，都执行
        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("无法获得有效FPS")

        sampled_step = max(1,round(fps*0.2)) #max(1, ...)：保证间隔为1帧或者round(fps*0.2)帧
        #fps * 0.2：计算0.2秒对应的帧数,round(...)：四舍五入为整数,

        while sampled_count < 5:
            success, frame = cap.read()
            #
            #
            #break结束整个当前循环；`continue`跳过本次循环剩余代码，开始下一次循环。
            if not success:
                break

            current_index = frame_index #先保存当前帧序号，再把计数推进到下一帧。
            frame_index += 1

            if current_index % sampled_step != 0:
                continue

            sampled_count += 1

            height, width = frame.shape[:2] #frame.shape = (高度, 宽度, 通道数)
            #a[:2]   # 取前两行，保留这些行中的全部列
            #a[:, 2] # 取所有行的第3列

            scale = min(1.0, 480 / max(height, width)) #让最长边不超过480像素，同时不放大小图。

            frame = cv2.resize(
                frame,
                (
                    max(1,round(width*scale)),
                    max(1,round(height*scale)),
                ),
            )
            #OpenCV的BGR画面转为RGB，再转成Pillow图片。
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            image_tensor = preprocess(image).to(device)

            with torch.no_grad():
                prediction = model([image_tensor])[0]#`[0]`取的是第一张图片的全部检测结果，不是第一个目标。    
            #Mask R-CNN 会同时算出每个检测目标的类别、检测框、检测分数和掩码分数。


            #把预测结果字典中的每个张量都移到CPU上，重新组成字典。
            prediction = {
                key : value.cpu()
                for key , value in prediction.items()
            }

            selected, match_iou = choose_target(prediction, target_id, previous_box,)

            mask = np.zeros(rgb.shape[:2], dtype=bool) #创建一张与当前图片高宽相同的全False掩码。
            score = ""                                 #把置信度初始化为空字符串，表示暂时没有分数
            status = "unmatched"                       #把状态设为 "unmatched"，意思是尚未匹配到目标。

            if selected is not None:
                status = ("initialized" if previous_box is None else "matched") 
                #之前没有主体框 → initialized
                #之前已有主体框 → matched
                
                previous_box = (prediction["boxes"][selected].tolist())

                # 一张二维图：每个像素属于这个人的分数
                mask =(prediction["masks"][selected,0] >=0.5).numpy() # 0：取唯一的掩码通道。 用0.5作为阈值

                # 一个数：这个目标属于“人”这一类的置信度
                score = prediction["scores"][selected].item()

            #叠加绿色掩码
            #overlay[mask]选中彩色图片里的目标像素，用于修改颜色:在原图上显示目标区域
            #Image.fromarray(mask.astype(np.uint8) * 255)	把掩码本身制作成一张黑白图片:目标：白色; 背景：黑色
            overlay = rgb.copy()   

            overlay[mask] = (0.5*rgb[mask] +0.5*np.array([0,255,0])).astype(np.uint8)#只在掩码标记的目标区域，把原图颜色与绿色各混合一半，形成半透明绿色覆盖效果。

            stem = f"frame_{current_index:06d}" 
            Image.fromarray(overlay).save(output_dir / f"{stem}_overlay.jpg") #统一位数便于文件按名称排序时，保持帧编号顺序。

             # PNG中的0表示背景，255表示目标    #把布尔掩码转换成黑白图片  0  1 * 255 = 0  255
            Image.fromarray(mask.astype(np.uint8) * 255).save(output_dir / f"{stem}_mask.png") 

            record = {
                "frame_index": current_index,
                "estimated_time": current_index / fps,
                "status": status,
                "score": score,
                "match_iou": (
                    "" if match_iou is None else match_iou
                ),
                "mask_pixels": int(mask.sum()),
            }
            records.append(record)
    finally:
        cap.release()

    csv_path = output_dir / "tracking_records.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame_index",
                "estimated_time",
                "status",
                "score",
                "match_iou",
                "mask_pixels",
            ],
        )
        writer.writeheader()
        writer.writerows(records)


    print("\n处理采样帧数：", sampled_count)
    print("输出目录：", output_dir)
    print("记录文件：", csv_path)

if __name__ == "__main__":
    main()

# 筛选候选人	目标分数 0.7	
# 模型把目标预测为 person，而且检测分数 >= 0.7，这个目标才进入候选列表。调高阈值，筛选更严格，分数较低的人可能被过滤掉。

# 跨帧匹配	匹配 IoU 0.1	
# 在候选人中，选出与上一次成功匹配的人物框重叠比例最大的框。如果它的 IoU 仍低于 0.1，这一帧就记为 unmatched。首次选人时没有历史框，直接选检测分数最高的人。

# 生成掩码	掩码阈值 0.5	
# 选定人物后，逐个检查像素。某个像素属于该人物的分数 >= 0.5，就把它涂绿。对同一张分数图，调高阈值后，涂绿的像素只会减少或保持不变。