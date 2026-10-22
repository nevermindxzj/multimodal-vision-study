def check_image(width, height,minwidth=1920,minheight=1080):
    if width <= 0 or height <= 0:
        return "无效"
    if width < minwidth or height < minheight:
        return "不合格"
    else:
        return "合格"

images = [
    {"filename": "campus.jpg", "width": 1920, "height": 1080},
    {"filename": "lab.png", "width": 640, "height": 480},
    {"filename": "meeting.jpg", "width": 1280, "height": 720},
    {"filename": "portrait.jpg", "width": 1080, "height": 1920},
    {"filename": "broken.jpg", "width": 0, "height": 720},
    {"filename": "wide.jpg", "width": 2560, "height": 600},
    {"filename": "negative.jpg", "width": -100, "height": 720},
    {"filename": "tiny.jpg", "width": 0, "height": 0},
] 

count={"合格": 0, "不合格": 0, "无效": 0}

for img in images:
    result = check_image(img["width"], img["height"])
    count[result] += 1
    img["result"] = result
    print(f"{img['filename']}, {img['result']}")
    
print(f"合格：{count['合格']} 张")
print(f"不合格：{count['不合格']} 张")
print(f"无效：{count['无效']} 张")

if len(images) == 0:
    print("没有图片")
else:
    # 在这里计算并输出合格比例
    total = len(images)
    qualified = count["合格"]
    qualification_rate = qualified / total 
    print(f"\n合格比例: {qualification_rate:.1%}")