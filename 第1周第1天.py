images = [
    ("campus.jpg", 1920, 1080),
    ("lab.png", 640, 480),
    ("meeting.jpg", 1280, 720),
    ("portrait.jpg", 1080, 1920),
    ("broken.jpg", 0, 720),
    ("wide.jpg", 2560, 600),
]
invalid_count = 0
qualified_count = 0
unqualified_count = 0
all_count = 0


for filename, width, height in images:
    if width == 0 or height == 0:
        print(f"Error: {filename} has invalid dimensions ({width}x{height})")
        invalid_count += 1
    elif width >= 1280 and height >= 720:
        print(f"合格 {filename}: {width}x{height}")
        qualified_count += 1
    else:
        print(f"不合格 {filename}: {width}x{height}")
        unqualified_count += 1
    all_count += 1

print(f"合格数: {qualified_count}")
print(f"不合格数: {unqualified_count}")
print(f"无效数: {invalid_count}")
print(f"合格比率: {qualified_count / all_count * 100:.2f}%")