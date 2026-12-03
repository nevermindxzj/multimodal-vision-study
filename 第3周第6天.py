from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
#如果一个部分的数据别的地方还要用，就要加self。 带了self的变量，在类定义外面也可以用,写成：dataset.root_dir
# 在类里面，需要访问“当前对象保存的数据或方法”时，就写 self。**普通的临时变量不需要加。


class ImageDataset(Dataset):
    def __init__(self, root_dir, image_size=(160,96)):
        super().__init__()

        self.root_dir = Path(root_dir)
        self.image_size = image_size
        # 固定类别与数字的对应关系
        self.class_to_idx = {"cat":0, "dog":1}

        # 保存每张图片的路径及标签
        self.samples = []

        allowed_suffixes = {".jpg",".jpeg", ".png", ".bmp"}

        
        #这段代码的作用是：遍历猫、狗文件夹，筛选图片文件，并把图片路径和对应标签保存到 self.samples。
        for class_name, lable in self.class_to_idx.items():  
            class_dir = self.root_dir/class_name

            if not class_dir.is_dir():
                raise FileNotFoundError(f"类别文件夹不存在：{class_dir}")

            for image_path in sorted(class_dir.iterdir()): #列出 class_dir 文件夹直接包含的文件和子文件夹，不会自动进入子文件夹。
                if not image_path.is_file():
                    continue  #跳过本次循环剩余代码，继续处理下一项。
                if image_path.suffix.lower() not in allowed_suffixes:
                    continue

                self.samples.append((image_path,lable))

        if len(self.samples) == 0:
            raise ValueError("没有找到图片，请检查文件夹和图片后缀")


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index] #也可以写成self.image_path,self.lable= self.sample[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")    #两句都写 image = ...，是因为 convert() 和 resize() 会返回处理后的图片，需要接住这个结果，供后面的代码继续使用。
            image = image.resize(self.image_size)

            array = np.array(image, dtype=np.float32)/255.0

        image_tensor = torch.tensor(array).permute(2, 0, 1) #NumPy数组转张量，再将HWC改成CHW,前面已经将array装换成float32，所以这里省略
        lable_tensor = torch.tensor([label],dtype=torch.float32)
        #单个标签 → [label] → 张量[1] → DataLoader → [N, 1]
        #整批标签张量[N] → unsqueeze(1) → [N, 1]，，第四周第一天使用


        return image_tensor, lable_tensor

def main():
    torch.manual_seed(42)

    root_dir = Path(r"C:\Users\NeverMind\Desktop\大疆\分类图片")

    dataset = ImageDataset(root_dir)

    print(f"类别映射：{dataset.class_to_idx}") # 类定义里的self.class_to_idx
    print(f"图片总数：{len(dataset)}")         # 在这里len(dataset)相当于len(dataset.samples)

#   更不占内存的写法
#   cat_count = sum(label == 0 for _, label in dataset.samples)
#   dog_count = sum(label == 1 for _, label in dataset.samples)
#   image,lable = dataset[0]
        # print(f"第一条样本")
        # print(f"图片路径：{dataset.samples[0][0]}")
        # print(f"图片标签：{lable}")
        # print(f"图片形状：{image.shape}")
        # print(f"图片类型：{image.dtype}")
        # print(f"像素最小值：{image.min().item()}")
        # print(f"像素最大值：{image.max().item()}")
#   image,lable = dataset[-1]
        # print(f"最后一条样本")
        # print(f"图片路径：{dataset.samples[-1][0]}")
        # print(f"图片标签：{lable}")
        # print(f"图片形状：{image.shape}")
        # print(f"图片类型：{image.dtype}")
        # print(f"像素最小值：{image.min().item()}")
        # print(f"像素最大值：{image.max().item()}")       




    cat_count = 0
    dog_count = 0

    for index,(image, lable) in enumerate(dataset):
        if lable.item() == 0:
            cat_count += 1
        if lable.item() ==1:
            dog_count +=1

        if index == 0:
            print(f"第一条样本")
            print(f"图片路径：{dataset.samples[0][0]}")
            print(f"图片标签：{lable}")
            print(f"图片形状：{image.shape}")
            print(f"图片类型：{image.dtype}")
            print(f"像素最小值：{image.min().item()}")
            print(f"像素最大值：{image.max().item()}")

        if index == len(dataset) - 1:
            print(f"最后一条样本")
            print(f"图片路径：{dataset.samples[-1][0]}")
            print(f"图片标签：{lable}")
            print(f"图片形状：{image.shape}")
            print(f"图片类型：{image.dtype}")
            print(f"像素最小值：{image.min().item()}")
            print(f"像素最大值：{image.max().item()}")

    print(f"猫的图片数量：{cat_count}")
    print(f"狗的图片数量：{dog_count}")

    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    total_samples = 0
    for batch_index,(batch_images,batch_lables) in enumerate(loader, start=1):
        print(f"第{batch_index}批")
        print(f"图片形状：{batch_images.shape}")
        print(f"标签形状：{batch_lables.shape}")

        total_samples += batch_images.size(0)

    print(f"实际取出图片数量：{total_samples}")

    if total_samples == len(dataset):
        print("实际取出图片数量与数据一致")

if __name__ == "__main__":
    main()

#__init__ ：创建数据集对象时初始化，保存配置并收集图片路径与标签。
#__len__  ：返回数据集的样本数量
# __getitem__ ：按索引读取、处理并返回一个样本。
# 为什么要把HWC改成CHW：使单张图片的维度顺序符合今天CNN输入的要求，DataLoader堆叠后得到[N, C, H, W]。

#流程
# __init__：收集路径和标签
#     ↓
# __getitem__：读取并处理一张图片
#     ↓
# DataLoader：把多张图片组成一批