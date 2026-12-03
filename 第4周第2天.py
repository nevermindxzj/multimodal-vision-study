from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models  #datasets里面有现成的数据集工具如ImageFolder，可以读取图片、生成标签。

from 第四周第一天 import creat_model, evaluate

def main():
    root_dir = Path(__file__).resolve().parent/"分类实验"
    #__file__当前Python文件的路径；
    # Path(__file__)把路径转换成Path对象；
    #.resolve()	获取完整的绝对路径，并解析路径；
    # .parent	取文件所在目录，即 C:\Users\NeverMind\Desktop\大疆
    #/ "分类实验"	在这个目录后拼接“分类实验”

    checkpoint_path = (root_dir/"checkpoints"/"resnet18_best.pth")

    checkpoint = torch.load(
        checkpoint_path,   #要读取的文件路径
        map_location="cpu",#把文件中的张量加载到CPU，即使保存时它们在GPU上
        weights_only=True, #使用受限制的加载方式，主要允许张量、基本类型和字典等对象
        )

    print("模型类型：", checkpoint["model_type"])
    print("最佳轮次：", checkpoint["epoch"])
    print("保存时的验证损失：", checkpoint["val_loss"])
    print("类别映射：", checkpoint["class_to_idx"])

    if checkpoint["model_type"] == "small_cnn":
        model = creat_model(False, None)
    elif checkpoint["model_type"] == "resnet18":
        model = creat_model(True,None)
    else:
        raise ValueError("未知模型类型")

    model.load_state_dict(checkpoint["model_state_dict"])  # 把文件中的状态恢复到新创建的模型
    model.eval()

    # 保持与昨天评价时一致的预处理
    transform = models.ResNet18_Weights.DEFAULT.transforms()

    val_dataset = datasets.ImageFolder(root_dir / "val", transform=transform,) 
    if val_dataset.class_to_idx != checkpoint["class_to_idx"]:
        raise ValueError("当前数据集与模型的类别映射不一致") 
    
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    

    loss_fn = nn.BCEWithLogitsLoss()

    val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)

    print(f"\n重新加载后的验证损失:{val_loss:.6f}")
    print(f"重新加载后的验证准确率:{val_accuracy:.2%}")

    difference = abs(val_loss - checkpoint["val_loss"])
    print(f"与保存时验证损失的差值：{difference:.10f}")

    image, label = val_dataset[0]
    
    with torch.no_grad():
        # 单张图片增加批次维度
        logits = model(image.unsqueeze(0))
        
        probability = torch.sigmoid(logits).item()
        predicted_label = int(probability >= 0.5)

        idx_to_class = {index:name for name,index in checkpoint["class_to_idx"].items()} # 字典遍历使用items()
        #这段代码是把**“类别名称 → 数字标签”反过来，变成“数字标签 → 类别名称”**。

        print(f"\n图片真实路径:{val_dataset.samples[0][0]}")
        print(f"真实类别:{idx_to_class[label]}")
        print(f"预测类别:{idx_to_class[predicted_label]}")
        print(f"属于狗的预测概率:{probability:.4f}")

if __name__ == "__main__":
    main()


#为什么按验证集选择模型？验证集不参与参数更新，用它选择模型，可以观察模型在未参与训练的数据上的表现。
# `state_dict`保存什么？保存模型参数和持久状态，例如卷积权重、偏置、BatchNorm的运行均值和方差，不包含完整的网络结构定义。
# 加载时为什么还要创建网络结构？state_dict()保存的是参数与状态，不包含完整的网络结构定义。需要先建立结构匹配的模型，再把保存的状态装入对应位置。
# 为什么最后一轮不一定最好？训练后期可能过拟合，验证表现可能变差，