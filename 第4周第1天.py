from pathlib import Path
import csv
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

def save_records(records, output_path):
    with open(output_path,"w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch","train_loss","train_accuracy","val_loss","val_accuracy"])
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    return


def evaluate(model, loader, loss_fn):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            labels = labels.float().unsqueeze(1)
            logits = model(images)

            loss = loss_fn(logits, labels)
            predicted_labels = (torch.sigmoid(logits) >= 0.5).float()

            batch_samples = images.size(0)
            total_loss += loss.item() * batch_samples
            total_correct += (predicted_labels == labels).sum().item()
            total_samples += batch_samples

    return total_loss/total_samples, total_correct/total_samples



def creat_model(use_pretrain, weights):
    if use_pretrain:
        model = models.resnet18(weights = weights) #ResNet18是一种设计好的卷积神经网络（CNN），常用于图片分类。
        for paremeter in model.parameters():
            paremeter.requires_grad =False
        
        model.fc = nn.Linear(model.fc.in_features,1)
            #resnet的最后一层叫做fc，将最后一层换成nn.Linear(model.fc.in_features,1)
            #model.fc.in_features：原全连接层的输入特征数量，这里是512

    else:
        model = nn.Sequential(
            nn.Conv2d(3,8,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4,4)),#两括号
            #自适应平均池化:你指定输出大小，它根据输入大小自动确定如何池化。
            #池化会把每张特征图划成 4×4 个区域，对区域里的数取平均，得到一个输出值。
            nn.Flatten(),
            nn.Linear(16*4*4,1)
        )
    return model

def run_experiment(name, use_pretrain, weights, train_dataset, train_check_dataset, val_dataset, checkpoint_path,):
    torch.manual_seed(42)

    train_loader = DataLoader(train_dataset, batch_size=4,shuffle=True,num_workers=0)
    train_check_loader = DataLoader(train_check_dataset, batch_size=4, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    model = creat_model(use_pretrain, weights)
    loss_fn = nn.BCEWithLogitsLoss()

    # 优化器只接收允许训练的参数
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    #trainable_parameters
    #├── 第0项：权重 weight，形状 [1, 512]
    #└── 第1项：偏置 bias，形状 [1]

    optimizer = torch.optim.Adam(trainable_parameters,lr=0.001)

    print(f"\n开始实验:{name}")
    print(f"可训练参数量:{sum(p.numel() for p in trainable_parameters)}")

    history = []
    epochs = 10
    best_val_loss =  float("inf")#float("inf")表示正无穷，第一次得到有限验证损失时就能保存。

    for epoch in range(epochs):
        if use_pretrain:
            model.eval()
            model.fc.train()
            #让预训练网络保持评价模式，同时把新分类头设为训练模式。
        else:
            model.train()

        for images, labels in train_loader:
            labels = labels.float().unsqueeze(1)

            optimizer.zero_grad()

            logits = model(images)
            loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

        train_loss, train_accuracy = evaluate(model, train_check_loader, loss_fn)
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)

        history.append({"epoch":epoch+1,
                        "train_loss":train_loss,
                        "train_accuracy":train_accuracy,
                        "val_loss":val_loss,
                        "val_accuracy":val_accuracy})
        print(
            f"第{epoch + 1}轮，"
            f"训练损失：{train_loss:.4f},"
            f"训练准确率：{train_accuracy:.2%},"
            f"验证损失：{val_loss:.4f},"
            f"验证准确率：{val_accuracy:.2%}"
        )

        # 放在epoch循环内部，与上面的两次evaluate对齐
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                #取出模型当前的参数和运行状态，保存到名为 "model_state_dict" 的字段中。
                #`state_dict()`保存的是参数与状态，不包含完整的网络结构定义。加载前，需要先创建结构匹配的模型。即网络结构必须匹配。
                "model_type": "resnet18" if use_pretrain else "small_cnn",
                "class_to_idx": train_dataset.class_to_idx,
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "preprocess": "ResNet18_Weights.DEFAULT",
            }

            torch.save(checkpoint, checkpoint_path)
            #把 checkpoint 中的内容，保存到 checkpoint_path 指定的文件。这是第四周第二天加入的

            print(
                f"已保存最佳模型：第{epoch + 1}轮，"
                f"验证损失：{val_loss:.6f}"
            )

    

    return model, history

def main():
    root_dir = Path(r"C:\Users\NeverMind\Desktop\大疆\分类实验")
    weights = models.ResNet18_Weights.DEFAULT        #DEFAULT	默认推荐的那一套配置

    #第四周第二天
    checkpoint_dir = root_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
########################################


    train_transform = transforms.Compose([
        transforms.Resize(256),#把图片的短边调整为256，保持宽高比例。

        transforms.CenterCrop(224),#从图片中心裁出 224×224 的区域，让图片大小统一。

        transforms.RandomHorizontalFlip(0.5),#每次处理图片时，有50%的概率将图片左右翻转，类似照镜子。这属于数据增强，可以增加训练样本外观的变化

        transforms.ToTensor(),#维度：[224, 224, 3] → [3, 224, 224] 数值：0～255 → 0～1
        #类似于array = np.array(image, dtype=np.float32) / 255.0   image_tensor = torch.tensor(array).permute(2, 0, 1)  

        transforms.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225))#标准化后的数值 = (原数值 − mean) / std
        #这组数字用于让输入图片符合预训练模型所用的数值处理方式，不要随意修改。
    ])

    eval_transform = weights.transforms()#获取这套预训练权重配套的图片预处理流程，用于验证或测试。

    #ImageFolder：根据子文件夹自动确定类别,并根据类别文件夹名排序生成标签。# val_dataset.samples # 全部图片路径及标签
    train_dataset = datasets.ImageFolder(root_dir/"train", transform=train_transform) 

    train_check_dataset = datasets.ImageFolder(root_dir/"train", transform=eval_transform)

    val_dataset = datasets.ImageFolder(root_dir/"val", transform=eval_transform)

    if val_dataset.class_to_idx != train_dataset.class_to_idx:
        raise ValueError("训练集与验证集的类别映射不一致")
    if train_dataset.class_to_idx != {"cat":0, "dog":1}:
        raise ValueError("请检查cat与dog类别文件夹")
    
    print("类别映射：", train_dataset.class_to_idx)
    print("训练图片数：", len(train_dataset))
    print("验证图片数：", len(val_dataset))

    image, label = train_check_dataset[0]
    print(f"图片形状:{image.shape}")
    print(f"标签:{label}")

    small_model, small_history = run_experiment(
        "从头训练小模型",
        False,
        weights,
        train_dataset,
        train_check_dataset,
        val_dataset,
        checkpoint_dir/"small_best.pth",
    )

    transfer_model, transfer_history = run_experiment(
        "预训练ResNet18,只训练分类头",
        True,
        weights,
        train_dataset,
        train_check_dataset,
        val_dataset,
        checkpoint_dir/"resnet18_best.pth"
    )
    print("\n两个实验最后一轮的结果:")
    print("小CNN:", small_history[-1])
    print("迁移学习：", transfer_history[-1])

    save_records(small_history, root_dir / "small_history.csv")
    save_records(transfer_history, root_dir / "transfer_history.csv")


    print("\n迁移学习模型的可训练参数:")

    for name, parameter in transfer_model.named_parameters():
        if parameter.requires_grad:
            print(name, parameter.shape)



if __name__ == "__main__":
    main()
#过拟合了

# 1．为什么只增强训练集？
# 训练时随机翻转等操作，可以增加样本外观的变化，
# 减少模型对某些固定细节的依赖。
# 验证集使用固定预处理，方便稳定地比较不同轮次和模型。
# 数据增强可能改善泛化，但不保证一定有效。


# 2．冻结参数与eval()有什么区别？
# parameter.requires_grad = False：
# 不为该参数计算梯度，从而冻结它的学习。
#
# model.eval()：
# 将模型切换到评价模式，改变BatchNorm、Dropout等层的行为。
# 它不会冻结参数，也不会自动关闭梯度计算。
#
# 今天冻结ResNet骨干，并让它保持eval模式，
# 是为了同时固定参数和BatchNorm保存的统计量。
# 新分类头仍然可以计算梯度并更新参数。


# 名称	作用
# 权重（Weight）	控制输入特征的重要性
# 偏置（Bias）	控制神经元的“激活门槛”

# 5. 为什么权重很重要？

# 权重决定了模型学到了什么规律

# 权重保存下来，就是所谓的模型文件

# 迁移学习：把别人训练好的权重拿来用，能省很多时间