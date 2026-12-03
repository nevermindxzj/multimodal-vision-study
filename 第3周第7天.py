from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from 第三周第六天 import ImageDataset #从 第三周第六天.py 文件中，导入你定义的 ImageDataset 类。
#if __name__ == "__main__":   main()：保证了：导入这个文件时，不会自动执行 main()；直接运行昨天的文件时，才会执行它。

class SmallCNN(nn.Module):  # 定义我们的神经网络,相当于之前的model = nn.Linear(x,x)
    def __init__(self):
        super().__init__()

        self.feature = nn.Sequential(nn.Conv2d(3,8,kernel_size=3,padding=1),
                                 nn.ReLU(),
                                 nn.MaxPool2d(2),
                                 nn.Conv2d(8,16,kernel_size=3,padding=1),
                                 nn.ReLU(),
                                 nn.MaxPool2d(2),
                                 )#神经网路核心
# 前一层输出通道数，要对应后一层输入通道数。

# 中间通道数改变，不一定改变最终输出形状。
        self.classifier = nn.Sequential(nn.Flatten(),nn.Linear(16*24*40,1))  #15360个特征数值

    def forward(self,x):
        x = self.feature(x)
        logits = self.classifier(x)
        return logits


# 图片作为输入
# 真实标签作为正确答案
# 模型把图片转换成分类分数
# 损失函数检查这个分类分数是否符合正确答案

def evaluate(model, loader, loss_fn):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0 

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)  #images就是前向传播forward(self,x)的x,  logits是模型给出的分类分数
            loss = loss_fn(logits, labels) 

            probabilities = torch.sigmoid(logits)
            probabilities_labels = (probabilities >= 0.5).float() #猫:0,狗:1

            batch_samples = images.size(0)
            total_loss += loss.item()*batch_samples
            total_correct += (probabilities_labels == labels).sum().item()

            total_samples += batch_samples

    return total_loss/total_samples, total_correct/total_samples

def main():
    torch.manual_seed(42)

    root_dir = Path(r"C:\Users\NeverMind\Desktop\大疆\分类图片")

    dataset = ImageDataset(root_dir, image_size=(160,96))

    train_loader = DataLoader(dataset,batch_size=4,shuffle=True,num_workers=0)
    check_loader = DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0)

    print(f"训练图片数量:{len(dataset)}")
    print(f"映射类别:{dataset.class_to_idx}")

    model = SmallCNN()
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

    sample_images, sample_lables = next(iter(check_loader)) #取出加载器的第一批数据，用于检查形状：

    #打印各层形状
    print(f"\n各层形状:")
    print(f"输入:{sample_images.shape}")

    model.eval()
    with torch.no_grad():
        features = sample_images

        for layer in model.feature:
            features = layer(features)
            print(type(layer).__name__,features.shape)
            #type(layer)：获取当前层的类型。.__name__：取类型的名称，例如 Conv2d。features.shape：当前层输出的数据形状。

        for layer in model.classifier:
            features = layer(features) #()里是输入数据,上面features = sample_images,所以这里时写features
            print(type(layer).__name__,features.shape)

    epochs = 50

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_samples = 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            logits = model(images)
            loss = loss_fn(logits,labels)

            loss.backward()
            optimizer.step()

            batch_samples = images.size(0)
            total_loss += loss.item()*batch_samples
            total_samples += batch_samples

        train_loss = total_loss/total_samples

        if epoch == 0 or (epoch+1)%10 == 0:
            print(f"第{epoch+1}轮,"
                  f"平均训练损失:{train_loss}"
                  f"训练样本数:{total_samples}")

    final_loss, train_accuracy = evaluate(model, check_loader,loss_fn)
    print(f"\n最终训练集损失:{final_loss:.6f}")
    print(f"最终训练集准确率:{train_accuracy:.2%}")

    # 逐张核对训练图片的预测
    model.eval()
    with torch.no_grad():
        for index in range(len(dataset)):
            image,label = dataset[index]
            logits = model(image.unsqueeze(0)) #在第0个位置增加一个维度：[3, 96, 160] → [1, 3, 96, 160]这样单张图片也能按批次格式送入CNN
            probability = torch.sigmoid(logits).item()
            probability_label = int(probability >=0.5)
            true_label = int(label.item())
            image_path = dataset.samples[index][0]

            print(f"{image_path.name},"
                  f"真实标签:{true_label},"
                  f"预测标签:{probability_label},"
                  f"属于狗的预测概率:{probability}")


if __name__ == "__main__":
    main()

# 卷积输出的8个通道代表什么？           代表8张不同的特征图。每个输出通道使用自己的一组可学习权重，提取图片中的局部特征。
# ReLU有什么作用？                     把负数变成0，非负数保持不变：它给网络加入非线性，使网络能够表达更复杂的关系。它不改变张量形状。
# 池化改变哪些维度？                   它缩小高度H和宽度W，保持批次大小N和通道数C不变。


# 训练准确率高为什么不能说明泛化能力强？
# 训练准确率高，只说明模型在参与训练的数据上表现好，也可能只是记住了训练图片。泛化能力需要通过未参与训练的独立数据进行评价