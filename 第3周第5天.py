import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, random_split

def evaluate(model,loader,loss_fn):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_x,batch_y in loader:
            logits = model(batch_x)
            # 计算损失时直接使用原始分数
            loss = loss_fn(logits,batch_y)
            # 判断类别时再转换成概率,sigmoid的计算公式是：p = 1 / (1 + exp(-z))
            probabilities = torch.sigmoid(logits)
            probabilities_labels = (probabilities>=0.5).float()
            batch_samples = batch_x.size(0)
            total_samples += batch_samples
            total_loss += loss.item()*batch_samples

            total_correct += (probabilities_labels == batch_y).sum().item()

        average_loss = total_loss/total_samples
        accuracy = total_correct/total_samples
    return average_loss,accuracy


def main():
    torch.manual_seed(42)#固定PyTorch默认随机数生成器的种子。今天主要影响后面的随机打乱顺序。在相同环境、相同文件列表和相同执行过程下，方便重复观察结果。
    #生成形状为 [300, 2] 的随机张量，数值来自标准正态分布。这里不是0到1之间的均匀随机数。
    x = torch.randn(300, 2)

    # 第一个数大于第二个数，标签为1；否则为0
    y = (x[:, 0:1] > x[:, 1:2]).float()

    print(f"输入形状：{x.shape}")
    print(f"标签形状：{y.shape}")
    print(f"标签类型：{y.dtype}")

    print(f"前五条输入：{x[:5]}")
    print(f"前五条标签：{y[:5]}")

    dataset = TensorDataset(x,y)

    train_dataset, val_dataset, test_dataset = random_split(dataset,[210,45,45],generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_dataset,batch_size=16,shuffle=True,num_workers=0)
    val_loader = DataLoader(val_dataset,batch_size=16,shuffle=False,num_workers=0)
    test_loader = DataLoader(test_dataset,batch_size=16,shuffle=False,num_workers=0)


    model = nn.Linear(2,1)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(),lr=0.1)


    epochs = 150

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            logits = model(batch_x)
            loss = loss_fn(logits,batch_y)

            loss.backward()
            optimizer.step()

            batch_samples = batch_x.size(0)
            total_loss += loss.item()*batch_samples
            total_samples += batch_samples

        train_loss = total_loss/total_samples
        val_loss , val_accuracy = evaluate(model,val_loader,loss_fn)

        if epoch == 0 or (epoch + 1) %30 == 0:
            print(f"第 {epoch+1}轮训练")
            print(f"训练损失： {train_loss}")
            print(f"验证损失：{val_loss}")
            print(f"验证准确率：{val_accuracy:.2%}")
            print(f"训练样本数：{total_samples}")

    test_loss, test_accuracy = evaluate(model, test_loader, loss_fn)

    print(f"测试损失：{test_loss}")
    print(f"测试准确率：{test_accuracy:.2%}")

    example_x = torch.tensor([
    [2.0, -1.0],
    [-1.0, 2.0],
    [0.5, 0.1],
    [0.1, 0.5],
    ])

    with torch.no_grad():
        example_logits = model(example_x)
        example_probabilities = torch.sigmoid(example_logits)
        example_labels = (example_probabilities >= 0.5).float()
        print(f"示例原始分数：{example_logits}")
        print(f"示例预测概率：{example_probabilities}")
        print(f"示例预测类别：{example_labels}")

if __name__ == "__main__":
    main()

#logits与概率的区别: logits是模型输出的原始分数，概率是把这个分数经过sigmoid转换后的结果。
#损失前为何不加sigmoid：这里取决于损失函数，并不是所有损失函数前都不能加sigmoid。loss_fn = nn.BCEWithLogitsLoss()它已经把sigmoid和二元交叉熵损失合在一起计算，所以直接传入原始分数：
# 准确率怎么算：准确率 = 预测正确的样本数 ÷ 总样本数
# 为什么两输入一输出：nn.Linear(2,1)为两输入一输出










