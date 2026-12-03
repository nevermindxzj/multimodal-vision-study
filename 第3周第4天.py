import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, random_split

def evaluate(model,loader,loss_fn):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            prediction = model(batch_x)
            loss = loss_fn(prediction,batch_y)
            batch_samples = batch_x.size(0)
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples

            val_loss = total_loss/total_samples
    return val_loss

def main():
    torch.manual_seed(42)

    x = torch.linspace(-1, 1, 40).reshape(-1, 1)
    y = -2 * x + 1

    dataset = TensorDataset(x,y)
    print(f"输入形状：{x.shape}")
    print(f"标签形状：{y.shape}")

    # 固定数据划分, 随机划分后，训练集不一定是原数据的前24条，而是随机选出的24条。torch.Generator().manual_seed(42)):固定数据划分的随机过程
    train_dataset, val_dataset, test_dataset = random_split(dataset,[24,8,8],generator=torch.Generator().manual_seed(42))

    print(f"训练集数量：{len(train_dataset)}")
    print(f"验证集数量：{len(val_dataset)}")
    print(f"测试集数量：{len(test_dataset)}")

    print(f"训练集原始索引：{train_dataset.indices}")
    print(f"验证集原始索引：{val_dataset.indices}")
    print(f"测试集原始索引：{test_dataset.indices}")

    train_loader = DataLoader(train_dataset,batch_size=5,shuffle = True, num_workers=0)
    val_loader = DataLoader(val_dataset,batch_size=5,shuffle = False, num_workers=0)
    test_loader = DataLoader(test_dataset,batch_size=5,shuffle = False, num_workers=0)

    model = nn.Linear(1,1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(),lr=0.05)
    epochs = 300
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch_x,batch_y in train_loader:
            optimizer.zero_grad()

            prediction = model(batch_x)
            loss = loss_fn(prediction,batch_y)

            loss.backward()
            optimizer.step()

            batch_samples = batch_x.size(0)
            total_loss += loss.item()*batch_samples
            total_samples += batch_samples

        train_loss = total_loss/total_samples
        val_loss = evaluate(model,val_loader,loss_fn)

        if epoch == 0 or (epoch+1)%50 ==0:
            print(f"第{epoch+1}轮")
            print(f"训练损失：{train_loss}")
            print(f"验证损失：{val_loss}")
            print(f"训练样本数：{total_samples}")

    test_loss = evaluate(model, test_loader, loss_fn)
    print(f"测试损失：{test_loss}")
    print(f"学到的权重w：{model.weight.item():.4f}")
    print(f"学到的偏置b：{model.bias.item():.4f}")

if __name__ == "__main__":
    main()
#三份数据分别有什么用途？:# 训练集：计算梯度并更新模型参数；验证集：检查未参与参数更新的数据上的表现，用于选择训练设置；测试集：方案确定后评价最终表现，不用于调参
# 验证时为什么不执行 backward() 和 step()？：验证时不需要更新参数
# 同一视频的相邻帧为什么不适合直接随机分到训练集和测试集？：相邻帧画面相似，难以反映处理新视频的能力

            





