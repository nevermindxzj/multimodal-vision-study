import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

def main():
    torch.manual_seed(42)

    x = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
    [6.0],
    [7.0],
    [8.0],
    [9.0],
    ])

    y = 2 * x + 3

    dataset = TensorDataset(x,y)
    loader = DataLoader(dataset,batch_size=4,shuffle=True, num_workers=0)

    model = nn.Linear(1,1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(),lr=0.01)

    with torch.no_grad():
        before_loss = loss_fn(model(x),y).item()
    print(f"训练前损失：{before_loss:.6f}")


    model.train()

    epochs = 500
    for epoch in range(epochs):
        total_loss = 0.0
        total_samples = 0
        for batch_index, (batch_x,batch_y) in enumerate(loader,start=1):
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = loss_fn(predictions,batch_y)
            loss.backward()
            optimizer.step()

            batch_samples = batch_x.size(0)
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples

        epoch_loss = total_loss / total_samples
        if epoch == 0 or (epoch +1 ) % 100 == 0:
            print(f"第 {epoch + 1}轮平均训练损失{epoch_loss},处理样本数 {total_samples}")

    model.eval()
    with torch.no_grad():
        after_loss = loss_fn(model(x),y).item()

        text_x = torch.tensor([[10.0],[11.0]])
        text_prediction = model(text_x)

    print(f"训练后损失：{after_loss}"
          f"学到的权重w：{model.weight.item():.4f}"
          f"学到的偏置b：{model.bias.item():.4f}")

    print(f"输入10和11时的预测：{text_prediction}")

if __name__ == "__main__":
    main()

#一轮有3批、每批有4个样本,最后一批1个样本、500轮更新500×3=1500次参数。
