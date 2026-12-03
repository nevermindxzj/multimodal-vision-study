import torch
from torch import nn

# # 固定随机种子，方便重复实验
torch.manual_seed(42)

# # 数据：(样本数, 每个样本的特征数)
# x = torch.tensor([[1.], [2.], [3.], [4.]])
# target = torch.tensor([[5.], [8.], [11.], [14.]])

# # 模型、损失函数、优化器
# model = nn.Linear(1, 1)  #（1，1）表示单输入单输出,
# loss_fn = nn.MSELoss()   #损失函数
# optimizer = torch.optim.SGD(model.parameters(), lr=0.01)  #优化器

# # 训练
# model.train()

# for epoch in range(1000):
#     optimizer.zero_grad()  #清空梯度

#     prediction = model(x)
#     loss = loss_fn(prediction, target) #相当与昨天的均方差 loss = ((prediction - target) ** 2).mean()

#     loss.backward()
#     optimizer.step() #相当于昨天的  w -= learning_rate * w.grad

#     if (epoch + 1) % 100 == 0:
#         print(f"第 {epoch + 1} 轮，更新前损失：{loss.item():.6f}")

# # 评价与预测
# model.eval()

# with torch.no_grad():
#     final_prediction = model(x)
#     final_loss = loss_fn(final_prediction, target)

#     new_x = torch.tensor([[5.], [6.]])
#     new_prediction = model(new_x)

# print(f"权重：{model.weight.item():.4f}")
# print(f"偏置：{model.bias.item():.4f}")
# print(f"最终训练损失：{final_loss.item():.6f}")
# print(f"新输入的预测：{new_prediction.tolist()}")

x = torch.tensor([[1.], [2.], [3.], [4.]])
target = torch.tensor([[6.], [10.], [14.], [18.]])

model = nn.Linear(1,1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)

model.train()

epoch = 1000
for epoch in range(epoch):
    optimizer.zero_grad() # 清除旧梯度
    prediction = model(x) 
    loss = loss_fn(prediction,target)

    loss.backward()   # 计算本轮损失对模型参数的梯度
    optimizer.step()  # 根据梯度和学习率更新参数

    if (epoch + 1) % 100 == 0:
        print(f"第 {epoch + 1} 次循环，循环前损失为{loss.item():.6f}")

model.eval()

with torch.no_grad():
    final_prediction = model(x)
    final_loss = loss_fn(final_prediction, target)

    new_x = torch.tensor([[5.],[6.]])
    new_prediction = model(new_x)

print(f"权重:{model.weight.item():.6f}\n偏置:{model.bias.item():.6f}")
print(f"最终训练损失为{final_loss.item():.6f},新输入的预测结果为{new_prediction.tolist()}") #tensor转为普通python数字:一个用item，多个用tolist

