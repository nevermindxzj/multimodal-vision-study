import torch

x = torch.tensor([1., 2., 3., 4.])
target = torch.tensor([5., 8., 11., 14.])

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.02
epochs = 1000

for epoch in range(epochs):  #第一个epoch只是一个记号，后面的每一个epoch都是一个循环，每次加一
    prediction = w * x + b   #前向传播，因为每轮迭代都要用新的w，b计算误差，所以要重新计算预测值
    loss = ((prediction - target) ** 2).mean()
    loss.backward()          #反向传播，简单理解为求偏导
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
    w.grad.zero_()
    b.grad.zero_()
    if (epoch + 1) % 100 == 0:
        print(f"第{epoch + 1}次迭代: 迭代前loss={loss.item():.4f}")

print(f"最终参数: w={w.item():.4f}, b={b.item():.4f}")
with torch.no_grad():
    final_prediction = w * x + b
    final_loss = ((final_prediction - target) ** 2).mean()
print(f"最终loss: {final_loss.item():.4f}, 最终预测值: {final_prediction.tolist()}")

new_x =torch.tensor ([5. ,6. ])
new_prediction = w * new_x + b
print(f"新输入值: {new_x}")
print(f"新预测值: {new_prediction.tolist()}")
