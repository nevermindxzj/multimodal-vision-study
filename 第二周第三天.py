import torch

x = torch.tensor(3.0)
target = torch.tensor(7.0)

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.01

prediction = w * x + b

loss = (prediction - target) ** 2
loss.backward()
print(f"loss: {loss.item():.4f}, w.grad: {w.grad.item():.4f}, b.grad: {b.grad.item():.4f}")

with torch.no_grad():
    w -= learning_rate * w.grad
    b -= learning_rate * b.grad

with torch.no_grad():
    new_prediction = w * x + b
    new_loss = (new_prediction - target) ** 2
    print(f"new_loss: {new_loss.item():.4f}, new_prediction: {new_prediction.item():.4f} ")

w.grad.zero_()
b.grad.zero_()
print(f"清零后 w.grad：{w.grad.item():.4f}")
print(f"清零后 b.grad：{b.grad.item():.4f}")