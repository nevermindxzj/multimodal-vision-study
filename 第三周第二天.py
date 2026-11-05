import torch
from torch.utils.data import TensorDataset, DataLoader


def main(): 
    x = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
    [6.0],
    [7.0],
    ])

    y = 3 * x + 1

    print(f"输入形状：{x.shape}")
    print(f"标签形状：{y.shape}")

    #Dataset 保存样本，DataLoader 负责按设置迭代取出批次
    dataset = TensorDataset(x,y)    # 把输入和标签配成一个个样本
    print("样本总数：", len(dataset))
    print("第一条样本：", dataset[0])
    print("最后一条样本：", dataset[-1])  #-1 表示最后一个

    loader = DataLoader(dataset,batch_size=3,shuffle=False,num_workers=0)
    print(f"批次数量：{len(loader)}")

    #用 for 循环逐批取出
    total_samples = 0

    for batch_index,(batch_x,batch_y) in enumerate(loader,start=1):  #enumerate 再给每一批加上序号：start=1 表示批次编号从 1 开始。
        print(f"第{batch_index}批数据")
        print(f"本批输入：{batch_x}")
        print(f"本批标签：{batch_y}")
        print(f"输入形状：{batch_x.shape}")
        print(f"标签形状：{batch_y.shape}")

        batch_samples = batch_x.size(0)
        total_samples += batch_samples

    print(f"样本总数：{total_samples}")


    #观察shuffle=True,即打乱顺序后的配对
    shuffle_loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        num_workers=0,
    )

    print("\n打乱顺序后：")

    for batch_x, batch_y in shuffle_loader:
        print("输入：", batch_x)
        print("标签：", batch_y)

        matched = torch.all(batch_y == 3 * batch_x + 1).item()
        print("本批配对是否正确：", matched)


if __name__ == "__main__":
    main()

 #   len(dataset): 样本数量；len(loader)：批次数量；batch_x.size(0)：张量第0个维度的长度，也就是有几行，batch_x.size(1)  # 张量第1个维度的长度，也就是有几列