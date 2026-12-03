import math
import torch


def attention(q, k, v):
    # q.shape 是 [3, 2]，最后一维表示每个查询向量有几个特征
    d_k = q.size(-1)

    # 第 i 行、第 j 列：第 i 个查询与第 j 个键的匹配分数
    scores = (q @ k.T) / math.sqrt(d_k)             #q乘k的转置在除以根号d_k

    # 每一行单独做 softmax，使这一行的权重之和为 1
    weights = torch.softmax(scores, dim=-1)  #每行是一个q查询，每列是一个k键，dim=-1表示沿最后一个维度计算，也就是每行的相加为一
    #                 从第 0 帧取    从第 6 帧取    从第 12 帧取
    # 更新第 0 帧          0.7679        0.1867         0.0454   表示给第六帧的v分配18.67% 的权重
    # 更新第 6 帧          0.3333        0.3333         0.3333
    # 更新第 12 帧         0.0454        0.1867         0.7679
    #scores 和 weights 都是 [3, 3]，因为有 3 帧发起查询，每一帧都要和 3 个键比较。

    # 每个查询分别用自己的那一行权重，对所有 V 加权求和
    output = weights @ v 
    # output 是 [3, 2]，因为每帧得到一个输出，而每个输出是对二维 V 向量的加权和。每列代表一个特征数
    return scores, weights, output


def main():
    x = torch.tensor([
        [2.0, 0.0],  # 第 0 帧
        [1.0, 1.0],  # 第 6 帧
        [0.0, 2.0],  # 第 12 帧
    ])

    q = x
    k = x
    v = x.clone()
    v[2] = torch.tensor([0.0, 10.0])

    scores, weights, output = attention(q, k, v)

    print("匹配分数：\n", scores)
    print("注意力权重：\n", weights)
    print("每行权重之和：", weights.sum(dim=-1))
    print("更新后的帧特征：\n", output)


if __name__ == "__main__":
    main()
## Q 和 K 计算匹配分数 → softmax 得到每行权重 → 权重乘 V 并求和，得到每帧的新特征。