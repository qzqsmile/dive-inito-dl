# 4.4 Softmax 回归（从零实现）代码说明

对应 Notebook： ch4/4_4.ipynb。

本节的目标是：不用 nn.Linear 等高级组件，手动实现 Softmax 回归模型，并使用 Fashion-MNIST 完成训练、预测和错误样本可视化。

## 一、整体流程

~~~text
图片 X
  ↓ 展平
XW + b
  ↓ Softmax
每个类别的预测概率
  ↓ 交叉熵
计算损失并更新 W、b
~~~

默认 Fashion-MNIST 的形状变化：

~~~text
图片 batch： [256, 1, 28, 28]
展平后：    [256, 784]
模型输出：  [256, 10]
~~~

其中 256 是 batch 大小，1 是灰度通道，784 = 28 × 28，10 是类别数量。

## 二、导入工具

~~~python
import torch
from d2l import torch as d2l
~~~

torch 负责张量运算、自动求导和优化器。d2l 是 Dive into Deep Learning 工具包，提供数据集、训练器和模型基类。

## 三、理解按维度求和

~~~python
X = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
X.sum(0, keepdims=True), X.sum(1, keepdims=True)
~~~

矩阵 X 的形状是 [2, 3]：

~~~text
sum(0)：按列求和 -> [[5, 7, 9]]
sum(1)：按行求和 -> [[6], [15]]
~~~

keepdims=True 会保留被压缩的维度，方便后面进行广播运算。Softmax 中需要对每一行求和，因此这里的理解很重要。

## 四、手动实现 Softmax

~~~python
def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdims=True)
    return X_exp / partition
~~~

Softmax 公式：

~~~text
softmax(x_i) = exp(x_i) / sum(exp(x_j))
~~~

执行过程：

1. torch.exp(X)：对每个类别分数取指数。
2. sum(1, keepdims=True)：计算每一行的总和，作为分母。
3. X_exp / partition：把分数归一化成概率。

每一行代表一张图片，每一行的概率之和应该等于 1。实际项目中通常使用数值更稳定的 torch.softmax(X, dim=1)。

## 五、测试 Softmax

~~~python
X = torch.rand((2, 5))
X_prob = softmax(X)
X_prob, X_prob.sum(1)
~~~

这里随机生成两条、每条包含 5 个类别分数的数据。

- X_prob 是 Softmax 后的概率。
- X_prob.sum(1) 检查每一行概率之和。

输出通常是：

~~~text
tensor([1., 1.])
~~~

随机输入只是为了测试函数，不代表真实分类结果。

## 六、定义 Softmax 回归模型

~~~python
class SoftmaxRegressionScratch(d2l.Classifier):
    def __init__(self, num_inputs, num_outputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = torch.normal(0, sigma, size=(num_inputs, num_outputs),
                              requires_grad=True)
        self.b = torch.zeros(num_outputs, requires_grad=True)

    def parameters(self):
        return [self.W, self.b]
~~~

SoftmaxRegressionScratch 表示“从零实现的 Softmax 回归模型”。它继承 d2l.Classifier，可以复用分类模型的训练、验证和准确率相关功能。

构造函数中的参数：

- num_inputs：输入特征数。28 × 28 图片对应 784。
- num_outputs：类别数。Fashion-MNIST 对应 10。
- lr：学习率。
- sigma：权重随机初始化的标准差。

save_hyperparameters 会保存这些参数，例如 self.lr、self.num_inputs 和 self.num_outputs。

权重矩阵 W 的形状是：

~~~text
W.shape = [784, 10]
~~~

偏置向量 b 的形状是：

~~~text
b.shape = [10]
~~~

requires_grad=True 表示反向传播时需要计算梯度，但参数不会自动更新，更新由优化器完成。

由于这里没有使用 nn.Linear，因此通过 parameters 方法手动告诉优化器模型参数是 W 和 b。

## 七、定义前向传播

~~~python
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = X.reshape((-1, self.W.shape[0]))
    return softmax(torch.matmul(X, self.W) + self.b)
~~~

如果输入 batch 的形状是：

~~~text
[256, 1, 28, 28]
~~~

reshape 后变成：

~~~text
[256, 784]
~~~

其中 -1 让 PyTorch 自动推断 batch 大小。

矩阵运算：

~~~text
[256, 784] @ [784, 10] -> [256, 10]
~~~

每张图片得到 10 个类别分数，最后经过 Softmax 转换为 10 个类别概率。

调用 model(X) 时，PyTorch 会自动调用 forward。

## 八、取出真实类别的预测概率

~~~python
y = torch.tensor([0, 2])
y_hat = torch.tensor([[0.1, 0.3, 0.6],
                      [0.3, 0.2, 0.5]])
y_hat[[0, 1], y]
~~~

含义是：

~~~text
第 0 张图片真实类别是 0 -> 取 y_hat[0, 0] = 0.1
第 1 张图片真实类别是 2 -> 取 y_hat[1, 2] = 0.5
~~~

结果是：

~~~text
tensor([0.1000, 0.5000])
~~~

这一步取出了每张图片在真实类别上的预测概率。

## 九、定义交叉熵损失

~~~python
def cross_entropy(y_hat, y):
    return -torch.log(y_hat[range(len(y_hat)), y]).mean()

cross_entropy(y_hat, y)
~~~

交叉熵只关注真实类别的预测概率：

~~~text
损失 = - 平均值(log(真实类别的预测概率))
~~~

在示例中：

~~~text
p = [0.1, 0.5]
损失 = -(log(0.1) + log(0.5)) / 2 ≈ 1.4979
~~~

规律：

- 真实类别概率越接近 1，损失越小。
- 真实类别概率越小，损失越大。

这个自定义函数要求 y_hat 已经经过 Softmax。实际项目中通常使用 torch.nn.functional.cross_entropy，它直接接收原始分数且数值更稳定。

## 十、把损失函数添加到模型

~~~python
@d2l.add_to_class(SoftmaxRegressionScratch)
def loss(self, y_hat, y):
    return cross_entropy(y_hat, y)
~~~

把 loss 方法添加到模型中，使 d2l.Trainer 知道如何计算模型损失。

## 十一、创建数据、模型并训练

~~~python
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegressionScratch(num_inputs=784, num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
~~~

data 加载 Fashion-MNIST，每个 batch 有 256 张图片。默认图片是 28 × 28，所以输入特征数是 784。

model 的参数形状为：

~~~text
W.shape = [784, 10]
b.shape = [10]
~~~

trainer 设置训练 10 个 epoch。一个 epoch 表示完整遍历一次训练集。

fit 会自动执行：

~~~text
读取 batch
  ↓
前向传播
  ↓
计算 loss
  ↓
反向传播计算梯度
  ↓
优化器更新 W 和 b
  ↓
在验证集上计算 loss 和 accuracy
~~~

## 十二、使用训练好的模型预测

~~~python
X, y = next(iter(data.val_dataloader()))
preds = model(X).argmax(axis=1)
preds.shape
~~~

next(iter(data.val_dataloader())) 从验证集中取出一个 batch。

model(X) 得到每张图片属于 10 个类别的概率。argmax(axis=1) 选择概率最大的类别作为预测结果。

如果 batch 大小是 256：

~~~text
preds.shape = torch.Size([256])
~~~

表示 256 张图片各得到一个预测类别。

## 十三、查看预测错误的图片

~~~python
wrong = preds.type(y.dtype) != y
X, y, preds = X[wrong], y[wrong], preds[wrong]
labels = [f'{a}\n{b}' for a, b in zip(
    data.text_labels(y), data.text_labels(preds))]
data.visualize((X, y), labels=labels)
~~~

wrong 是一个布尔数组：

~~~text
True  -> 预测错误
False -> 预测正确
~~~

X、y、preds 过滤后，只保留预测错误的样本。

labels 将数字标签转换为文字，并生成两行标题：

~~~text
真实类别
预测类别
~~~

例如：

~~~text
shirt
coat
~~~

表示真实类别是 shirt，但模型预测成了 coat。

最后，data.visualize 显示错误分类的图片，并把真实类别和预测类别写在图片上方。默认布局是一行八列，因此通常显示前八个错误样本。

## 十四、关键理解

1. 这是一个线性分类模型，不是卷积神经网络。
2. 模型核心计算是 softmax(X @ W + b)。
3. y 是数据集提供的真实标签，不是模型理解图片后产生的。
4. text_labels 只是把数字类别编号转换成文字。
5. num_inputs=784 只适用于 28 × 28 图片；如果图片是 32 × 32，应使用 1024。
6. 当前 Notebook 已使用项目 .venv 完整执行成功。
