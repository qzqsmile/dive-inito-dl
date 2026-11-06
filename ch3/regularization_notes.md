# 正则化与 Weight Decay

## 训练数据损失

模型在训练数据上的均方误差为：

$$
L_{\text{data}}
=
\frac{1}{n}\sum_{i=1}^{n}
(\hat{y}_i-y_i)^2
$$

其中：

- $n$：样本数量
- $\hat{y}_i$：模型对第 $i$ 个样本的预测值
- $y_i$：第 $i$ 个样本的真实值

## 加入 L2 正则化

加入 L2 正则化后，总损失变为：

$$
L
=
\frac{1}{n}\sum_{i=1}^{n}
(\hat{y}_i-y_i)^2
+
\frac{\lambda}{2}\|w\|_2^2
$$

也可以写成：

$$
L
=
L_{\text{data}}
+
\frac{\lambda}{2}\sum_j w_j^2
$$

其中：

- $L_{\text{data}}$：模型在训练数据上的预测误差
- $w$：模型的权重参数
- $\lambda$：正则化强度
- $\frac{\lambda}{2}\|w\|_2^2$：对权重过大的惩罚项

## Weight Decay

使用普通 SGD 时，加入 L2 正则化后的参数更新可以写成：

$$
w
\leftarrow
w-\eta\left(\frac{\partial L_{\text{data}}}{\partial w}+\lambda w\right)
$$

整理后：

$$
w
\leftarrow
(1-\eta\lambda)w
-
\eta\frac{\partial L_{\text{data}}}{\partial w}
$$

其中，$(1-\eta\lambda)w$ 会让权重逐渐向 $0$ 靠近，这就是 weight decay（权重衰减）。
