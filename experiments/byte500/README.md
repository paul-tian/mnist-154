# MNIST 单图分类的 500 字节实验

预算内最高 497 B / 98.31%，本轮达到 99% 的最小程序为 1361 B / 99.03%。前者比 468 B 单次版仅多答对一张。结果属于探索性比较，多轮开发已查看同一测试集，不能据此断言总体准确率或理论下界。

在 64 位 Python 和 NumPy 下给程序传入一张原始 28×28 uint8 图像 X，输出 p。下表每个文件可单独使用。所有推理、导入、内嵌权重和解码均计入，均为单行可打印 ASCII，无结尾换行。数据加载与测试框架不计。只测试标准 MNIST，未处理纯空白输入。训练和复核使用的 npy、JSON 文件不参与独立程序推理。

| 文件 | 字节 | 正确数 / 10000 | 准确率 |
|---|---:|---:|---:|
| final_shape2.py | 440 | 9778 | 97.78% |
| final_shape0.py | 468 | 9830 | 98.30% |
| avg_final_shape2.py | 469 | 9776 | 97.76% |
| final_golf0.py | 490 | 9825 | 98.25% |
| avg_final_shape0.py | 497 | 9831 | 98.31% |
| final_shape3.py | 500 | 9830 | 98.30% |
| net3_36_0.py | 1160 | 9863 | 98.63% |
| net2_24_0.py | 1167 | 9895 | 98.95% |
| avg_net2_24_0.py | 1202 | 9898 | 98.98% |
| net0_36_0.py | 1279 | 9891 | 98.91% |
| net3_42_0.py | 1286 | 9885 | 98.85% |
| avg_net3_42_0.py | 1321 | 9890 | 98.90% |
| net2_30_0.py | 1361 | 9903 | 99.03% |
| avg_net2_30_0.py | 1396 | 9909 | 99.09% |
| net0_42_0.py | 1425 | 9876 | 98.76% |
| avg_net0_42_0.py | 1460 | 9874 | 98.74% |
| net3_54_0.py | 1542 | 9898 | 98.98% |
| net2_36_0.py | 1555 | 9729 | 97.29% |
| net0_48_0.py | 1573 | 9898 | 98.98% |
| avg_net3_54_0.py | 1577 | 9895 | 98.95% |
| avg_net0_48_0.py | 1608 | 9906 | 99.06% |
| net0_32_1.py | 1644 | 9877 | 98.77% |
| net1_48_1.py | 1645 | 9896 | 98.96% |
| avg_net1_48_1.py | 1680 | 9894 | 98.94% |
| net0_60_0.py | 1869 | 9910 | 99.10% |
| net2_48_0.py | 1944 | 9904 | 99.04% |
| net0_48_1.py | 2291 | 9897 | 98.97% |
| net2_48_1.py | 2905 | 9918 | 99.18% |

## 复核

使用 Keras [mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)，check.py 核对数据和代码 SHA-256，再逐图执行指定的独立源码。省略文件名可跑完整表格。复核只需 NumPy。results.json 每项为字节、正确数和 SHA-256。

```sh
python check.py mnist.npz avg_final_shape0.py net2_30_0.py
```

## 方法

- B 用有限表达式搜索倾斜校正、方向梯度幂、空间高斯池化与压缩函数。probe.py 和 optimize.py 做浮点筛选，后者用 3 轮变异。用训练集前 15000 或 20000 张初筛，最后 10000 张验证。再在前 50000 张做离散搜索，选取若干大小做全 60000 张重新拟合。验证日志与测试结果分开。
- A 的 final 系列每列用一个字符，由 64 位整数幂生成十类系数。只学习字符。shape0 有 6×6×5=180 列，shape2 有 150 列，shape3 和 golf0 有 216 列。数值秩与列数相同。avg_final 对同一张图用三个倾斜系数，合并特征后分类。复用相同字符，但计算成本增加。final JSON 的 length 是 squeeze 前的导出长度，valid 和 teacher 在全量拟合时无留出样本，填 0。
- net 系列保留 B 的特征，改用显式低比特权重对照。名字依次为特征组、隐藏宽度和二值 0 或三值 1。组 0/1/2/3 分别有 150/96/200/128 列，按图减均值后秩减一，见 ranks.log。二值每 13 位存成两个可打印字符。1361 B 模型有 6300 个二值权重，占 970 个字符。avg_net 对三次隐藏层输出的分类分数求和。部分程序用 exec 运行固定的单行循环，无外部代码。
- 网络训练使用 PyTorch MPS，种子 159。相同设置更换平台或非确定性算子可能产生不同权重，尤其二值训练不稳定。训练数据从未包含官方测试图片。网络宽度、编码及多次推理是分轮尝试，官方测试分数用于展示本轮观察到的最小版本。没有独立新测试集。

## 重跑训练

在副本中运行，会覆盖同名文件。需要 Python 3.13、requirements.txt 和支持 C++20 的 g++。训练时间和内存高于单独复核。可选初筛脚本 probe.py、optimize.py、mlptrain.py 都接受同一数据路径。refit.py 直接读取随包保存的候选规格。训练器改编自 [ajanraj/mnist](https://github.com/ajanraj/mnist)，见 LICENSE。原始 [Miles Cranmer 程序](https://x.com/MilesCranmer/status/2137236204248764563)，相关思路见 [ByteDigits](https://github.com/Kane1440/ByteDigits) 和 [mnist-golf-1000](https://github.com/jphilleo/mnist-golf-1000)。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python refit.py mnist.npz
python squeeze.py
python mix.py mnist.npz
python compact.py mnist.npz
python shrink.py mnist.npz
python narrow.py mnist.npz
python pack.py
python dense.py
python verify.py mnist.npz final_*.py net*.py
python ensemble.py mnist.npz net0_48_0.py net3_42_0.py net3_54_0.py net1_48_1.py net0_42_0.py net2_24_0.py net2_30_0.py
```
