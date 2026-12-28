# 从 154 到 10,148 字节的 MNIST 实验

[English](README.md) · [154 B 起点](model154.py) · [10,148 B 最终模型](experiments/byte10k/m60000_0_2__48_all.py) · [C 实现](native/)

从重新训练 57 个字符开始，我们把官方测试集上的错误从 **558 张降到 31 张**。10,148 字节版达到 **99.69%**，比 10 KiB 上限少 92 字节，距 99.9% 还差 21 张。若优先考虑体积，1,361 字节版已经达到 99.03%。

## 各轮代表程序的统一复测

表格按源码大小排序。点击字节数可打开独立程序。输入是一张原始 28×28 uint8 图像 X，输出为数字 p。字节数包括导入、预处理、参数、解码和推理，不含解释器、NumPy、输入和训练代码。

|源码 B|方法|准确率|错图数|进程峰值 MiB|平均 ms/张|万张秒数|
|---:|---|---:|---:|---:|---:|---:|
|[154](model154.py)|57 个重训字符|94.42%|558|41.61|0.135|1.35|
|[161](experiments/basis46/run/independent.py)|46 列独立基|93.46%|654|41.70|0.140|1.40|
|[196](experiments/byte200/model_under200.py)|FFT，低于 200 B|95.57%|443|41.72|0.136|1.36|
|[200](experiments/byte200/model_all.py)|FFT，99 个字符|95.98%|402|41.59|0.138|1.38|
|[468](experiments/byte500/final_shape0.py)|方向梯度|98.30%|170|41.67|0.113|1.13|
|[497](experiments/byte500/avg_final_shape0.py)|三次倾斜校正|98.31%|169|41.77|0.284|2.84|
|[1,361](experiments/byte500/net2_30_0.py)|二值 MLP|99.03%|97|41.53|0.166|1.66|
|[2,788](experiments/byte200/low96_40_4.py)|九级 MLP|99.03%|97|41.88|0.277|2.77|
|[2,905](experiments/byte500/net2_48_1.py)|三值 MLP|99.18%|82|41.59|0.187|1.87|
|[4,380](experiments/byte5000/s60000_7_1_86_1.py)|CNN，五个位置|99.61%|39|41.97|1.898|18.98|
|[9,814](experiments/byte10k/m60000_0_2__one.py)|混合精度 CNN，单次|99.66%|34|42.91|0.792|7.93|
|[9,990](experiments/byte10k/m60000_1_2__51_5.py)|九级 CNN，动态|99.58%|42|42.64|0.757|7.58|
|[10,148](experiments/byte10k/m60000_0_2__48_all.py)|混合精度 CNN，动态|99.69%|31|43.38|0.931|9.31|

Apple M5 Max，macOS 27.3.1，Python 3.13.13，NumPy 2.5.5。单进程串行，预热 100 张后逐张运行官方 10,000 张测试图，每张重新解码权重。耗时不含启动、读取数据和外层编译。内存取三个独立进程的峰值 RSS 中位数，各自交替处理两张图片 30 次，包含 Python 和 NumPy。所有程序均复现原正确数。[复测方法](benchmarks/) · [原始记录](benchmarks/results.jsonl)

[早期单独测量](experiments/byte10k/benchmark.json)的最终程序平均为 0.942 ms/张，进程峰值为 45.42–45.89 MiB。上表对所有版本使用统一脚本重新测量。以本次 43.38 MiB 为基准，C 版峰值内存降低了约 96%。

## 实验过程与取舍

1. **154 → 161 B**。57 列特征只有 46 列线性独立。浮点换基能保留预测，但重新限制为 46 个字符后，选列要额外写 18 字节，抵消了节省的 11 个字符，准确率也下降了。[独立基实验](experiments/basis46/)
2. **200 → 497 B**。先调整梯度和逆 FFT 的输入及取样范围，再换成倾斜校正、方向梯度和高斯池化。468 B 版本用了 180 列特征。多做两次校正只多答对一张，平均耗时超过两倍。[200 B](experiments/byte200/) · [500 B](experiments/byte500/)
3. **突破 99%**。先用 2,788 B 的低比特网络达到 99.03%，后来用 200 个特征和 30 个隐藏单元，把 6,300 个二值权重编码成 970 个字符。完整程序缩至 1,361 B，正确数相同。[二值程序](experiments/byte500/net2_30_0.py)
4. **4,380 B**。卷积核在不同位置复用，6,984 个九级权重每两个存成一个字符。每张图都计算五个位置，达到 99.61%，也是表中最慢的程序。[5,000 B 实验](experiments/byte5000/)
5. **10,148 B**。双教师蒸馏，首两层和最后一层使用九级权重，中间四层使用四级权重。仅 109 张低置信度图触发额外推理，纠正 7 张，同时新增 4 个错误。验证集预选的 9,990 B 方案测试为 99.58%，混合精度对照在测试集上领先。多轮实验重复使用同一测试集，结果属于探索性比较。[10 KiB 实验](experiments/byte10k/) · [逐图记录](experiments/byte10k/timings.csv)

## C 版本的内存和速度

同一模型的 [C11 实现](native/) 逐张复现了全部 10,000 个预测和全部追加推理决定。用 int8 存权重，float32 计算，复用两块缓冲区。可写静态数组合计 **85.1 KiB**，包含运行库的进程峰值 **1.64 MiB**，平均 **0.535 ms/张**。C 只在启动时解码一次，Python 每张重新解码。实测差异同时包含算法实现和运行环境的影响。编译后的可执行文件为 50,632 字节，单独计量。[原始测量](native/results.json)

## 154 字节复现的起点

复现对象为 [Miles Cranmer 的推理式](https://x.com/MilesCranmer/status/2137236204248764563) 和 [可打印字符限制](https://x.com/MilesCranmer/status/2137489204334506114)。特征运算、指数和类别决策固定，仅拟合 57 个字符。未复现 Astra 与 PySR 发现公式的过程。没有使用作者的权重初始化，也没有宣称这是原作者的训练流程。

[中文讨论原帖](https://x.com/izumihakumei/status/2137449189445689497)

![57 个字符生成的权重矩阵](assets/weights.png)

## 复现

先在 64 位环境验证仓库内的 [154 字节程序](model154.py)。推理只需 NumPy。默认下载 Keras MNIST 数据并验证 SHA-256，已有 mnist.npz 时可直接放在仓库根目录。

```bash
git clone https://github.com/paul-tian/mnist-154.git
cd mnist-154
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python verify.py
```

若要重新训练，继续在同一终端执行以下步骤。需要 C++20 编译器（命令名 g++，macOS 可用 Xcode Command Line Tools）。训练时会临时构建动态库。新的训练结果保存在 runs/local 中。

```bash
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs/local
cd runs/local
python ../../prepare.py ../../mnist.npz
python ../../train.py train.npz | tee train.log
python ../../evaluate.py ../../mnist.npz
python ../../inspect_key.py
wc -c model154.py
```

## 实验设计

1. prepare.py 只提取 60,000 张训练图的特征并存入 train.npz。两个梯度、像素乘法、多维逆 FFT 和切片按单图等价方式批量计算。预测时传入一张 28×28 的原始灰度图 X，结果为变量 p。
2. blocks.py 使用白化和正则化多项逻辑回归建立连续权重参考，再利用损失曲率构建离散搜索的代价近似。搜索用的特征逐图归一化，码本按类减均值、统一缩放并反号，保持 argmin 与训练 argmax 一致（平局和浮点舍入另计）。
3. 允许字符为 ASCII 32–126，排除双引号和反斜杠。每个位置的一个字节经 int64 的 11–20 次幂生成十个值。blocks.cpp 从随机索引开始，用退火近似连续参考，再成组修改多个位置并用真实训练子集上的损失评估。train.py 每次试验初始化 40×3 个候选，按训练切片选出 8 个，迭代 40 轮。最终从 4 组独立随机流中按全部训练样本的混合间隔损失选择一组，未用测试集选择模型。没有单独验证集。
4. evaluate.py 在选择结束后才评测所有组，并导出单行 model154.py，无末尾换行。逐图运行它，比较全部 10,000 个预测和批量预测。inspect_key.py 固定其余 56 个位置，遍历一个位置的 93 个选择，生成 one-byte.csv。它是训练后的敏感性分析。
5. Apple Silicon、Apple Clang 21、NumPy 2.5.5 和 SciPy 1.18.1。并行度、编译器、标准库和浮点差异都可能改变搜索轨迹。原始试验的 key.bin、trial*.bin、train.log、results.json 和 predictions.npy 便于对照。这些文件在 [reference](reference/) 目录。

## 来源

blocks.py / blocks.cpp 改编自 [ajanraj/mnist 的 MIT 训练器](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/training)，许可及版权声明见 LICENSE。改动包括替换 AVX-512 内核、调整数据切分、码本、维度、搜索预算与选型。原仓库的 153 字节训练任务和这里的 154 字节任务不同。MNIST 数据不随包分发。

## 本次结果

|试验|训练正确数 / 60000|测试正确数 / 10000|
|---|---:|---:|
|0|56468|9424|
|1|56424|9438|
|2|56507|9456|
|3（训练目标选中）|56569|9442|

作者原串对照为 56731、9511。选中模型与原串有 14 个位置相同，比较在训练结束后进行。本仓库不包含原始权重。第一个字符的对照请看 [one-byte.csv](reference/one-byte.csv)。当前复现了相同字节预算下的近似表现，未达到原帖精度。

## 只保留线性独立特征会怎样？

[46 维消融实验及复现代码](experiments/basis46/) · [161 字节分类器](experiments/basis46/run/independent.py)

在 60,000 张训练图上选取独立列，浮点折叠保留了全部测试预测。重新搜索 46 个可打印字符后，顺序选列得到 **93.46%**，列主元 QR 得到 **92.91%**，禁止全零权重列得到 **92.62%**。顺序选列减少了 11 字节权重，却需要增加 18 字节选择逻辑。
