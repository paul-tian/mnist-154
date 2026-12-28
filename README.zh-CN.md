# 从零搜索 57 个可打印字节

复现对象为 [Miles Cranmer 的推理式](https://x.com/MilesCranmer/status/2137236204248764563) 和 [可打印字符限制](https://x.com/MilesCranmer/status/2137489204334506114)。特征运算、指数和类别决策固定，仅拟合 57 个字符。未复现 Astra 与 PySR 发现公式的过程。没有使用作者的权重初始化，也没有宣称这是原作者的训练流程。

[English](README.md) · [中文讨论原帖](https://x.com/izumihakumei/status/2137449189445689497)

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

## 200 字节挑战

[实验代码与完整模型](experiments/byte200/) · [逐图验证记录](experiments/byte200/verified.txt)

200 字节以内的最佳实测准确率为 **95.98%**。非线性对照中达到 99% 的最短完整程序为 **2,788 字节，99.03%**。十个程序均未同时满足两项条件。使用原图输入，按未压缩可打印 ASCII 文件的全部字节计算，含导入、特征提取、解码和权重。

## 500 字节挑战

[训练脚本和 28 个独立程序](experiments/byte500/) · [逐图验证记录](experiments/byte500/verified.txt)

预算内最好的程序为 **497 字节，98.31%**。本轮达到 99% 的最短程序为 **1,361 字节，99.03%**。多轮探索使用同一份 MNIST 测试集。

## 5,000 字节挑战

[训练与九个独立程序](experiments/byte5000/) · [本轮最佳程序](experiments/byte5000/s60000_7_1_86_1.py)

九级量化卷积网络合并五个位置的预测，在 4,380 字节下达到 **99.61%**。九个程序与独立 PyTorch 实现的预测逐张一致，仍未达到 99.9%。

## 10 KiB 挑战

[训练、独立程序和运行记录](experiments/byte10k/) · [10,148 字节程序](experiments/byte10k/m60000_0_2__48_all.py) · [性能指标](experiments/byte10k/benchmark.json)

验证集预选方案在测试集上达到 **99.58%**，混合精度对照达到 **99.69%**。后者在 Apple M5 Max 上使用 NumPy 预热后串行推理，平均每张 **0.942 毫秒**。两者均未达到 99.9%。
