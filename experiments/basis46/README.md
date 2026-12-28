# MNIST 从 57 个字符到 46 个字符

原始基线为 [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154)，特征由 [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563) 提出。训练器沿用该复现仓库对 [ajanraj/mnist](https://github.com/ajanraj/mnist) 的移植（MIT 许可见 LICENSE）。实验受 [Philip Mocz 的 Noether 示例](https://github.com/pmocz/noether/tree/main/examples/mnist) 启发。

## 使用

Python 3.13、可作为 g++ 调用的 C++20 编译器，在 Apple Silicon 上运行。所有文件均在 experiments/basis46 目录或子目录生成，不修改原仓库。默认从 Keras 下载 MNIST 或读取当前目录 mnist.npz。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# 使用交付的权重验证结果
python prepare.py
(cd run && python ../select46.py ../train.npz)
(cd qr && python ../select_qr.py ../train.npz)
python check46.py
# 从头重新训练三组（覆盖本目录中交付的权重和结果，建议在副本执行）
bash reproduce.sh
```

## 实验口径

- 所有模型使用同一组 57 列原始特征。只用 60,000 张训练图片的特征选列。run 按列顺序保留数值秩增加的列。qr 用带列主元的 QR 选列，再按原索引排序。strict 复用 run 的列，另排除 ASCII 64（@），确保十维权重向量都不全为零。
- 每组从零开始 4 次训练。训练时只接受 46 维特征，使用 11–20 次幂、带符号 int64 回绕以及和基线相同的训练预算，按训练集间隔损失选择。每个目录的 key.bin 都有 46 字节。baseline57.bin 只在 check46.py 对照评估时使用。
- 第三组排除 @ 后使用 92 个候选字符，另两组为 93 个。所有结果都基于公开的同一测试集，属于探索性对照。不同 BLAS、编译器或平台可能改变离散搜索轨迹。QR 若选出其他独立列，请同时修改 check46.py 对应的选择表达式。验证器逐图比对两种导出的预测。
- independent.py 在分类打分前删除 11 列，只存 46 个字符。padded.py 改用 11 个固定 @ 填回被删除的位置，使程序短一些，但实际存储 57 个字符。运行时环境含单张 28×28 uint8 图片 X，预测数字为 p。两者都需要 NumPy，源码无末尾换行。
- results.json 的 merged_hits 是允许任意浮点权重的对照。outside_codebook 统计按固定尺度、消除每列的公共类别偏移后，仍无法用原 93 个字符逐列表示的折叠权重数量。它不构成准确率上限的证明。

## 实测结果

|方案|训练集选中模型的测试正确数|四次测试均值|全零权重列|显式代码长度|
|---|---:|---:|---:|---:|
|基线 57|9442|94.40%|1|154 B|
|run|9346|93.12%|4|161 B|
|qr|9291|92.81%|1|169 B|
|strict|9262|92.83%|0|161 B|

严格版的 46 字节以一个空格开头，不能去除。基线的四次命中数为 9424、9438、9456、9442。各组分别按训练损失选型。两种独立列的浮点折叠均保留全部基线预测。程序长度是本次找到的写法，没有证明全局最短。
