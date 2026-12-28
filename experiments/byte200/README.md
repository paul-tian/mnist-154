# MNIST 200 字节预算实验

## 结论

没有同时达到 200 B 和 99%。下列每个程序各自只依赖 NumPy，输入 X 是单张 28×28 uint8，输出为 p。程序只含可打印 ASCII 字符，不含末尾换行。计费包含 import、所有推理逻辑、特征选取和全部权重。未使用外部模板、参考图像或测试标签作推理。仅使用 64 位 NumPy。测试集 10,000 张。

|文件|程序 B|训练图片特征矩阵秩|权重字符|测试正确|
|---|---:|---:|---:|---:|
|model_all.py|200|81|99|9598|
|model_under200.py|196|81|99|9557|
|model_rank46.py|158|46|57|9446|
|model_chars46.py|198|37|46|9405|
|model_full46.py|195|46|46|9182|
|low80_64_1.py|2104|80|1456|9891|
|low96_64_1.py|2360|96|1712|9897|
|low96_40_4.py|2788|96|2140|9903|
|low128_80_1.py|3429|128|2780|9909|
|low160_96_1.py|4753|160|4104|9914|

## 运行

用 Python 3.13，先建虚拟环境。仅复核 10 个成品时只需 NumPy。默认从 Keras 下载 mnist.npz 并核对摘要，也可在命令末尾传入其路径。实测运行记录见 verified.txt。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python verify_models.py
```

## 从头训练

请在单独的工作副本运行，避免覆盖实验结果。需要 g++（支持 C++20）、SciPy，运行目录内应有上面用过的 mnist.npz。建议 16 GB 以上内存。所有训练都在 Mac Studio CPU 上执行，浮点与随机轨迹会随编译器、BLAS 和操作系统变化。四个可复现实验阶段如下。

```bash
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 1. 浮点评估和小模型。bench 只用前 16000 训练图作快速筛查。
python bench.py mnist.npz
for f in race second third final score; do python "$f.py" mnist.npz || break; done
# 2. 构建 HOG 特征文件，与核回归对照
python nonlinear.py mnist.npz
python kernel_race.py mnist.npz
python large.py mnist.npz
# 3. 其他量化对照，复核主结果时可跳过
python pack.py mnist.npz
python mlp.py mnist.npz
# 4. 低比特神经网络，需要第 2 步的 hog.npy
python low.py mnist.npz
python smaller.py mnist.npz
python export_net.py mnist.npz
```

## 方法和边界

- 第 1 阶段：66 套浮点特征设置，18 套离散字符试验。最初两种除法表达式在估算长度时漏算括号，已修正导出逻辑，其中编号 3 实际 202 B，超预算排除，不影响选中结果。以 JSON 中的计数为准。0–17.json 保存候选，selection.json 保存各预算对应的选择，scores.json 保存用全体训练图重新搜索后的结果。
- 对 200 字节内的各组先用训练集前 50,000 张拟合，按最后 10,000 张选择结构，再用 60,000 张重训。候选 g 表示二次梯度和多维 iFFT，sk 额外做整数行平移校正；q、h、c、z、m、r 是不同的方向梯度构造。最终模型中部分字符可能生成全零列，原样计入字节。秩以原始特征矩阵为准。
- 大模型使用倾斜校正、平滑、8 个方向的梯度响应与正弦投影。低比特神经网络共比较 8+15 组配置（存在重复），采用量化感知训练，三值每字符 4 个权重，九值每字符 2 个。独立导出时将平滑变换写成 NumPy 矩阵运算。验证时要求与批量推理 10,000 个输出全部相同。nets.json 记录精确字节数。
- 核回归、8 位 MLP 只作诊断，large_results.json 等文件里面的存储只指参数，不能与完整程序混算。所有研究使用同一已公开测试集，多轮探索中已经看到前序实验的测试结果。各组按验证集选型，最短达标程序为已评测模型的事后比较，不主张独立盲测纪录或理论最短。
- 基础训练器来自 [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154) 对 [ajanraj/mnist](https://github.com/ajanraj/mnist) 的移植，见 LICENSE。原始编码来自 [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563)。梯度乘积、矩校正与正弦投影的设计参考 [ByteDigits](https://github.com/Kane1440/ByteDigits) 中记录的思路。
