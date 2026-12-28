# MNIST · 5,000 字节实验

最优实测为 4,380 B，9,961/10,000。目标为 9,990/10,000。全部程序的文件大小按原始可打印 ASCII 计，包含 NumPy 导入、预处理、网络、参数、解码、平移和分数合并。输入 X 为单张 28×28 uint8 图，输出 p。每个程序独立运行，无须加载训练文件。示例运行方式如下。

```python
import numpy as np
from pathlib import Path
env = {'X': np.load('mnist.npz')['x_test'][0]}
exec(Path('s60000_7_1_86_1.py').read_bytes(), env)
print(env['p'])
```

| 文件 | 字节 | 正确数 | 准确率 |
|---|---:|---:|---:|
| s60000_7_1_86_0.py | 4283 | 9946 | 99.46% |
| packed_s60000_1_1_80_0.py | 4322 | 9944 | 99.44% |
| s60000_7_1_86_9.py | 4363 | 9959 | 99.59% |
| s60000_7_1_86_1.py | 4380 | 9961 | 99.61% |
| packed_s60000_1_1_80_9.py | 4402 | 9956 | 99.56% |
| packed_s60000_1_1_80_1.py | 4419 | 9950 | 99.50% |
| mini_s60000_5_1_86_0.py | 4893 | 9950 | 99.50% |
| mini_s60000_5_1_86_9.py | 4977 | 9956 | 99.56% |
| mini_s60000_5_1_86_1.py | 4994 | 9952 | 99.52% |

后缀 0 表示单次推理，1 表示原图加上下左右各平移一像素，9 表示 3×3 平移。平移使用 numpy.roll，再累加分类分数。9 个程序来自三组权重，每组共享同一套训练结果。九个程序共同错了 11 张，至少一个程序出错的共有 112 张。这项统计只用于诊断。

## 验证和训练

- 使用 [Keras MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)。prepare.py 给出校验值。验证训练按前 5 万张拟合、后 1 万张验证。正式模型从头用全部 6 万张训练，教师也重新训练。测试集未参与训练。多轮开发重复查看过测试集，最佳分数是探索性结果。
- 先用仿射增强训练 212,458 参数教师。单次、五次和九次在验证集分别错 41、37 和 35 张。学生训练逐步切换到离散卷积核，后期固定指数移动平均权重并微调批归一化。模型 1 最终训练 90 轮，验证试验为 80 轮。5 和 7 训练 60 轮。所有卷积核在空间位置间共享。
- packed 为四级权重，每 13 位打包成两个字符。mini 使用三值权重及低精度的批归一化偏置。模型 7 采用 8、8、12、16、16、10 个输出通道，每对九级权重用一个字符，共 6,984 个卷积系数。比较的结构不同，不能把性能差异全部归因于量化位数。
- 早期同架构同种子的 50 轮三值实验，蒸馏版和无蒸馏版导出后单次验证分别正确 9863、9888。固定首层随机种子 81 与学习首层的种子 80 验证正确 9943、9946，种子不同，仅作初筛。随机核仍按普通权重导出，未计入假设的节省。验证日志 val*.log 列依次为文件、字节、正确数、样本量和秒数，其他训练日志记录轮数和错误数。压缩前后的结果可能因舍入而不同。
- 4090 使用 Python 3.11 和 PyTorch 2.9.1+cu128，推理复核使用 Mac 上 64 位 Python 3.13、NumPy 2.5.5 和 PyTorch 2.16.0。GPU 重训存在数值随机性。附带的三个 npz 是独立核对用的权重，独立程序本身不读取它们。

## 复核九个独立程序

将下载的数据放在本目录。在空白工作副本运行。bench.sh 以 10 个进程逐张执行源文件，在当前目录写出预测分片。scores 文件为原始记录，最后一列是源码 SHA-256。cross 日志为独立 PyTorch 实现与实际程序预测不同的张数。

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
files=$(cut -d' ' -f1 scores*.txt)
bash bench.sh python mnist.npz test $files > replay.txt
diff -u <(cat scores*.txt) replay.txt
python independent.py mnist.npz $files
python overlap.py mnist.npz $files
```

## 从头训练正式模型

在副本内运行，导出会覆盖同名文件。仅需复核时跳过这些命令。

```sh
python common.py 60000
python tune.py 60000 1 1 90 80
python deep.py 60000 5 1 60 86
python deep.py 60000 7 1 60 86
python pack13.py s60000_1_1_80.npz
python small.py s60000_5_1_86.npz
python export5.py s60000_7_1_86.npz
python views.py s60000_7_1_86_1.py
```

验证试验先执行 python common.py 50000 和 python teacher_eval.py。student.py 使用配置 0、1、4，50 轮、种子 73。tune.py 使用配置 0、1、3，80 轮、种子 80，首层随机对照用配置 0、种子 81。deep.py 使用 5 和 7，60 轮、种子 86。参数顺序为样本数、配置、是否蒸馏、轮数、种子。只有 student.py 配置 0 另跑了一次不蒸馏的对照。
