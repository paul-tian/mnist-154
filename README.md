# MNIST from 154 to 10,148 bytes

[中文说明](README.zh-CN.md) · [Original post](https://x.com/MilesCranmer/status/2137236204248764563) · [Author’s rules](https://x.com/MilesCranmer/status/2137489204334506114) · [Discussion in Chinese](https://x.com/izumihakumei/status/2137449189445689497)

[Final NumPy program](experiments/byte10k/m60000_0_2__48_all.py) · [Streaming C port](native/)

Starting with 57 independently trained characters, we reduced errors from **558 to 31** on 10,000 MNIST test images. The 10,148-byte model scored **99.69%**, leaving 92 bytes under the 10 KiB cap and 21 more errors than the 99.9% target allows. The smallest model we found above 99% used 1,361 bytes.

## Milestones on one machine

Rows are sorted by source size. Click a byte count for the executable Python source. Each program takes a raw 28×28 uint8 image X and produces the digit p. We count imports, preprocessing, parameters, decoding and inference. Python, NumPy, input data and training code are excluded.

|Source B|Method|Accuracy|Errors|Peak RSS MiB|Mean ms/image|10k seconds|
|---:|---|---:|---:|---:|---:|---:|
|[154](model154.py)|57 learned bytes|94.42%|558|41.61|0.135|1.35|
|[161](experiments/basis46/run/independent.py)|46-column basis|93.46%|654|41.70|0.140|1.40|
|[196](experiments/byte200/model_under200.py)|FFT, under 200 B|95.57%|443|41.72|0.136|1.36|
|[200](experiments/byte200/model_all.py)|FFT, 99 characters|95.98%|402|41.59|0.138|1.38|
|[468](experiments/byte500/final_shape0.py)|Directional gradients|98.30%|170|41.67|0.113|1.13|
|[497](experiments/byte500/avg_final_shape0.py)|Three deskews|98.31%|169|41.77|0.284|2.84|
|[1,361](experiments/byte500/net2_30_0.py)|Binary MLP|99.03%|97|41.53|0.166|1.66|
|[2,788](experiments/byte200/low96_40_4.py)|Nine-level MLP|99.03%|97|41.88|0.277|2.77|
|[2,905](experiments/byte500/net2_48_1.py)|Ternary MLP|99.18%|82|41.59|0.187|1.87|
|[4,380](experiments/byte5000/s60000_7_1_86_1.py)|CNN, five views|99.61%|39|41.97|1.898|18.98|
|[9,814](experiments/byte10k/m60000_0_2__one.py)|Mixed CNN, one pass|99.66%|34|42.91|0.792|7.93|
|[9,990](experiments/byte10k/m60000_1_2__51_5.py)|Nine-level CNN, adaptive|99.58%|42|42.64|0.757|7.58|
|[10,148](experiments/byte10k/m60000_0_2__48_all.py)|Mixed CNN, adaptive|99.69%|31|43.38|0.931|9.31|

Apple M5 Max, macOS 27.3.1, Python 3.13.13, NumPy 2.5.5. We ran each program serially on 10,000 images after 100 warm-ups, decoding weights on every image. Timing excludes startup, loading data and outer compilation. RAM is the median peak RSS of three fresh processes, each alternating two images for 30 predictions, including Python and NumPy. All hit counts matched the original runs. [Protocol](benchmarks/) · [Raw data](benchmarks/results.jsonl)

The [earlier standalone profile](experiments/byte10k/benchmark.json) measured 0.942 ms/image and 45.42–45.89 MiB on the same final program. The table uses the new common harness for every model. The native implementation reduced peak RSS by about 96% relative to the 43.38 MiB rerun.

## What changed between rounds

1. **154 → 161 B**. The 57 features had rank 46. Floating-point folding preserved predictions. Relearning 46 printable characters reduced accuracy, and the extra 18 bytes for column selection outweighed the 11 saved characters. [Basis experiment](experiments/basis46/)
2. **200 → 497 B**. We varied the gradient and inverse FFT sampling, then switched to deskewing, directional gradients and Gaussian pooling. The 468-byte model used 180 features. Two extra deskews bought one more correct prediction and more than doubled mean latency. [200 B](experiments/byte200/) · [500 B](experiments/byte500/)
3. **Crossing 99%**. A 2,788-byte quantized network reached 99.03%. Later, 200 features and 30 hidden units let us pack 6,300 binary weights into 970 characters. The [1,361-byte program](experiments/byte500/net2_30_0.py) matched that score.
4. **4,380 B**. A CNN shared kernels across locations and stored two nine-level weights per character for 6,984 weights. Five views of every image yielded 99.61% and the highest latency in this table. [5,000 B experiments](experiments/byte5000/)
5. **10,148 B**. We distilled two teachers into a CNN with nine levels in the first two and last layers and four in the middle. Extra views on 109 low-margin images fixed seven errors and introduced four. The validation pick scored 99.58% on the test set, behind the mixed-precision alternative. Repeated use of this test set makes these comparisons exploratory. [10 KiB experiments](experiments/byte10k/) · [Per-image log](experiments/byte10k/timings.csv)

## Native memory and latency

The [C11 port](native/) matched all 10,000 predictions and all decisions to compute extra views. It uses int8 weights, float32 computation and two reusable activation buffers. Static mutable arrays total **85.1 KiB**. Peak process RSS was **1.64 MiB** and mean latency was **0.535 ms/image**. C decodes once at startup while Python decodes per image, so the difference reflects both implementation and runtime. The compiled executable was 50,632 bytes, measured separately from source size. [Raw results](native/results.json)

## Reproducing the original 154-byte experiment

Can you learn a new 57-character string for Miles Cranmer’s classifier without starting from his weights? **Yes.** The selected model gets **9,442 of 10,000** MNIST test images right (94.42%). Cranmer’s published string gets 9,511 (95.11%).

We kept the feature formula and decoder fixed and searched for the bytes from scratch. This reproduces the task, with an independent training procedure. It does not reproduce the original Astra + PySR formula search or establish how Cranmer trained his string.

![The 10 by 57 weight matrix generated by the learned key](assets/weights.png)

## The complete classifier

```python
from numpy import*;d=gradient;p=argmin([*b"!,!5&!hEAcMmrae/A0zFaW@xvHqjbTsgyr=DEfw;S* mzG-Rg}aR;ejjP"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

[model154.py](model154.py) contains exactly 154 printable ASCII bytes, including the NumPy import and the 57-byte key. There is no trailing newline. Supply one 28×28 grayscale NumPy array named `X` with pixel values 0–255 and read the prediction from `p`. The byte count excludes Python, NumPy, input data, training code and working memory. Use a 64-bit NumPy environment.

## Verify the published result

```bash
git clone https://github.com/paul-tian/mnist-154.git
cd mnist-154
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python verify.py
```

This downloads [Keras MNIST](https://keras.io/api/datasets/mnist/) and checks its SHA-256. For offline use, pass a local archive as `python verify.py /path/to/mnist.npz`. The verifier runs the literal program on every test image and compares each prediction with both the batched implementation and the saved predictions.

## Train your own 57 bytes

From the activated environment above, use a C++20 compiler available as `g++` (Apple Clang works). The training script compiles a temporary shared library. Run in a separate directory to preserve the original results.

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

1. [Prepare](prepare.py) extracts 57 features per image from the 60,000 training examples. It computes gradients twice, multiplies by the input and applies a multidimensional inverse FFT. Training reads only the resulting training archive.
2. [Fit](blocks.py) learns a regularised linear classifier on normalised features. Each printable byte generates a ten-dimensional weight vector through signed 64-bit powers from 11 to 20. Excluding the double quote and backslash leaves 93 choices per position.
3. [Search](blocks.cpp) uses simulated annealing with a curvature-based approximation, then proposes joint edits to groups of bytes. Each trial starts with 120 candidates and refines eight over 40 rounds.
4. [Select](train.py) minimises a training-set margin loss across four trials. [Evaluate](evaluate.py) scores the frozen candidates. There is no separate validation split. Test scores were available for the original formula before this experiment.

## Results

| Trial | Train correct / 60,000 | Test correct / 10,000 | Test accuracy |
|---|---:|---:|---:|
| 0 | 56,468 | 9,424 | 94.24% |
| 1 | 56,424 | 9,438 | 94.38% |
| 2 | 56,507 | 9,456 | 94.56% |
| **3 · selected** | **56,569** | **9,442** | **94.42%** |

Trial 2 scored higher on the test set. Trial 3 was selected before test evaluation. The learned string shares 14 positions with Cranmer’s published string. The original weights are not bundled.

**What does one character do?** Holding the other 56 positions fixed, changing the first character from `!` to `@` reduced training accuracy from 94.28% to 61.43%. ASCII 64 raised to powers 11–20 wraps to zero in int64, effectively switching that feature off. [All 93 substitutions](reference/one-byte.csv) · [Training log](reference/train.log) · [Results](reference/results.json)

Tested on Apple Silicon with Python 3.13, Apple Clang 21, NumPy 2.5.5 and SciPy 1.18.1. Compiler, shuffle implementation and floating-point differences can change the discrete search trajectory. Use [reference/](reference/) for the exact reported run.

## Credits

- [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563) published the inference formula, byte encoding and original result. [@izumihakumei’s post](https://x.com/izumihakumei/status/2137449189445689497) prompted this experiment.
- The search engine in `blocks.py` and `blocks.cpp` adapts [ajanraj/mnist’s MIT-licensed trainer](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/training). Changes include portable replacements for AVX-512 routines, a different feature set and codebook, and a new trial schedule. See [LICENSE](LICENSE) for the upstream notice.
- MNIST is downloaded separately. This repository contains the independently fitted weights and evaluation records.

## What if we keep only independent features?

[46-feature ablation, training code and raw logs](experiments/basis46/) · [Selected 161-byte program](experiments/basis46/run/independent.py)

The 57-column training matrix has numerical rank 46. Folding the original weights into a floating-point basis preserved every test prediction. Relearning 46 printable characters instead reached **93.46%** with greedy column selection and **92.91%** with pivoted QR. The strict variant disallowed zero columns and scored **92.62%**. These results use the training-loss winner for each method. Encoding the greedy selection costs 18 extra source bytes, outweighing the 11 bytes saved on weights.
