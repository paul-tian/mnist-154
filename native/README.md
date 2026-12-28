# A streaming C11 port of the 10,148-byte classifier

[Source](mnist.c) · [Weight extractor](weights.py) · [Test harness](check.py) · [Measurements](results.json)

Run from the repository root with macOS, Apple Clang, Python 3.13 and NumPy. Supply the same Keras archive as the Python experiment.

```sh
python native/check.py mnist.npz
```

For a standalone executable, generate the include file once, then compile. The extractor checks the exact Python source digest and reads its byte literal through the AST. No Python runtime or separate model file is needed by the executable.

```sh
build=$(mktemp -d)
python3 native/weights.py > "$build/weights.inc"
/usr/bin/clang -std=c11 -O3 -I"$build" native/mnist.c -o "$build/mnist"
"$build/mnist" < digits.raw > predictions.csv
```

Input is a stream of row-major 784-byte grayscale images without headers. Output columns are predicted digit, extra-view flag and nanoseconds in predict. Standard error reports peak RSS (bytes on macOS) and static mutable array bytes. Run only one inference at a time per process because the buffers are shared.

| Storage | Bytes |
|---|---:|
| Large float activation buffer | 50,176 |
| Small float activation buffer | 12,544 |
| Decoded int8 kernels | 23,400 |
| Float scales and biases | 1,024 |
| **Static mutable arrays** | **87,144** |
| Packed read-only payload | 9,140 |

The array count excludes the stack, code, read-only constants and C runtime. Convolution accumulates one output pixel at a time, reuses two buffers, and pools before writing the next layer. The 50,632-byte Mach-O executable includes the payload. It has a different size budget from the printable Python source.

The harness streams 100 warm-up images followed by all 10,000 test images. Every prediction and every extra-view flag must match the [Python record](../experiments/byte10k/timings.csv). Float32 arithmetic can still differ on other inputs or toolchains. Timing excludes process launch, decoding the weights once and I/O. RSS uses three separate processes, each consuming the same 30 alternating images as the Python memory test. Only the C process is counted. The Python harness is external.
