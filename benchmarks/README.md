# Measuring the NumPy programs

From the repository root on macOS with Python 3.13 and NumPy 2.5.5, supply the [Keras archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and run

```sh
python benchmarks/measure.py mnist.npz > rerun.jsonl
```

[Recorded run](results.jsonl) begins with the machine and software versions. Each subsequent line includes the program digest, correct count, wall seconds, mean, median, p95 and peak resident memory in bytes. Files are evaluated sequentially in fresh processes. Each model must reproduce its original hit count.

- Timing covers the full 10,000-image test set after 100 warm-ups. The input archive and outer compilation are excluded. Each prediction uses a fresh namespace, including weight decoding and any embedded exec. Library thread limits are set to one. This is a single run per program.
- For RAM, three additional processes per model each get only two images, test indices 0 and 151, alternating for 30 predictions. The table uses the median process high-water mark from macOS getrusage. Each record also includes the baseline before loading the classifier, and full_peak for the separate full-dataset run.
- The [original 10 KiB profile](../experiments/byte10k/benchmark.json) used a different harness and measured each path separately. Its timings and memory figures remain available. The [C comparison](../native/) measures a compiled streaming implementation with one-time decoding.
