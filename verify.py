"""Check the published 154 bytes on the 10,000 official MNIST test images."""
from pathlib import Path

import numpy as np

from evaluate import export, predict
from prepare import dataset, features

ROOT = Path(__file__).resolve().parent


def main():
    ref = ROOT / "reference"
    key = (ref / "key.bin").read_bytes()
    src = (ROOT / "model154.py").read_bytes()
    if len(src) != 154 or src != export(key):
        raise ValueError("The published source differs from the expected model.")
    data = dataset()
    images, labels = data["x_test"], data["y_test"]
    code = compile(src, "model154.py", "exec")
    env = {}
    predictions = []
    for image in images:
        env["X"] = image
        exec(code, env)
        predictions.append(int(env["p"]))
    np.testing.assert_array_equal(predictions, predict(features(images), key))
    np.testing.assert_array_equal(predictions, np.load(ref / "predictions.npy"))
    hits = int(np.sum(labels == predictions))
    print(f"{len(src)} bytes | {len(key)} weight bytes | {hits}/{len(labels)} ({hits/len(labels):.2%})")
    if hits != 9442 or len(labels) != 10000:
        raise RuntimeError("Unexpected score")


if __name__ == "__main__":
    main()
