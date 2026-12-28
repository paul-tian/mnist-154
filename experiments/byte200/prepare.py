import hashlib
import sys
import urllib.request
from pathlib import Path
import numpy as np

URL = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
SHA = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
def features(images, axes=(1, 2, 3, 4), gate=True):
    # The batch axis must never participate in gradient or FFT operations.
    chunks = []
    for start in range(0, len(images), 100):
        x = images[start:start + 100].astype(np.float64)
        first = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
        second = np.stack(np.gradient(first, axis=(1, 2, 3)), axis=1)
        z = second * x[:, None, None] if gate else second
        out = np.fft.irfftn(z, axes=axes).transpose(0, 4, 3, 2, 1)
        chunks.append(out[:, :, :3].reshape(len(x), -1)[:, :57])
    return np.concatenate(chunks)


def dataset():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('mnist.npz')
    if not path.exists() and len(sys.argv) == 1:
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError('Unexpected download')
        with path.open('xb') as file:
            file.write(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the original Keras MNIST archive')
    data = np.load(path, allow_pickle=False)
    return data

if __name__ == "__main__":
    archive = dataset()
    x = features(archive["x_train"])
    y = archive["y_train"]
    assert x.shape == (60000, 57)
    np.savez("train.npz", x=x, y=y)
    print(x.shape, y.shape)
