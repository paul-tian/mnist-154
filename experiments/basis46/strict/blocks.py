"""Adapted from ajanraj/mnist (MIT, see LICENSE). Independent 46-byte experiment."""

import os
from ctypes import CDLL, c_float, c_int
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize



TEMP = 1.47
D = 46
CHECKPOINTS = 8


def build_engine() -> CDLL:
    """Compile locally, retaining the loaded library only for this process."""
    with TemporaryDirectory() as build:
        library = Path(build) / "search.so"
        run(
            [
                "g++",
                "-std=c++20",
                "-shared",
                "-fPIC",
                "-march=native",
                "-O3",
                "-ffast-math",

                "-fno-math-errno",
                str(Path(__file__).with_name("blocks.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        native = CDLL(str(library))

    # Verify dtype and memory order at the Python/C++ boundary.
    floats = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    rows = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    native.anneal.argtypes = [
        c_int,
        c_int,
        floats,
        floats,
        floats,
        floats,
        c_int,
        c_int,
        c_float,
        c_float,
        c_int,
        c_float,
        c_float,
        rows,
    ]
    native.block.argtypes = [
        c_int,
        c_int,
        c_int,
        floats,
        floats,
        indices,
        floats,
        floats,
        floats,
        indices,
        c_int,
        c_int,
        c_float,
        c_float,
        c_float,
        c_float,
        c_int,
        c_float,
        c_float,
        c_int,
        rows,
        c_int,
        c_int,
        c_float,
        c_int,
    ]
    native.anneal.restype = native.block.restype = None
    return native


def normalization(a):
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype("f")


def contiguous(a, dt="f"):
    return np.require(a, dt, requirements="C")


def codebook():
    chars = np.array(
        [i for i in range(32, 127) if i not in (10, 13, 27, 34, 64, 92)],
        dtype=np.int64,
    )
    # Match NumPy signed 64-bit overflow in the final byte program.
    z = chars[:, None] ** np.arange(11, 21, dtype=np.int64)
    c = z.astype("d")
    c -= c.mean(1, keepdims=True)
    return chars, contiguous(c * (-0.52 / c.std()))


def fit_teacher(X, Y, reg):
    # Whiten features using the regularized covariance.
    gram = X.astype("d").T @ X
    u = np.linalg.inv(np.linalg.cholesky(gram + reg * np.eye(len(gram)))).T
    a = np.ascontiguousarray(X @ u, dtype="f") * np.float32(np.sqrt(len(Y)))
    b = np.eye(10, dtype="f")[Y]
    R = (reg * (u.T @ u)).astype("f")

    def fg(w):
        w = w.reshape(-1, 10).astype("f")
        z = a @ w
        z -= z.max(1)[:, None]
        p = np.exp(z)
        t = p.sum(1)
        loss = (np.log(t) - (b * z).sum(1)).mean() + 0.5 * (w * (R @ w)).sum()
        g = (a.T @ (p / t[:, None] - b)) / len(Y) + R @ w
        return np.float64(loss), g.ravel().astype("d")

    init = (a.T @ b) / len(Y) * 10
    m = minimize(
        fg,
        init.ravel().astype("d"),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 55, "ftol": 1e-9},
    )
    return u @ m.x.reshape(-1, 10) * np.sqrt(len(Y))


def softmax(x):
    t = np.exp(x - x.max(1, keepdims=True))
    return t / t.sum(1, keepdims=True)


class Dataset:
    """Whitened multinomial regression and its curvature for the discrete search."""

    def __init__(self, F, Y, reg):
        self.X = X = normalization(F)
        self.y = Y
        self.teacher = fit_teacher(X, Y, reg)
        self.z = X @ self.teacher
        X = X.astype("d")
        p = softmax(self.z / TEMP)
        Z = np.zeros((D + 1, 10, D + 1, 10))
        F = np.column_stack([X, np.ones(len(X))])
        for ia in range(1, 10):
            for ib in range(ia):
                x = p[:, ia] * p[:, ib]
                z = F.T @ (x[:, None] * F)
                Z[:, ia, :, ia] += z
                Z[:, ib, :, ib] += z
                Z[:, ia, :, ib] = -z
                Z[:, ib, :, ia] = -z
        Z = Z.reshape(((D + 1) * 10,) * 2)
        # Separate curvature attributable to a global change in class scores (H)
        # from the remaining curvature (G) via the Schur complement.
        self.R = Z[:-10, -10:] @ np.linalg.pinv(Z[-10:, -10:], rcond=1e-9)
        S = self.R @ Z[-10:, :-10]
        W = Z[:-10, :-10] - S
        self.factor = np.diag(W).mean()
        self.G = W / self.factor
        self.H = S / self.factor


def anneal(native: CDLL, t: Dataset, C, gain, power, ridge, scale, seed, steps, n):
    p = softmax(t.z / TEMP)
    idx = np.arange(len(t.y))
    b = p[idx, t.y].copy() ** power
    p[idx, t.y] -= 1.0
    g = t.X.T @ (p * b[:, None]) / t.factor
    h = t.G + t.H
    z = np.linalg.solve(h + ridge * np.eye(len(h)), g.ravel())
    # Search trajectories can vary across machines.
    target = t.teacher / TEMP * TEMP - gain * z.reshape(t.teacher.shape) * TEMP
    G, H, wt = contiguous(t.G), contiguous(t.H), contiguous(target / scale)
    out = np.zeros((n, D), dtype="i")
    native.anneal(
        D,
        len(C),
        C,
        G,
        H,
        wt,
        seed,
        steps,
        0.43,
        0.023,
        n,
        0.004,
        1.0,
        out,
    )
    return out


def smooth_loss(t: Dataset, m):
    logits = t.X[::5] @ m
    idx = np.arange(len(logits))
    y = t.y[::5]
    v = logits[idx, y]
    logits[idx, y] = -100
    gap = v - logits.max(1)
    logits -= v[:, None]
    np.exp(np.clip(23 * logits, -80.0, 80.0), out=logits)
    f = (1 - np.exp(-0.2 * np.log1p(logits.sum(1)))) / 0.2
    e = 1 / (1 + np.exp(np.clip(gap * 62, -80, 80)))
    return round(float(e.mean()), 6) + 0.15 * round(float(f.mean()), 6)


class Search:
    """Search a table of 10-dimensional rows, one row for each permitted byte."""

    def __init__(self, t: Dataset):
        self.X = t.X
        self.y = t.y
        self.G, self.H, self.P = map(contiguous, (t.G, t.H, t.R))
        self.syms, self.C = codebook()

    def encode(self, q):
        return bytes(self.syms[q].astype("B"))

    def loss(self, candidates):
        # Evaluate only the eight retained checkpoints on all fitting images.
        result = []
        for q in candidates:
            logits = self.X @ self.C[q]
            rows = np.arange(len(self.y))
            good = logits[rows, self.y]
            logits[rows, self.y] = -np.inf
            gap = good - logits.max(1)
            cost = 0.14 * np.mean(gap <= 0) + 0.79 * np.maximum(0.064 - gap, 0).mean()
            for weight, k in [(0.23, 140), (0.33, 42), (0.19, 19)]:
                z = k * gap
                cost += weight * (0.5 - 0.5 * z / np.sqrt(1 + z * z)).mean()
            result.append(cost)
        return np.array(result)


def adapt(native: CDLL, op: Search, cur, seed: int, prog: float):
    """Propose coordinated byte edits on a reproducible training subsample."""
    rr = np.random.default_rng(seed)
    power = int(rr.choice([1, 2, 2, 4]))
    fac = {1: 0.38, 2: 0.63, 4: 1.0}[power]
    k = rr.uniform(17, 32)
    k2 = rr.uniform(36, 67)
    fl = rr.uniform(0.0048, 0.008) * fac
    samples = int(rr.choice([6144, 8192, 10240, 12288]))
    temp = rr.uniform(0.002, 0.009) * fac**0.64 * (1.0 - 0.52 * prog)
    end = rr.uniform(0.00005, 0.00027)
    fh = fl * rr.uniform(1.7, 2.55)
    breadth = rr.uniform(0.125, 0.32)
    size = int(rr.integers(21, 46))
    policy = int(rr.integers(2))
    sweeps = int(rr.integers(10, 30))
    idx = np.random.default_rng(seed).choice(len(op.X), samples, replace=False)
    X = contiguous(op.X[idx].T)
    y = contiguous(op.y[idx], "i")
    current = cur.copy()
    checks = np.empty((CHECKPOINTS, D), dtype="i")
    chunk = 40
    native.block(
        D,
        len(op.C),
        samples,
        op.C,
        X,
        y,
        op.G,
        op.H,
        op.P,
        current,
        seed,
        CHECKPOINTS * chunk,
        temp,
        end,
        k,
        k2,
        power,
        fl,
        fh,
        chunk,
        checks,
        sweeps,
        size,
        breadth,
        policy,
    )
    return np.unique(checks, axis=0)
