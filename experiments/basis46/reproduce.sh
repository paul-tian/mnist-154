#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prepare.py
mkdir -p run qr strict
(cd run && python ../select46.py ../train.npz && python -u ../train.py train46.npz | tee train.log)
(cd qr && python ../select_qr.py ../train.npz && python -u ../train.py train46.npz | tee train.log)
(cd strict && python -u train.py ../run/train46.npz | tee train.log)
python check46.py
