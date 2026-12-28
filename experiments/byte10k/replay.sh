#!/bin/bash
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=$1
archive=$2
split=$3
shift 3
for weights in "$@"; do
    files=$("$py" choose.py "$weights")
    bash bench.sh "$py" "$archive" "$split" $files > "$weights.scores"
    "$py" independent.py "$archive" "$split" $files > "$weights.cross"
    cat "$weights.scores" "$weights.cross"
done
