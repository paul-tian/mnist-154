set -eu
py=$1; data=$2; split=$3
shift 3
for name in "$@"; do
  seq 0 9 | xargs -P 10 -n 1 "$py" literal.py "$data" "$split" "$name"
  "$py" compare.py "$data" "$split" "$name"
done
