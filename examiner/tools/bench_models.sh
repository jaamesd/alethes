#!/bin/zsh
# One process per model: their repositories use the same package names. Usage: bench_models.sh GB [--few|base|near|conditions|colour] NAME ...
cd ${0:a:h:h}; export PYTHONPATH=.:tools
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
gb=$1; shift
few=(); while [[ $1 == (--few|base|near|conditions|colour) ]]; do few+=($1); shift; done
for m in $@; do
  nice -n 10 .venv-detect/bin/python -m shared.budget $gb -- .venv-detect/bin/python tools/bench_models.py $few $m 2>&1 | grep -E "FAILED|ms a frame|over the limit|fakeformer head"
done
