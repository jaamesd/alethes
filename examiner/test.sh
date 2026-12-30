#!/bin/zsh
# test.sh [NAME ...]: runs the examiner's tests, each in the environment its first lines name, four at a time.
# They need no recordings. Without one of its own a test uses .venv.
cd ${0:a:h}; export PYTHONPATH=.:tools:tests; mkdir -p work/tests
names=($@); (( $#names )) || names=({tests,checks/*}/test_*.py(:t:r) tests/test_*.mjs(:t:r))
one() {
  local f=(tests/$1.py(N) checks/*/$1.py(N)) log=work/tests/$1.log
  if (( ! $#f )); then node tests/$1.mjs > $log 2>&1 && echo "ok       $1" || { echo "FAILED   $1  ($log)"; return 1; }; return; fi
  local v=${ENVS[$1]:-$(head -12 $f | grep -oE '\.venv(-[a-z]+)?' | head -1)}; v=${v:-.venv}
  [[ -x $v/bin/python ]] || v=.venv
  [[ -x $v/bin/python ]] || { echo "skipped  $1  (run ./setup.sh first)"; return; }
  [[ $1 == test_scene3d ]] && ! $v/bin/python -c "import metal_gauss" 2>/dev/null && { echo "skipped  $1  (needs metal-gauss, see notes/SCENE3D.md)"; return; }
  local run=($v/bin/python $f); grep -q '^import pytest\|pytest -q' $f && run=($v/bin/python -m pytest -q $f)
  $run > $log 2>&1 && echo "ok       $1" || { echo "FAILED   $1  ($log)"; return 1; }
}
# environments of tests that do not name one
typeset -A ENVS=(test_newest .venv-pad test_ambient .venv-vitals test_actions .venv-vitals test_head3d .venv-vitals test_ledlight .venv-vitals test_softface .venv-soft
  test_mirror .venv-scene test_tiewall .venv-scene test_wallmore .venv-scene test_wallside .venv-scene)
bad=$(mktemp work/tests/bad.XXXX)
for n in $names; do
  while (( ${#jobstates} >= 4 )); do sleep 0.1; done
  { one $n || echo $n >> $bad } &
done
wait; b=($(<$bad)); rm $bad
(( $#b )) && { echo "failed: $b"; exit 1; } || echo "all passed or skipped"
