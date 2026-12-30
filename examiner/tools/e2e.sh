#!/bin/zsh
# Virtual phone -> notaries -> bundle -> examiner. Run where the examiner runs.
# usage: e2e.sh <mode 1|2> [attack] [segments]
# attacks: any `alethes run --attack` name, or the renderer's own: imu-mismatch,
# overlay, second-screen, second-screen-flipped. VP_NOISE etc. pass through to the renderer.
# E2E_NO_CAPTURE=1 withholds capture.json, as an older app would.
# (E2E_SLOT_MS, default 33; E2E_SEGMENT_MS, default 1000: the renderer is not real time).
set -e
export PYTHONPATH=.:tools
cd "$(dirname "$0")/.."
MODE=${1:-2}; ATTACK=${2:-}; SEGMENTS=${3:-10}
BIN=${ALETHES_FAST_BIN:-$PWD/../notary/target/release/alethes}
PY=${ALETHES_PY:-$PWD/.venv/bin/python}
VALIDATOR=${ALETHES_VALIDATOR:-http://127.0.0.1:8788}
OUT=work/e2e/mode$MODE-${ATTACK:-honest}-$(date +%H%M%S)
mkdir -p work/e2e
EXTRA=()
case $ATTACK in
  imu-mismatch|overlay|second-screen|second-screen-flipped) export VP_ATTACK=$ATTACK ;;
  ?*) EXTRA=(--attack $ATTACK) ;;
esac
  SEG=${E2E_SEGMENT_MS:-1000}
  NOTARIES=(${=ALETHES_NOTARY_ARGS:---notary http://127.0.0.1:8777 --notary http://127.0.0.1:8778})
  $BIN run $NOTARIES --min-notaries 2 --mode ${${MODE/1/direct}/2/reflected} --segments $SEGMENTS \
    --slot-ms ${E2E_SLOT_MS:-33} --segment-ms $SEG --max-receipt-age-ms $((2 * SEG > 1000 ? 2 * SEG : 1000)) $EXTRA \
    --render "$PY $PWD/tools/virtual_phone.py" --out $OUT >/dev/null
  SID=$($PY -c "import json,fast; print(next(fast.block_id(b['block']) for b in json.load(open('$OUT/manifest.json'))['blocks'] if b['block']['kind'] == 'open'))")
curl -sf -X PUT --data-binary @$OUT/manifest.json $VALIDATOR/v1/bundle/$SID/manifest.json >/dev/null
if [[ -f $OUT/capture.json && -z $E2E_NO_CAPTURE ]]; then
  curl -sf -X PUT --data-binary @$OUT/capture.json $VALIDATOR/v1/bundle/$SID/capture.json >/dev/null
fi
for f in $OUT/parts/*; do
  curl -sf -X PUT --data-binary @$f $VALIDATOR/v1/bundle/$SID/parts/${f:t} >/dev/null
done
# the last entry's inclusion proof exists only once the witness's next tick is out
sleep 1.2
curl -sf -X POST $VALIDATOR/v1/bundle/$SID/validate >/dev/null
while true; do
  R=$(curl -sf $VALIDATOR/v1/bundle/$SID/report)
  [[ $(print -r -- $R | $PY -c "import json,sys; print(json.load(sys.stdin)['status'])") == done ]] && break
  sleep 1
done
print -r -- $R | $PY -c "
import json,sys
r=json.load(sys.stdin)['report']
c=r.get('content',{})
((c.get('pattern',{}).get('led') or {}).get('spot') or {}).pop('series', None)
print('mode $MODE ${ATTACK:-honest}:', 'VERDICT', r['verdict'], '|', '; '.join(r['reasons']) or 'no objections', '| notes:', '; '.join(r.get('notes', [])) or 'none')
print('  timing ', json.dumps(r.get('timing')))
print('  pattern', json.dumps(c.get('pattern')))
print('  motion ', json.dumps(c.get('motion')))
print('  rigid  ', json.dumps(c.get('rigid')))
print('  signals', json.dumps([[s['name'], s['result'], s['strength']] for s in c.get('signals', [])]))
if 'frame_bounds' in r: print('  frame bounds, ms per notary', json.dumps(r['frame_bounds']['window_ms']))
d=r.get('detectors',{})
print('  detectors', d.get('status'), {k:(round(v['fake_prob'],2) if 'fake_prob' in v else 'n/a') for k,v in d.get('detectors',{}).items()}, '| seconds', r['seconds'])
if 'trace' in r: print(r['trace'])
"
