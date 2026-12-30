#!/bin/zsh
# Sends a recording's folder to the examiner and prints the verdict.
# usage: upload.sh <bundle dir>
set -e
export PYTHONPATH=.
cd "$(dirname "$0")/.."
OUT=${1:?bundle dir}
PY=${ALETHES_PY:-$PWD/.venv/bin/python}
VALIDATOR=${ALETHES_VALIDATOR:-http://127.0.0.1:8788}
SID=$($PY -c "
import json, sys, fast
m = json.load(open(sys.argv[1] + '/manifest.json'))
print(next(fast.block_id(b['block']) for b in m['blocks'] if b['block']['kind'] == 'open') if fast.is_fast(m) else m['commits'][0]['body']['session'])" $OUT)
curl -sf -X PUT --data-binary @$OUT/manifest.json $VALIDATOR/v1/bundle/$SID/manifest.json >/dev/null
[[ -f $OUT/capture.json ]] && curl -sf -X PUT --data-binary @$OUT/capture.json $VALIDATOR/v1/bundle/$SID/capture.json >/dev/null
for f in $OUT/parts/*; do
  curl -sf -X PUT --data-binary @$f $VALIDATOR/v1/bundle/$SID/parts/${f:t} >/dev/null
done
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
print('$SID'[:8], 'protocol', r.get('protocol'), 'VERDICT', r['verdict'], '|', '; '.join(r['reasons']) or 'no objections', '| notes:', '; '.join(r.get('notes', [])) or 'none')
print('  structural failed', [k['name'] + ': ' + k['detail'][:160] for k in r.get('structural', {}).get('checks', []) if not k['ok']])
print('  timing ', json.dumps(r.get('timing')))
for s in c.get('signals', []): print('  ', s['name'], '|', s['result'], '|', s['strength'], '|', s['detail'])
print('  frames', c.get('frames'), 'situation', c.get('situation'), c.get('time_share'))
p = c.get('pattern', {})
((p.get('led') or {}).get('spot') or {}).pop('series', None)
for k in ('qr', 'colour', 'colour2', 'tint', 'led'):
    if k in p: print('  ', k, json.dumps(p[k]))
print('   motion', json.dumps(c.get('motion')))
print('   rigid ', json.dumps(c.get('rigid')))
if 'frame_bounds' in r: print('  frame bounds, ms per notary', json.dumps(r['frame_bounds']['window_ms']))
print('  seconds', r.get('seconds'))
if 'trace' in r: print(r['trace'])
"
