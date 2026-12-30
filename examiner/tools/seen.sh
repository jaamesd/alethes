#!/bin/zsh
# seen.sh HOST FOLDER name=SCENEFOLDER ...    seen.py on HOST, drawn by this Mac's Chrome without a window, in a profile of its own
host=$1; shift; port=${SEEN_PORT:-8799}; at=$(mktemp -d); names=(); for a in ${@:2}; do names+=${a%%=*}; done
ssh -L 127.0.0.1:$port:127.0.0.1:$port $host "cd ${SEEN_AT:-alethes/examiner}/${SEEN_CODE:-.} && SEEN_PORT=$port SEEN_WAIT=${SEEN_WAIT:-240} SEEN_REPORT=${SEEN_REPORT:-} .venv/bin/python -u tools/seen.py $*" &
run=$!; pids=()
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:$port/list && break; sleep 0.5; done
for n in $names; do
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --user-data-dir=$at/$n --no-first-run --no-default-browser-check --use-angle=metal --enable-gpu --window-size=400,700 --force-device-scale-factor=1 --disable-background-timer-throttling --disable-renderer-backgrounding "http://127.0.0.1:$port/?only=$n" > $at/$n.log 2>&1 & pids+=$!
done
wait $run; kill $pids 2>/dev/null; sleep 1; rm -r $at
