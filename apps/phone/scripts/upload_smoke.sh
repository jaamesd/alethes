#!/bin/zsh
# The app's upload manager against the stand-in examiner: one tar, a tar that hangs, an examiner
# without the tar route, an examiner that comes up late, and one that refuses.
#   upload_smoke.sh BUNDLE_DIR
set -u
cd "$(dirname "$0")/.."
BIN=AlethesKit/.build/release/alethes-ui-smoke
DIR=$1
PORT=18790
DATA=out/test/examiner
FAILED=0
run() {
    local title=$1 late=$2 stub=$3
    shift 3
    echo "-- $title"
    rm -rf $DATA && mkdir -p $DATA
    if [ "$late" = 0 ]; then
        python3 scripts/stub_validator.py $PORT $DATA ${=stub} 2>/dev/null &
        local pid=$!
        sleep 0.6
        $BIN upload $DIR --validator http://127.0.0.1:$PORT "$@" || FAILED=1
    else
        (sleep $late; exec python3 scripts/stub_validator.py $PORT $DATA ${=stub} 2>/dev/null) &
        local pid=$!
        $BIN upload $DIR --validator http://127.0.0.1:$PORT "$@" || FAILED=1
    fi
    kill $pid 2>/dev/null
    pkill -f "stub_validator.py $PORT" 2>/dev/null
    wait 2>/dev/null
}
PART=$(ls $DIR/parts | grep '^seg_' | sed -n 4p)
run "one tar" 0 "" --expect tar
# a small tar is in the socket buffers at once, and one sent in full is given minutes to be unpacked
if [ $(du -sk $DIR/parts | cut -f1) -gt 2048 ]; then
    run "a tar that hangs half way" 0 "--stall bundle.tar" --expect tar --expect-stall bundle.tar --stall-seconds 3
else
    echo "-- a tar that hangs half way: skipped, this recording is too small to hang part way"
fi
run "an examiner without the tar route, one part hanging" 0 "--no-tar --stall $PART" --expect files --expect-stall $PART --stall-seconds 3
run "an examiner that comes up 5 s late" 5 "" --expect tar --expect-retries
run "an examiner that refuses the recording" 0 "--refuse 422" --expect refused
rm -rf $DATA out/test/tar
[ $FAILED = 0 ] && echo "UPLOADS OK" || echo "UPLOADS FAILED"
exit $FAILED
