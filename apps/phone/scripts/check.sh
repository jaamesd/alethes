#!/bin/zsh
# Runs every check that needs no phone: both packages' tests, patterns, a recording with two made-up cameras
# against two private notaries, the reference verifier on it, and sending it to a stand-in examiner.
set -e
cd "$(dirname "$0")/.."
CORE=../core; REF=../../notary/target/release/alethes; SMOKE=AlethesKit/.build/release/alethes-ui-smoke
[[ -x $REF ]] || { echo "build the notary first: cd notary && cargo build --release"; exit 1; }
N=(--notary http://127.0.0.1:8781 --notary http://127.0.0.1:8782)
mkdir -p out/test; BAD=()
# step NAME PATTERN COMMAND...: shows the lines matching PATTERN and notes a failing exit
step() {
    local name=$1 pat=$2; shift 2; echo "== $name"
    "$@" > out/test/$name.log 2>&1 || BAD+=($name)
    grep -E $pat out/test/$name.log | cut -c1-200 || true
}
step core-tests "✔ Test run|✘" swift test --package-path $CORE
step app-tests "✔ Test run|✘" swift test --package-path AlethesKit
# optimised, like the app: otherwise the made-up sound holds up the stand-in screen and the patterns fall behind
step smoke-build "error:" swift build -c release --package-path AlethesKit --product alethes-ui-smoke
step pattern "FAIL|PATTERN|slot every" $SMOKE pattern --out out/test/pattern
trap "$CORE/scripts/notaries.sh stop" EXIT
$CORE/scripts/notaries.sh start; sleep 1
rm -rf out/two-cameras
step record "FAIL|FAST|frames committed|graph:" $SMOKE fast --out out/two-cameras $N
step verify "VERIFIED|REJECTED|FAIL" $REF verify out/two-cameras $N --min-notaries 2
step send "^--|FAIL|first run|UPLOADS" scripts/upload_smoke.sh out/two-cameras
(( ${#BAD} )) && { echo "CHECKS FAILED: $BAD"; exit 1; } || echo "ALL CHECKS PASSED"
