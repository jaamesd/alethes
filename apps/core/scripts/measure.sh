#!/bin/zsh
# measure.sh NAME [run options]: one 20 s run against the private notaries, checked by both verifiers.
cd ${0:a:h:h}
out=out/$1; shift
notaries=(--notary http://127.0.0.1:8781 --notary http://127.0.0.1:8782)
client=.build/release/alethes-fast-client
echo "=== $out $*   load $(sysctl -n vm.loadavg)"
$client run $notaries --out $out --seconds 20 "$@" || exit 1
$client windows $out
out/alethes verify $out $notaries --min-notaries 2 --json >$out/rust.json
python3 scripts/windows.py <$out/rust.json
$client verify $out $notaries --min-notaries 2 --json >$out/swift.json
python3 scripts/same_report.py $out/rust.json $out/swift.json
$client inspect $out
