#!/bin/zsh
# Two private notaries on 127.0.0.1:8781 and 8782 for tests. Only the pids recorded here are ever stopped.
set -eu
run=${0:a:h:h}/out/notaries
bin=${NOTARY_BIN:-$run/alethes-notary}
start() {
  mkdir -p $run
  local built=${run:h:h}/../../notary/target/release/alethes-notary
  # a new file, since macOS stops a program whose file is written over
  [[ -z ${NOTARY_BIN:-} && ( ! -e $bin || $built -nt $bin ) ]] && { rm -f $bin; cp $built $bin }
  for i in 1 2; do
    nohup $bin --listen 127.0.0.1:878$i --tick-ms ${TICK_MS:-25} --data-dir $run/$i --peer http://127.0.0.1:878$((3 - i)) ${=EXTRA:---no-beacons} >>$run/$i.log 2>&1 &
    echo $! >$run/$i.pid
  done
}
stop() {
  for i in 1 2; do
    pid=$(cat $run/$i.pid 2>/dev/null || true)
    [[ -n $pid ]] && kill ${SIGNAL:--TERM} $pid 2>/dev/null || true
    # an emptied file cannot name a reused pid later
    : >$run/$i.pid
  done
}
case ${1:-} in
  start) start ;;
  stop) stop ;;
  outage) stop; sleep ${2:-2}; start ;;
  *) echo "usage: notaries.sh start|stop|outage [seconds]"; exit 2 ;;
esac
