#!/bin/bash
# Profile each stage. hpcprof (call-path correlation) is killed once the
# memory_liveness data is flushed -- we only need the allocation trace, and
# hpcprof takes far longer than the run itself on a Python process.
for s in s1_context s2_model s3_input s4_forward s5_backward s6_optim; do
  rm -rf out_$s && mkdir -p out_$s && cd out_$s
  ( gvprof -v -e memory_liveness python3 ../$s.py > gvprof.log 2>&1 ) &
  GV=$!
  for i in $(seq 1 90); do
    f=gvprof-measurements/memory_liveness/memory_liveness.txt
    [ -s "$f" ] && sleep 3 && break
    kill -0 $GV 2>/dev/null || break
    sleep 2
  done
  pkill -x "hpcprof-bin" 2>/dev/null
  wait $GV 2>/dev/null
  cd ..
  echo "  $s done"
done
