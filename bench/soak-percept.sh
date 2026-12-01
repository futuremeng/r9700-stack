#!/bin/bash
# Concurrency soak for the L2 perception tasks, used by the acceptance pair in serve/cpu-sidecars.md
# ("the sidecar group must cost the standing launch +/-1% at saturation"): keep diarize + asr + tts busy
# on their budgeted core ranges (48-63 for diarize, 64-79 for asr/tts) until the marker file is gone.
# Concurrency is per round -- one of each task at a time, which is what a real recording session looks
# like -- so the thread caps (16 pinned cores per task) are not oversubscribed by the harness itself.
cd /home/jiulu/r9700-stack || exit 1
MARK=${SOAK_MARK:-/tmp/soak.run}
JOURNAL=${SOAK_JOURNAL:-/tmp/soak-runs.jsonl}
: > "$JOURNAL"
n=0
while [ -f "$MARK" ]; do
  n=$(( n + 1 ))
  TASK=diarize INPUT=/tmp/conv.wav LOG=$HOME/logs/soak-diar.log JOURNAL=$JOURNAL bash serve/percept.sh >/dev/null 2>&1 &
  p1=$!
  TASK=asr INPUT=/tmp/conv.wav LOG=$HOME/logs/soak-asr.log JOURNAL=$JOURNAL bash serve/percept.sh >/dev/null 2>&1 &
  p2=$!
  TASK=tts TEXT="语音识别、说话人分离和强制对齐，这三个任务合起来才是一份可搜索的会议记录。这一句长一些，好让合成的 wall time 不至于短到测不出线程设置。" \
    OUT=/tmp/soak-tts.wav LOG=$HOME/logs/soak-tts.log JOURNAL=$JOURNAL bash serve/percept.sh >/dev/null 2>&1 &
  p3=$!
  wait $p1 $p2 $p3
done
echo "soak done: $n rounds x (diarize + asr + tts)"
