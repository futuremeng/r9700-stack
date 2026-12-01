#!/bin/bash
# bench/meeting-e2e.sh -- the perception layer run as one pipeline on a real meeting, and judged on the thing
# it is for: can someone find the sentence they remember, with the timestamp and the voice.
#
# Nothing here reimplements the layer: diarization and recognition both go through serve/percept.sh, so the
# segmentation the ASR sees is the one the diarizer chose and the VAD policy is the launcher's current one.
# The probes come from the corpus's own annotation, never from the transcript being scored.
#
#   bash bench/meeting-e2e.sh [meeting.wav] [TextGrid] [rttm]
#   PROFILES="sensevoice aed" bash bench/meeting-e2e.sh
cd /home/jiulu/r9700-stack || exit 1
BASE=$HOME/models/percept/corpus/aishell4/M_R003S05C01
MEET=${1:-$BASE/meeting.16k.wav}
GRID=${2:-$HOME/dl/M_R003S05C01.TextGrid}
RTTM=${3:-$HOME/dl/M_R003S05C01.rttm}
PYTHON=${PYTHON:-python3}
# aed, not sensevoice: the scenario recommendation is measured (serve/lib/asr-auto.py --recommend) and a meeting
# is precisely the far-field/accented case where the light profile loses 7-25 points per accent group and answers
# nothing for some slices. Cost stated: 4.3x the CPU (1542 s against 355 s for a 39-minute meeting).
PROFILES=${PROFILES:-aed}
DIAR_EXTRA=${DIAR_EXTRA:-"--clustering.cluster-threshold=0.9"}
MIN_SEG=${MIN_SEG:-1.0}
PROBES=${PROBES:-40}
OUT=${E2E_OUT:-$HOME/logs/meeting-e2e.txt}
WORK=$(mktemp -d /tmp/e2e.XXXXXX); trap 'rm -rf "$WORK"' EXIT
[ -f "$MEET" ] && [ -f "$GRID" ] || { echo "need the meeting wav and its TextGrid (tools/meeting-corpus.py)" >&2; exit 1; }
: > "$OUT"

if [ -n "${DIAR:-}" ] && [ -f "$DIAR" ]; then
  cp "$DIAR" "$WORK/diar.txt"
  DIAR_WALL=0
  echo "=== 1. diarize: reusing $DIAR ($(wc -l < "$WORK/diar.txt") segments) | tee -a $OUT" | tee -a "$OUT"
else
  echo "=== 1. diarize ($DIAR_EXTRA)" | tee -a "$OUT"
  t0=$(date +%s)
  DIAR_EXTRA="$DIAR_EXTRA" TASK=diarize INPUT="$MEET" OUT_TXT="$WORK/diar.txt" \
    LOG=$HOME/logs/e2e-diarize.log bash serve/percept.sh 2>&1 | tail -1 | tee -a "$OUT"
  DIAR_WALL=$(( $(date +%s) - t0 ))
  [ -s "$WORK/diar.txt" ] || { echo "diarization produced nothing; stopping" | tee -a "$OUT"; exit 1; }
fi

echo "=== 2. probes from the corpus's own annotation" | tee -a "$OUT"
$PYTHON - "$GRID" "$WORK/probes.tsv" "$PROBES" <<'PY'
# with `python3 - a b c`, argv[0] is "-", so the three arguments are argv[1], argv[2], argv[3]
import importlib.util
import pathlib
import re
import sys
spec = importlib.util.spec_from_file_location("mc", "tools/meeting-corpus.py")
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)
tiers = mc.parse_textgrid(sys.argv[1])
out = []
for tier, segs in tiers:
    for (a, b, text) in segs:
        clean = re.sub(r"\s+", "", text)
        if 6 <= len(clean) <= 40:
            out.append((clean, a, b, tier))          # probe, start, end, reference speaker
out.sort(key=lambda r: r[1])
step = max(1, len(out) // int(sys.argv[3]))
picked = out[::step][:int(sys.argv[3])]
pathlib.Path(sys.argv[2]).write_text("\n".join("%s\t%.2f\t%.2f\t%s" % r for r in picked) + "\n", encoding="utf-8")
print("probes: %d taken from %d reference sentences (%.0f s apart on average)"
      % (len(picked), len(out), (picked[-1][1] - picked[0][1]) / max(1, len(picked) - 1)))
PY

[ -s "$WORK/probes.tsv" ] || { echo "no probes could be built from $GRID; the retrieval step would be meaningless" | tee -a "$OUT"; exit 1; }
wc -l < "$WORK/probes.tsv" | xargs -I{} echo "probes: {}" | tee -a "$OUT"

for prof in $PROFILES; do
  echo "=== 3. record with ASR_ENGINE=$prof" | tee -a "$OUT"
  $PYTHON tools/meeting-record.py --wav "$MEET" --diar "$WORK/diar.txt" --asr-engine "$prof" \
      --min-segment "$MIN_SEG" --out-prefix "$WORK/record-$prof" 2>&1 | tail -3 | tee -a "$OUT"
  echo "=== 4. can someone find the sentence they remember? ($prof)" | tee -a "$OUT"
  $PYTHON bench/retrieval-score.py "$WORK/record-$prof.record.jsonl" "$WORK/probes.tsv" --tol "${TOL:-5}" \
      --examples "${EXAMPLES:-3}" 2>>"$OUT" | tee -a "$OUT"
done

echo "=== 5. what it cost" | tee -a "$OUT"
echo "diarize: $DIAR_WALL s for a $(python3 -c "import wave;w=wave.open('$MEET');print('%.1f'%(w.getnframes()/w.getframerate()))") s meeting"
awk '/^asr: /{print}' "$OUT"
echo "record + retrieval: $OUT"
# the artifacts outlive the temp dir on purpose: a number without the record that produced it cannot be checked
cp "$WORK/diar.txt" "$HOME/logs/meeting-e2e-diar.txt" 2>/dev/null
cp "$WORK/probes.tsv" "$HOME/logs/meeting-e2e-probes.tsv" 2>/dev/null
for prof in $PROFILES; do cp "$WORK/record-$prof.record.jsonl" "$WORK/record-$prof.record.txt" \
  "$HOME/logs/" 2>/dev/null; done
echo "kept in ~/logs: meeting-e2e-diar.txt, meeting-e2e-probes.tsv, meeting-e2e-record-<profile>.{txt,jsonl}"
