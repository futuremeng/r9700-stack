#!/bin/bash
# bench/asr-profile-compare.sh -- the two ASR profiles of serve/percept.sh measured against the same audio and
# the same known text, so "the zh accuracy profile is worth its wake cost" is a number and not a taste.
#
# Two modes, because they answer different questions:
#   default        -- three sentences the box synthesizes with its own TTS. The reference text is known exactly,
#                     which is what makes character accuracy computable; the honest limit is that a synthesized
#                     voice is cleaner than a room, so this ranks the profiles on clean read speech only.
#   MANIFEST=<tsv> -- a real corpus. Columns: <wav>\t<reference>\t<label>\t<seconds>; tools/speech-sample.py
#                     builds one from a parquet-sharded dataset (KeSpeech here: real mobile-app recordings with
#                     accent/dialect labels). This is the only mode that can test the dialect/noise claim.
#
#   bash bench/asr-profile-compare.sh
#   CLIPS=8 bash bench/asr-profile-compare.sh
#   MANIFEST=~/models/percept/corpus/kespeech/manifest.tsv bash bench/asr-profile-compare.sh
#   PROFILES="sensevoice firered aed" bash bench/asr-profile-compare.sh    # once the AED row is fetched
cd /home/jiulu/r9700-stack || exit 1
TMP=$(mktemp -d /tmp/asr-compare.XXXXXX)
# JOURNAL outlives the temp dir when the caller asks for it: per-run provenance (which engine answered, which
# escalated, what the recognizer's own tag was) is the part you want *after* the comparison, and $TMP is deleted
# by the trap.
JR=${JOURNAL:-$TMP/journal.jsonl}; trap 'rm -rf "$TMP"' EXIT
PYTHON=${PYTHON:-python3}
OUT=${COMPARE_OUT:-$HOME/logs/asr-profile-compare.txt}; : > "$OUT"
PROFILES=${PROFILES:-"sensevoice firered"}
MANIFEST=${MANIFEST:-}

# A long bench invokes the launcher once per utterance, and bash reads a script when it execs it: editing
# serve/percept.sh mid-run once produced "syntax error near unexpected token `;;'" from a half-written file and
# silently cost one slice of a comparison. Record the launcher's mtime at both ends and say so if it moved.
LAUNCHER=$PWD/serve/percept.sh
MT0=$(stat -c%Y "$LAUNCHER" 2>/dev/null || echo 0)

# The synthesized sentences contain the things that separate Chinese ASR systems: numbers, a date, homophones,
# and a long clause chain.
TEXTS=(
  "语音识别、说话人分离和强制对齐，这三个任务合起来才是一份可搜索的会议记录。"
  "会议在二零二六年十二月一号上午九点开始，第一项议程是讨论显存预算与卸载窗口的取舍。"
  "四张卡的可用余量都不到三个吉字节，所以任何想常驻的东西都必须先回答它每秒付出多少带宽。"
)
N=0
if [ -n "$MANIFEST" ]; then
  [ -f "$MANIFEST" ] || { echo "MANIFEST not readable: $MANIFEST" >&2; exit 1; }
  while IFS=$'\t' read -r wav ref label sec; do
    [ -n "$wav" ] || continue
    N=$(( N + 1 ))
    cp "$wav" "$TMP/clip$N.wav"
    printf '%s\t%s\t%s\t%s\n' "$wav" "$ref" "${label:-}" "${sec:-0}" >> "$TMP/refs.tsv"
  done < "$MANIFEST"
  echo "mode: real corpus, $N utterances from $MANIFEST" >> "$OUT"
else
  n=${CLIPS:-${#TEXTS[@]}}
  for i in $(seq 1 "$n"); do
    text=${TEXTS[$((i - 1))]}
    TASK=tts TEXT="$text" OUT=$TMP/clip$i.wav LOG=$TMP/tts.log JOURNAL="$JR" bash serve/percept.sh >>"$OUT" 2>&1
    # 16 kHz straight from the TTS step: re-encode once, so both profiles read the same bytes at the rate they want
    $PYTHON - "$TMP/clip$i.wav" "$TMP/clip$i.16k.wav" <<'PY'
import sys, wave, array
w = wave.open(sys.argv[1]); n, r = w.getnframes(), w.getframerate()
a = array.array("h"); a.frombytes(w.readframes(n)); w.close()
step = r / 16000.0
out = array.array("h", (a[min(len(a) - 1, int(k * step))] for k in range(int(len(a) / step))))
o = wave.open(sys.argv[2], "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(out.tobytes()); o.close()
PY
    printf '%s\t%s\t\t0\n' "$TMP/clip$i.16k.wav" "$text" >> "$TMP/refs.tsv"
  done
  N=$n
  echo "mode: synthesized (exact reference text, cleaner than a room), $N clips" >> "$OUT"
fi

for prof in $PROFILES; do
  echo "=== ASR_ENGINE=$prof" >> "$OUT"
  i=0
  while IFS=$'\t' read -r wav ref label sec; do
    i=$(( i + 1 ))
    # OUT_TXT per profile: two profiles transcribing the same clip would otherwise overwrite each other's
    # artifact, and the comparison would score the same file twice.
    ASR_ENGINE=$prof TASK=asr PUNCT=0 INPUT="$wav" OUT_TXT=$TMP/$prof-clip$i.asr.txt \
      LOG=$TMP/asr-$prof.log JOURNAL="$JR" bash serve/percept.sh >>"$OUT" 2>&1
  done < "$TMP/refs.tsv"
done

MT1=$(stat -c%Y "$LAUNCHER" 2>/dev/null || echo 0)
if [ "$MT0" != "$MT1" ]; then
  echo "WARNING: $LAUNCHER changed during this run (mtime $MT0 -> $MT1): some utterances ran the old launcher and"        "some the new one, and a slice may have died on a half-written file. Re-run before quoting the numbers." >> "$OUT"
fi
"$PYTHON" bench/asr-score.py "$TMP" "$OUT" "$PROFILES"
echo "--- $OUT"
grep -E "%|by label|^  " "$OUT" | tail -30
