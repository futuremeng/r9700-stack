#!/bin/bash
# bench/asr-profile-compare.sh -- the two ASR profiles of serve/percept.sh measured against the same audio
# and the same known text, so "the zh accuracy profile is worth its wake cost" is a number and not a taste.
#
# Why synthesized audio: the box has no corpus whose reference transcript it knows. TTS gives exact text for
# any clip, which makes character accuracy computable; the honest limit of that is stated in the output line
# (a synthesized voice is cleaner than a meeting room, so this ranks the profiles, it does not rank them
# against a real recording). Audio is 16 kHz mono so neither profile pays the launcher's resample path.
#
#   bash bench/asr-profile-compare.sh            # three clips, both profiles
#   CLIPS=8 bash bench/asr-profile-compare.sh    # more clips
cd /home/jiulu/r9700-stack || exit 1
TMP=$(mktemp -d /tmp/asr-compare.XXXXXX); trap 'rm -rf "$TMP"' EXIT
PYTHON=${PYTHON:-python3}
OUT=${COMPARE_OUT:-$HOME/logs/asr-profile-compare.txt}; : > "$OUT"

# The sentences are deliberately un-punctuated in the source comparison below, and deliberately contain the
# things that separate ASR systems on Chinese: numbers, a date, homophones, and a long clause chain.
TEXTS=(
  "语音识别、说话人分离和强制对齐，这三个任务合起来才是一份可搜索的会议记录。"
  "会议在二零二六年十二月一号上午九点开始，第一项议程是讨论显存预算与卸载窗口的取舍。"
  "四张卡的可用余量都不到三个吉字节，所以任何想常驻的东西都必须先回答它每秒付出多少带宽。"
)
n=${CLIPS:-${#TEXTS[@]}}

for i in $(seq 1 "$n"); do
  text=${TEXTS[$((i - 1))]}
  TASK=tts TEXT="$text" OUT=$TMP/clip$i.wav LOG=$TMP/tts.log JOURNAL=$TMP/journal.jsonl bash serve/percept.sh >>"$OUT" 2>&1
  # 16 kHz straight from the TTS step: re-encode once, so both profiles read the same bytes at the rate they want
  $PYTHON - "$TMP/clip$i.wav" "$TMP/clip$i.16k.wav" <<'PY'
import sys, wave
import array
w = wave.open(sys.argv[1]); n, r = w.getnframes(), w.getframerate()
a = array.array("h"); a.frombytes(w.readframes(n)); w.close()
step = r / 16000.0
out = array.array("h", (a[min(len(a) - 1, int(k * step))] for k in range(int(len(a) / step))))
o = wave.open(sys.argv[2], "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(out.tobytes()); o.close()
PY
done

for prof in sensevoice firered; do
  echo "=== ASR_ENGINE=$prof" >> "$OUT"
  for i in $(seq 1 "$n"); do
    # OUT_TXT per profile: both profiles transcribing the same clip would otherwise overwrite each other's
    # artifact, and the comparison would score the same file twice.
    ASR_ENGINE=$prof TASK=asr PUNCT=0 INPUT=$TMP/clip$i.16k.wav OUT_TXT=$TMP/$prof-clip$i.asr.txt \
      LOG=$TMP/asr-$prof.log JOURNAL=$TMP/journal.jsonl bash serve/percept.sh >>"$OUT" 2>&1
  done
done

$PYTHON - "$TMP" "$OUT" "$n" <<'PY'
import json, re, sys, pathlib
tmp, out, n = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
texts = ["语音识别、说话人分离和强制对齐，这三个任务合起来才是一份可搜索的会议记录。",
         "会议在二零二六年十二月一号上午九点开始，第一项议程是讨论显存预算与卸载窗口的取舍。",
         "四张卡的可用余量都不到三个吉字节，所以任何想常驻的东西都必须先回答它每秒付出多少带宽。"]
norm = lambda t: re.sub(r"[，。、？！：；\s,.!?;:]", "", t or "")
rows = [json.loads(l) for l in (tmp / "journal.jsonl").read_text().splitlines() if l.strip()]
asr = [r for r in rows if r.get("task") == "asr"]
lines = []
for prof, i in ((p, i) for p in ("sensevoice", "firered") for i in range(1, n + 1)):
    r = asr[(0 if prof == "sensevoice" else n) + i - 1]
    art = tmp / ("%s-clip%d.asr.txt" % (prof, i))
    got = " ".join(l.split(": ", 1)[1] if ": " in l else l for l in art.read_text().splitlines()) if art.exists() else ""
    ref, hyp = norm(texts[i - 1]), norm(got)
    # edit distance on characters: CER in the usual sense, and the substitution list is what makes it readable
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for a in range(len(ref) + 1): d[a][0] = a
    for b in range(len(hyp) + 1): d[0][b] = b
    for a in range(1, len(ref) + 1):
        for b in range(1, len(hyp) + 1):
            d[a][b] = min(d[a - 1][b] + 1, d[a][b - 1] + 1, d[a - 1][b - 1] + (ref[a - 1] != hyp[b - 1]))
    cer = 100.0 * d[len(ref)][len(hyp)] / max(1, len(ref))
    lines.append("%-11s clip%d  %5.1f%% CER (%d/%d chars, %d s audio in %.2f s = %.1fx)"
                 % (prof, i, cer, d[len(ref)][len(hyp)], len(ref), r["audio_s"], r["wall_s"], r["rt"]))
print("\n".join(lines), file=open(out, "a", encoding="utf-8"))
print("(comparison ignores punctuation; both profiles ran on the same 16 kHz bytes; TTS-synthesized audio, "
      "which is cleaner than a meeting room)", file=open(out, "a", encoding="utf-8"))
PY
echo "--- $OUT"
grep -E "CER" "$OUT"
