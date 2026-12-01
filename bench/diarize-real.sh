#!/bin/bash
# bench/diarize-real.sh -- diarization scored against a real meeting's RTTM instead of against a hand-made
# sequence of clips.
#
# The point is the ground truth. Until now the only diarization evidence on this box was four clips of four
# different voices concatenated by hand, which a diarizer gets right by construction: the hand-made file has no
# overlap, no cross-talk, no far-field room. AISHELL-4 (see tools/meeting-corpus.py) has an RTTM, so this script
# answers "how much of who-spoke-when does sherpa's diarizer actually recover in a real room", and says which
# part of the miss is overlap (which the layer reports one speaker at a time, so it cannot report) and which is
# the model being wrong.
#
#   bash bench/diarize-real.sh [meeting.wav] [ref.rttm]
cd /home/jiulu/r9700-stack || exit 1
MEET=${1:-$HOME/models/percept/corpus/aishell4/M_R003S05C01/meeting.16k.wav}
RTTM=${2:-$HOME/dl/M_R003S05C01.rttm}
PYTHON=${PYTHON:-python3}
JOURNAL=${JOURNAL:-$PWD/.r9700-state/percept-runs.jsonl}
[ -f "$MEET" ] || { echo "no meeting audio at $MEET -- build it with tools/meeting-corpus.py" >&2; exit 1; }
[ -f "$RTTM" ] || { echo "no RTTM at $RTTM" >&2; exit 1; }

OUT=${DIAR_OUT:-/tmp/meeting.diar.txt}
LOG=${LOG:-$HOME/logs/percept-diarize-meeting.log}
echo "--- diarizing $(du -h "$MEET" | cut -f1) of meeting audio"
TASK=diarize INPUT="$MEET" OUT_TXT="$OUT" LOG="$LOG" bash serve/percept.sh 2>&1 | tail -2

"$PYTHON" bench/diarize-score.py "$OUT" "$RTTM" "$MEET"
