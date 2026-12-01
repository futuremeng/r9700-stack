#!/usr/bin/env python3
"""serve/lib/asr-auto.py -- the one rule behind ASR_ENGINE=auto, in a file so it can be tested.

`auto` runs the light profile first and asks it what it thinks it heard: SenseVoice prints a language tag on every
utterance, and that tag is the only free signal available before paying for the expensive decode. The measured
reason to care (serve/cpu-sidecars.md, real KeSpeech audio): the light profile is fine on standard Mandarin and
falls apart on accented speech, while the accuracy profile recovers most of it -- so a caller who cannot know the
audio in advance wants to escalate exactly when the light profile admits it is out of its depth.

What the rule is NOT allowed to be: a guess about the audio. It reads the tags the recognizer already emitted.
No tags (the VAD path does not print them) means no decision, and the launcher keeps the light result.

  asr-auto.py "<|yue|>,<|en|>"   -> aed
  asr-auto.py "<|zh|>"           -> (empty, keep sensevoice)
"""
import sys

# zh/en are what the light profile is calibrated for. Everything else in SenseVoice's own vocabulary -- a
# Cantonese tag, an out-of-domain or accent marker it emits by itself -- is the model saying "this is not the
# case I was measured on". ja/ko are deliberately NOT escalated: the light profile is a genuine multilingual
# model on those and the accuracy profile is zh/en only, so escalating would trade a known weakness for one
# this file has no measurement for.
STANDARD = {"zh", "en", "ja", "ko"}


def decide(tags):
    """tags: the comma-joined set the recognizer emitted for this input. Returns the engine to re-run with, or ""."""
    tags = [t.strip().strip("<|>") for t in (tags or "").split(",") if t.strip().strip("<|>")]
    if not tags:
        return ""
    return "aed" if any(t not in STANDARD for t in tags) else ""


# The scenario recommendation, in one place, because three surfaces (STATUS, the Monitor page, the docs) all
# need to say the same measured thing and a copy-paste of a sentence is how they drift into three claims.
#
# `auto` is NOT in the recommendation, because it was measured and it does not work here. The rule needs the light
# profile's own language tag to be informative, and on this runtime it is not: 80/80 real KeSpeech utterances
# (nine accent groups, including clean read Mandarin) and 2/2 clean synthetic Mandarin clips all came back tagged
# `yue`. The escalation therefore fires on everything -- measured cost 434.7 s against aed's 347.9 s and
# sensevoice's 81.0 s for the same 432.3 s of audio, with aed's accuracy (7.4 % CER) and nothing else learned.
# The mechanism stays (it is where a signal that does work would plug in, and the printed note is a useful
# diagnostic that the audio is not the clean case); the claim that it saves anything does not.
RECOMMEND_SHORT = "场景建议：干净/近场 sensevoice（默认） · 会议/方言/远场 aed · 音频未知就按场景显式选档（auto 已实测退化）"
RECOMMEND_LONG = ("场景建议（真实音频实测）：干净/近场用 sensevoice（默认，KeSpeech 80 条 15.1 % CER，5.3× 实时）；"
                  "会议/方言/远场用 aed（7.4 % CER，口音组最高 26.6 % vs 34.4 %，39 分钟会议检索到达 80.0 % vs 77.5 %、"
                  "说话人正确 90.6 % vs 83.9 %，代价 4.3× CPU）。"
                  "auto 不要当默认：本机 SenseVoice-int8 对 80/80 真实语音（含标准普通话）和 2/2 干净合成语音都报 yue，"
                  "于是它每次都升级——实测 434.7 s，比全程 aed 的 347.9 s 更贵，精度一样")


# The two flags a real meeting needs, in the same one place: forgetting either is silent (0.5 answers 70
# clusters for 6 speakers; the light profile answers nothing at all for part of the slices), so both STATUS and
# the Monitor page print them rather than leaving them in a file nobody opens at 2 a.m.
# The VALUES first, as data, because the same two flags get spelled in three languages now: the Chinese sentence
# below (STATUS, :8094), and the Latin command blocks on the About page (serve/lib/percept-usage.py -- the web
# assets ship a Latin font subset, so they cannot print the sentence). One pair of constants, two renderings;
# a copied flag in two files is a flag that changes in one of them.
MEETING_DIAR_EXTRA = "--clustering.cluster-threshold=0.9"
MEETING_ASR_ENGINE = "aed"

RECIPE_MEETING = (f"会议实测配方: DIAR_EXTRA={MEETING_DIAR_EXTRA} + ASR_ENGINE={MEETING_ASR_ENGINE} "
                  "+ tools/meeting-record.py（默认按段内静音把长段切到 20 s 以内）")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--recommend":
        print(RECOMMEND_LONG if "--long" in a else RECOMMEND_SHORT)
    elif a and a[0] == "--recipe":
        print(RECIPE_MEETING)
    else:
        print(decide(a[0] if a else ""))
