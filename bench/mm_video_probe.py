"""bench/mm_video_probe.py -- does the video path work on this launch, and what does a video cost?

The video frames are GENERATED (cv2-drawn text), not fixtures: each frame carries a code the model must read
out of the pixels, so "tokens were produced" is separated from "the model saw the video". Server-side decoding
needs no ffmpeg/decord -- vLLM's opencv video backend uses the cv2 that is already in the venv.

  python3 bench/mm_video_probe.py                     # against http://127.0.0.1:8080
  BASE=http://other:8180 FRAMES=16 python3 bench/mm_video_probe.py
"""
import base64
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8080")
FRAMES = int(os.environ.get("FRAMES", "8"))
CODE = os.environ.get("CODE", "VIDEO-7391")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the name comes from the SERVE, and resolve() fails loudly: an
                                          # unreachable serve or an empty /v1/models is a SystemExit carrying
                                          # the reason. The `try/except Exception` that sat here fell back to a name
                                          # remembered in this file -- a probe that reached no model, reported as a
                                          # measurement.
SERVED = resolve(BASE)


def make_mp4(path, n_frames=8, code=CODE, w=640, h=360):
    import cv2
    import numpy as np
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w, h))
    assert vw.isOpened(), "cv2 VideoWriter could not open mp4v"
    for i in range(n_frames):
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        cv2.putText(img, code, (60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4)
        cv2.putText(img, f"frame {i+1}/{n_frames}", (60, h // 2 + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 80), 2)
        vw.write(img)
    vw.release()
    return path


def ask(payload, timeout=300):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.load(r)
    return j, time.time() - t0


def main():
    mp4 = make_mp4("/tmp/mm_video_probe.mp4")
    size = os.path.getsize(mp4)
    b64 = base64.b64encode(open(mp4, "rb").read()).decode()
    print(f"synthesized {FRAMES}-frame mp4 ({size} bytes), code={CODE}")

    # text-only control: the video's cost is a difference, not a guess
    ctl_payload = {"model": SERVED, "max_tokens": 8,
                   "messages": [{"role": "user", "content": "Describe this video."}]}
    try:
        ctl, _ = ask(ctl_payload)
        ctl_pt = ctl.get("usage", {}).get("prompt_tokens")
    except Exception as e:
        ctl_pt = None
        print(f"control failed: {e}")

    payload = {"model": SERVED, "max_tokens": 200, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What code is printed in this video? Answer with the code only."},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64}},
    ]}]}
    t0 = time.time()
    try:
        j, dt = ask(payload)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:300]}")
        return 1
    txt = (j["choices"][0]["message"].get("content") or "")
    usage = j.get("usage", {})
    pt = usage.get("prompt_tokens")
    print(f"answer: {txt.strip()[:120]!r}")
    print(f"prompt_tokens={pt} (control={ctl_pt}" +
          (f", video cost=+{pt - ctl_pt})" if pt and ctl_pt else ")"))
    print(f"wall={dt:.2f}s  finish={j['choices'][0].get('finish_reason')}")
    ok = CODE.lower() in txt.lower().replace(" ", "")
    print("COMPREHENSION:", "PASS" if ok else "FAIL -- tokens arrived but the code was not read")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
