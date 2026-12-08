#!/usr/bin/env python3
import os
import json, re, sys, time, urllib.request, concurrent.futures as cf
BASE=os.environ.get("PROD_BASE", "http://localhost:8000") + "/v1/chat/completions"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the model name comes from the serve, never from this file
MODEL=resolve(BASE)
N=int(sys.argv[1]) if len(sys.argv)>1 else 200
CONC=int(sys.argv[2]) if len(sys.argv)>2 else 8
GSM8K_LOCAL=os.environ.get("GSM8K_LOCAL","")     # a cached copy; raw.githubusercontent is not reachable from every network
def load_gsm8k():
    if GSM8K_LOCAL and os.path.exists(GSM8K_LOCAL):
        data=open(GSM8K_LOCAL).read().splitlines()
    else:
        url="https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        data=urllib.request.urlopen(url,timeout=60).read().decode().splitlines()
        if GSM8K_LOCAL:                            # cache it for the next arm; a failed download is not fatal
            try:
                os.makedirs(os.path.dirname(GSM8K_LOCAL) or ".",exist_ok=True)
                open(GSM8K_LOCAL,"w").write("\n".join(data))
            except OSError:
                pass
    out=[]
    for line in data:
        d=json.loads(line); gt=d["answer"].split("####")[-1].strip().replace(",","")
        out.append((d["question"], gt))
    return out
def last_number(text):
    if not text: return None
    nums=re.findall(r"-?\$?\d[\d,]*\.?\d*", text.replace(",",""))
    if not nums: return None
    return nums[-1].replace("$","").rstrip(".")
# The effort is a per-serve fact, not a constant: this box's Qwen4 serve answers
#   400 Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off.
# so the hardcoded "medium" below made every request fail before it generated anything (measured 2026-12-08:
# 200/200 raised in under a second). Unset now means "do not send one" -- the engine's own default, which is what
# production runs -- and GSM8K_EFFORT overrides it for an arm that has to be pinned.
EFFORT=os.environ.get("GSM8K_EFFORT","")
def ask(q):
    kw={"enable_thinking":True}
    if EFFORT: kw["reasoning_effort"]=EFFORT
    body={"model":MODEL,"messages":[{"role":"user","content":q+"\nGive the final numeric answer."}],
          "max_tokens":4096,"temperature":0.0,"chat_template_kwargs":kw}
    req=urllib.request.Request(BASE,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    r=json.loads(urllib.request.urlopen(req,timeout=300).read())
    m=r["choices"][0]["message"]; c=m.get("content") or ""; rz=m.get("reasoning") or ""
    fin=r["choices"][0].get("finish_reason")
    return last_number(c) or last_number(rz), fin
def norm(x):
    try: return float(x)
    except: return None
data=load_gsm8k()[:N]
print(f"GSM8K: {len(data)} questions, conc={CONC}, thinking=on", flush=True)
correct=0; done=0; truncated=0; t0=time.time()
# A gate that reports 0% when the tooling was broken is worse than no gate: it reads as a quality verdict. Every
# request that raised is counted and its first cause printed, and a run where most of them raised exits nonzero so
# nothing downstream can mistake it for a measurement.
errors=[]
def work(item):
    q,gt=item
    try:
        pred,fin=ask(q); ok = norm(pred) is not None and norm(gt) is not None and abs(norm(pred)-norm(gt))<1e-4
        return ok, fin=="length", None
    except Exception as e:
        return False, False, f"{type(e).__name__}: {e}"
with cf.ThreadPoolExecutor(max_workers=CONC) as ex:
    for ok,trunc,err in ex.map(work, data):
        done+=1; correct+=ok; truncated+=trunc
        if err: errors.append(err)
        if done%20==0: print(f"  {done}/{len(data)}  acc={100*correct/done:.1f}%  (trunc {truncated}, errors {len(errors)})", flush=True)
dt=time.time()-t0
print(f"\nGSM8K accuracy: {correct}/{len(data)} = {100*correct/len(data):.2f}%  | truncated(length) {truncated}"
      f" | requests that raised {len(errors)}/{len(data)} | {dt/60:.1f} min", flush=True)
if errors:
    print(f"FIRST ERROR: {errors[0]}", flush=True)
    if len(errors) > len(data)//2:
        print("REFUSING to report this as an accuracy number: most requests never reached the model.", flush=True)
        sys.exit(4)
