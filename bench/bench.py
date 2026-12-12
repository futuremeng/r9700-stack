#!/usr/bin/env python3
import os, sys, time, json, urllib.request, threading, statistics
# R9K_URL, the same knob bench/mm_ocr_ab.py reads, so "which serve" has one name in this tree. It was hardcoded to
# the door, and the door is not the arm: bench/lora_window.sh boots its arm on :8182 while production's engine sits
# stopped on :8180, so a probe32 run by that window measured the door fronting a stopped engine. The default is the
# door, as before, so nothing that reads it unchanged moves.
BASE=os.environ.get("R9K_URL", "http://localhost:8080").rstrip("/") + "/v1/chat/completions"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the model name comes from the serve, never from this file
MODEL=resolve(BASE)
def call(prompt, max_tokens, no_think=False):
    body={"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0.0,"stream":False}
    if no_think: body["chat_template_kwargs"]={"enable_thinking":False}
    data=json.dumps(body).encode()
    t0=time.time()
    req=urllib.request.Request(BASE,data=data,headers={"Content-Type":"application/json"})
    r=json.loads(urllib.request.urlopen(req,timeout=300).read())
    dt=time.time()-t0
    u=r["usage"]; return u["completion_tokens"], u["prompt_tokens"], dt
def single_decode(n=3):
    xs=[]
    for _ in range(n):
        ct,pt,dt=call("Write a detailed 300-word essay about the history of computing.",300,no_think=True)
        xs.append(ct/dt)
    return statistics.mean(xs)
def aggregate(conc=8, max_tokens=200):
    # the aggregate number alone hides what a client sees: with 32 streams in flight the box can read 1,500 tok/s
    # while every one of those streams runs at 45. Report both: total completion tokens over the wave's wall time,
    # and each request's own tokens over its own latency (queueing and TTFT included).
    res=[]; lock=threading.Lock()
    def worker(i):
        ct,pt,dt=call(f"Explain concept number {i}: describe tensor parallelism in depth.",max_tokens,no_think=True)
        with lock: res.append((ct,dt))
    t0=time.time(); ts=[threading.Thread(target=worker,args=(i,)) for i in range(conc)]
    [t.start() for t in ts]; [t.join() for t in ts]; wall=time.time()-t0
    total_tok=sum(c for c,_ in res)
    return total_tok/wall, len(res), sorted(ct/dt for ct,dt in res)
def _per_stream(xs):
    if not xs: return "n/a"
    med=statistics.median(xs)
    return f"{med:.1f} tok/s a stream [{xs[0]:.1f}..{xs[-1]:.1f}]"
def prefill(ctx_words):
    prompt=("data "*ctx_words).strip()+"\nSummarize the above in 3 words."
    ct,pt,dt=call(prompt,8,no_think=True)
    return pt/dt, pt
if __name__=="__main__":
    tag=sys.argv[1] if len(sys.argv)>1 else "run"
    print(f"[{tag}] warming up..."); call("hi",5,no_think=True)
    sd=single_decode(); print(f"[{tag}] single-stream decode: {sd:.1f} tok/s")
    for c in (4,8,16):
        agg,n,stream=aggregate(c); print(f"[{tag}] aggregate @{c} concurrent: {agg:.1f} tok/s, {_per_stream(stream)} ({n} ok)")
    for w in (500,2000,8000):
        pf,pt=prefill(w); print(f"[{tag}] prefill ~{pt} tok: {pf:.0f} tok/s")
