#!/bin/bash
# The native path: stock vLLM wheels in a venv + the r9700_vllm plugin, no container and no root. One launcher, the
# family read off the pack (its .r9700-*.json sidecar, then its config) -- today it brings up Qwen4-35B-A3B at 256k
# with graphs, and it also serves the Qwen3.8-Flash-Next and NemotronH packs it was measured on.
# Same knobs as serve/serve.sh, but vllm runs straight out of a venv instead of the pinned ROCm 10 image, because
# this box has no docker and no root (serve.sh's `sudo docker run` is not available).
#   VENV=~/venv-r9700  GPUS=0,1,2,3 TP=4 DP=1 OFFLOAD_GB=0 NSEQ=16 bash serve/native.sh
# The machine-local file BEFORE any default in this script: `: ${NAME:=}` lines below honour what is
# already in the environment, so a `${MODEL:-...}` frozen above the sourcing would outrank the file that
# exists to state box facts (and outrank an operator typing MODEL=... too). Same order setup.py reads the
# launchers in: environment -> file -> the script's own default. serve/lib/localenv.sh.
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/localenv.sh"
# The port map (serve/lib/ports.sh): ENGINE here, MONITOR for the page. No literals in this file for either,
# so a launch cannot take the socket the front door was declared on -- the collision check below is what
# catches it BEFORE four cards start loading, which is the expensive version of the same mistake.
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/ports.sh"
: "${PORT:=$(r9k_port ENGINE)}"
r9k_port_check DOOR ENGINE MONITOR >/dev/null || r9k_port_refuse "serve/native.sh"

MODEL=${MODEL:-$HOME/models/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ}

# Which checkpoint this is decides several defaults further down, and the differences are not cosmetic. The
# Nemotron-H omni arch routes its MoE through grouped top-k with a score-correction bias (vLLM's `grouped_topk`,
# measured 42-51 us a layer here -- nearly batch-independent, the 512-expert scan dominates), activates it with relu^2
# and no gate, names its reasoning parser `nemotron_v3` (`none` and `qwen3` both fail at boot), needs the checkpoint's
# own remote code, and its processor refuses Qwen's `size` kwarg (`NanoNemotronVLProcessor.__init__() got an
# unexpected keyword argument 'size'`). Detecting the family here is what keeps a bare launch honest instead of
# inheriting whatever a hand-typed command happened to carry. The numbers below are this box's, from
# notes/nemotron-super-vl.md; the Flash-Next fallbacks stay where they already are, because those are the measured
# Qwen values. A third family should be measured before its numbers become this file's.
FAM=flashnext
grep -qm1 NemotronH_Omni_Reasoning_V3 "$MODEL/config.json" 2>/dev/null && FAM=nemotronh
# A composed Qwen4-35B-A3B dir (tools/qwen4moe-shim.py) carries this sidecar, and the sidecar is the ONLY honest
# detection: rewriting the arch/model_type strings in config.json is precisely what the compose step does, so
# grepping the config for "qwen4_moe" would detect the pack and miss every dir this box actually serves.
[ -f "$MODEL/.r9700-qwen4moe.json" ] && FAM=qwen4moe
if [ "$FAM" = nemotronh ]; then
  : ${SERVED_NAME:=SuperVL}
  : ${REASONING:=nemotron_v3}
  : ${TOOLCALL:=pythonic}
  # Context depth is a named profile, because the three depths worth having here differ in more than MAXLEN and two of
  # them were measured end to end (notes/nemotron-super-vl.md, "How far can the context go"). 32k is this box's standing
  # launch; the others are one flag away -- CTX=256k or CTX=1m. MAXLEN= still overrides a profile directly.
  #   32k  standing. KV pool 1,099,694 tokens = 33.6 requests deep at the window.
  #   256k = 262,144 tokens (256 x 1024, which is why the profile was renamed from "262k" to 256k -- the old label
  #        rounded the token count in decimal and called the result k). The pool grows to 2,846,376 tokens (10.86x
  #        at the full window) because the sizing run is bounded by NBT, not by MAXLEN; images stay on; a cold needle
  #        at 250,081 tokens hits, with 144 s to the first token.
  #   1m   the checkpoint's own max_position_embeddings. Needs images OFF -- the multimodal encoder-cache budget tracks
  #        the window ("a budget of 1,046,529 tokens") and a launch with images on loses a worker during init -- and it
  #        has only ever been brought up at NSEQ=1 (pool 3,482,333 tokens, 3.32x). A 600k prompt there takes 713 s to
  #        its first token and decodes at 1.2 tok/s: a depth for one request at a time, not a service width.
  case "${CTX:-32k}" in
    32k)  : ${MAXLEN:=32768} ;;
    256k) : ${MAXLEN:=262144} ;;
    262k) echo "r9700: CTX=262k was renamed -- 262,144 is 256 x 1024, so the profile is CTX=256k. Running that."
          : ${MAXLEN:=262144} ;;
    1m)   : ${MAXLEN:=1048576}
          : ${NSEQ:=1}
          if [ "${MM:-${MM_DEFAULT:-1}}" = 1 ]; then
            echo "r9700: CTX=1m is turning images OFF -- the encoder-cache budget follows the window, and a 1,046,529-token one kills a worker at init (measured)"
            MM=0
          fi ;;
    *) echo "r9700: CTX=$CTX is not a context profile for this family (32k, 256k, 1m)" >&2; exit 2 ;;
  esac
  # NSEQ=16 measured 2026-11-18: 16 streams give 712-752 tok/s aggregate at ~48 a stream (8 streams unchanged, single
  # stream unchanged), against 487-559 at NSEQ=8. The price is KV pool 1,450,583 -> 1,102,970 tokens from the larger
  # graph pool. NBT stays at 8192: 16384 measured BACKWARDS (cold prefill 6,787 -> 5,310 tok/s, TTFT 4.43 -> 5.66 s,
  # 276k KV tokens eaten by the activation peak the sizing run sees).
  : ${NSEQ:=16}
  # MTP=4 is the knee: acceptance 2.62 at MTP=2, 3.02 at 3, and 94-102 tok/s a stream at 4; MTP=10 accepts 4.73 but
  # long-generation throughput falls back (85-89). Without graphs and without the libr9k experts this checkpoint ran
  # 26.9-27.5 -- see the graphs and quant/modelopt entries in the note.
  : ${MTP:=4}
  # The decode batch is NSEQ x (MTP+1) rows -- 80 here -- and a shape with no captured graph runs padded to the next
  # one (40 -> 48 threw away 20% of every GEMM in the step, measured). The Flash-Next list below deliberately does
  # not carry 80/160, because each extra size costs graph pool (KV tokens) for launches that never reach it; the
  # family that needs them asks for them.
  #
  # AND IT COSTS HOST MEMORY, not only KV. Measured 2026-12-13, this box, production down, four boots at one shape
  # (notes/lora-injection.md §13e): cutting this list from sixteen sizes to `CGSIZES=80` and moving nothing else took
  # Shmem from 57074MB to 38326MB with no adapters pinned (256k, -18,748MB), and from 77137MB to 42780MB with two
  # pinned (32k, -34,357MB, -44.5%), the graph pool going 2.90 -> 0.48 GiB a card. Per captured size that is 1,172MB
  # with no LoRA against 2,147MB with two pinned -- the pair, not either half -- because cudagraph_specialize_lora is
  # True here, so a size is captured per adapter. The LoRA weights' own device bill (13.96 -> 13.98 GiB) does not
  # move with the list. So: --enable-lora against this sixteen-size list is a 77GB boot at MemAvailable=1070MB, and
  # a LoRA window on this box wants EAGER=1 or a list shortened to the sizes the batch reaches.
  : ${CGSIZES:=1,2,4,8,16,24,32,40,48,64,80,96,128,160,192,256}
fi
# Qwen4-35B-A3B (qwen4_moe): the Qwen4Exp architecture tree renamed at publication -- the published packages'
# module names and config fields match what the plugin's Qwen4Exp classes bind word for word
# (notes/qwen4-35b-a3b.md). It serves through a COMPOSED checkpoint dir (tools/qwen4moe-shim.py) whose config
# names the stock arch, so the pinned wheel needs nothing and the plugin's class-name hooks engage by
# construction. EVERY number in this block is UNMEASURED on this checkpoint: the repo rule is that a third
# family's numbers get measured before they become this file's, and what follows are the Flash-Next family's
# measured TP4 values, which the 35B shares the architecture tree with and almost nothing else with (half the
# parameters, 256-expert MoE, a live 10M-row n-gram PLE table, head_dim 256 QSA, 1M context).
if [ "$FAM" = qwen4moe ]; then
  : ${SERVED_NAME:=Qwen4-35B-A3B}
  # REASONING/TOOLCALL keep the qwen3 defaults: the published packages carry the same tokenizer/template line as
  # Flash-Next. UNMEASURED; a wrong parser name fails loudly at boot, and the probe is REASONING=<name>.
  # Context profiles reuse the sibling family's windows -- the 35B declares the same 1,048,576 ceiling and the
  # same 262,144 text_config window as its published recipe's middle profile. 256k is now MEASURED on this box;
  # 1m still is not.
  # CTX defaults to the measured profile, not to the small safe-looking one: the serve this family replaced ran at
  # --max-model-len 262,144, and a bare launch that silently came back at 32,768 is a 8x window regression that
  # nothing downstream notices until a client's long request is truncated. Measured 2026-12-04 (gate G4, both
  # arms booted on the box): graphs ON at 262,144 gives @16 1,243-1,251 tok/s aggregate, 80.3-81.2 a stream, vs
  # 330 / 21.4 with --enforce-eager -- 3.8x, paid for with 10 % of the KV pool (2,429,334 vs 2,700,483 tokens),
  # 1.56 GiB a card of graph pool and ~1.2 min more boot. See notes/qwen4-35b-a3b.md.
  : ${CTX:=256k}
  case "${CTX}" in
    32k)  : ${MAXLEN:=32768} ;;
    256k) : ${MAXLEN:=262144} ;;
    1m)   : ${MAXLEN:=1048576}
          : ${NSEQ:=1}
          # Graphs OFF at THIS depth. G4 was measured at 32k/256k on 2026-12-04 and came back FOR graphs (see the
          # CTX default above); 1m simply has never been booted. The PLE piecewise-replay padding fix (vllm#62675)
          # -- which an earlier version of the note said was missing -- IS in the pinned wheel (its
          # model_state.py refreshes both ngram buffers to num_reqs_after_padding), and the history gate found no
          # history dependence at runtime, so this guard is "unmeasured", not "blocked by a patch gap".
          : ${EAGER:=1}
          if [ "${MM:-${MM_DEFAULT:-1}}" = 1 ]; then
            echo "r9700: CTX=1m is turning images OFF -- the encoder-cache budget follows the window and on the sibling checkpoint a 1,046,529-token one killed a worker at init. Inherited guard, UNMEASURED on this one."
            MM=0
          fi ;;
    *) echo "r9700: CTX=$CTX is not a context profile for this family (32k, 256k, 1m)" >&2; exit 2 ;;
  esac
  # NSEQ: UNMEASURED placeholder. At MTP=1 the decode batch is NSEQ x 2 rows, and 32 is already in the global
  # CGSIZES list; the sibling's 32 would want 64-row graphs and 64 resident rows for a model whose per-stream
  # rate nobody on this box has timed.
  : ${NSEQ:=16}
  # MTP is OFF by default for this family, and that is a measured decision rather than an inherited default
  # (2026-12-04, gate G11, notes/qwen4-35b-a3b.md). With MTP=1 this serve is not greedy-reproducible: 13/48
  # answers move between two identical sequential runs, and bench/greedy_stability.py puts the divergence at
  # generated token 2 -- the first draft/verify step -- with first-token logprobs moving by up to 0.43 nats.
  # At MTP=0: maxlogp 0.000000 at every depth, 0/16 streams differ at depth 64 and 2/16 at 192, and the history
  # gate drops 13/48 -> 4/48. The price, steady state on bench/probe32.sh @16 x300 at 256k graphs: aggregate
  # 1,243-1,251 -> 830-837, per stream 80.3-81.2 -> 51.9-52.4 (about -33%). It also BUYS 19.6% of the KV pool
  # back (2,428,333 -> 2,903,905 tokens: draft rows do not have to be resident). The drafter was earning real
  # throughput here -- acceptance 89.2 % isolated (215/241), 80.1 % cumulative under probe traffic
  # (44,162/55,138) -- which is exactly why it belongs written down as a decision: on 2026-12-04 the call was
  # answer stability over ~1.5x per-stream decode. MTP=1 is one flag away; ask for it with that trade in hand.
  # The residual 4/48 at MTP=0 is NOT the drafter: booted with ROUTED=1, one probe repeated 6x came back with
  # TWO distinct expert routings and exactly two first-token logprob values, while the other five probes were
  # 1/1 -- the MoE top-k is flipping at near-ties. Still open (gate G11).
  # Depth: the pack ships ONE mtp layer, but that does NOT cap the draft depth -- the engine runs the same layer
  # num_speculative_tokens times (its own warning: "running multiple times of forward on same MTP layer, which may
  # result in lower acceptance rate"; the exemption list is step3p5/inkling). Corrected 2026-12-04 after reading
  # Strata's Qwen4-35B-A3B bring-up (Niko1221/Strata#7774 and the qwen4-opt branch), which drives THIS model with
  # `--spec 4` off a single MTP block. So MTP=2/3 are legal arms to explore, not forbidden ones -- and with MTP>=2 a
  # QSA-specific knob becomes reachable: --speculative-config's index_share_for_mtp_iteration ("do MTP iterations
  # reuse the first step's sparse indices?"), which is the exact lever upstream's MTP+PLE/QSA index reports
  # (vllm#55357) point at. Ask for it with MTP=2 SPEC_EXTRA='"index_share_for_mtp_iteration": false'.
  # Caveat on the word "stability", written 2026-12-04: what was measured is ANSWER MOVEMENT (13/48 -> 4/48), not answer
  # QUALITY. The verdict-level gate is bench/greedy_stability.py MODE=answers (per-probe agree/correct and a
  # moved-and-wrong summary; production reads agreement 1.00 with 14/14 identical and correct). If MTP=1's moves turn out
  # to be benign -- right answer, different wording -- this default is the wrong trade and should be re-decided on that.
  # G21 (2026-12-04) put numbers under this default and moved it onto the right axis. Depth is not the lever: MTP=2 measured
  # 0% over MTP=1 (1,228-1,247 vs 1,238-1,262 aggregate at c16) because the reused MTP block's position-1 acceptance is
  # 43.5% against 80.7% at position 0 -- 1.242 accepted tokens a draft instead of 0.812, the whole gain eaten by the extra
  # draft pass, plus +8% power. And the answer-level gate is CLEAN at both depths (14/14 identical, moved-and-wrong 0), so
  # the drafter was never costing short-answer correctness. What actually justifies MTP=0: the movement lives at depth ~160
  # (history gate 13/48 vs 4/48), and in ~/logs/requests-8180.jsonl **54% of real requests run past that depth**
  # (p50 = 184 output tokens, p90 = 1,485; only 35% finish by 128). That is the reason, stated where the choice is made.
  : ${MTP:=0}
fi
VENV=${VENV:-$HOME/venv-r9700}
REPO=${REPO:-$(dirname "$(realpath "$0")")/..}
PY=$VENV/bin/python3

# Utilization on the TP4 recipe: 0.96, not the 0.97 this box ran for months. vLLM refuses to start when
# `free at startup` is below util x total, and the free it measures is already ~0.7-1.0 GiB per card short of the
# idle number -- by the time the worker checks, its own contexts are up. Across today's launches the reading ranged
# 30.87 / 30.89 / 30.94 (a 0.32 launch at 0.96 that happened to land low) up to 30.98 / 31.00 / 31.03 / 31.06 /
# 31.09 / 31.13 / 31.18 / 31.19 / 31.22, on either version: a 0.35 GiB spread. 0.97 x 31.86 = 30.90 GiB sits
# *inside* that spread, which is why two launches today died on "Free memory on device cuda:0 (30.89/31.86 GiB) on
# startup is less than desired GPU memory utilization (0.97, 30.9 GiB)" while eight others started fine at the same
# 0.97. It is not a vLLM-version effect (the low readings include a 0.32 launch) and not a leftover-process effect
# (the gate's idle reading is 0.06 GiB a card before every one of them). 0.96 x 31.86 = 30.59 GiB, which is below
# the lowest reading seen, and costs about 4-5 % of the KV pool (measured today at this recipe: 0.97 -> 940-963k
# tokens, 0.96 -> 892-915k). Anyone who wants the pool back should claw the footprint down, not the margin.
# 0.33 made orjson a hard dep of the wheel, and a --no-deps pin move cannot pull it in. Ask the venv, not the
# calendar: on 2026-11-08 the first 0.33 launch of the production venv loaded every weight and only then died with
# `ModuleNotFoundError: No module named 'orjson'` from the API server, after the launcher's window had expired and
# with nothing but an import traceback in a log nobody had opened. Version-aware, so reverting the pin to 0.32 (for
# which orjson is optional) does not make this cry wolf.
missing_orjson=$("$PY" -c '
from importlib.metadata import version
try:
    v = version("vllm")
except Exception:
    raise SystemExit()
core = tuple(int(x) for x in v.split("+")[0].split(".")[:2])
if core >= (0, 33):
    try:
        version("orjson")
    except Exception:
        print("missing")
' 2>/dev/null)
if [ "$missing_orjson" = missing ]; then
  echo "FATAL: $VENV runs vllm >= 0.33 but has no orjson, which it imports at API-server startup." >&2
  echo "  fix: $VENV/bin/pip install orjson   (the 0.33 install line in setup.py already says this)" >&2
  exit 1
fi

# Machine-local launch defaults, deliberately kept outside the repo. The repo's own defaults are the conservative
# ones: HOST=127.0.0.1, which is also upstream's (`args.host or "127.0.0.1"`). Whether the box is REACHED from the
# LAN is a fact about the box and lives in that file -- but it is not the same question as whether the ENGINE is
# reached from it: the clients holding :8080 (`ss` here: 192.168.1.130, .200, .222) are talking to
# serve/gateway.py, and the engine behind that door answers loopback only. See the check below.
: ${HOST:=127.0.0.1}

# The engine binds loopback, and this is the place that enforces it rather than commenting about it -- a comment
# is what let this box carry `HOST=0.0.0.0` in its machine-local env until 2026-11-19, rescued from ever applying
# only because a LATER line in the same file set HOST again. serve/gateway.py is the one socket this box puts on
# a LAN address, and it is where every decision about what may be asked lives: it does not forward the 23-path
# engine control plane, and it asks its own key of remote peers. An engine bound to a LAN address walks past both,
# and what vLLM's own --api-key covers is narrower than people assume -- GUARDED_PREFIX is /v1, /v2, /inference,
# /cohere (entrypoints/serve/middleware/authenticate.py), so /tokenize, /classify and the control plane stay
# unguarded. That is "exposed and keyless", so it is refused here and the operator has to say it out loud.
case "$HOST" in
    127.*|localhost|::1) ;;
    *) if [ "${ALLOW_LAN_ENGINE:-}" != "1" ]; then
         echo "FATAL: this launcher would bind the engine to $HOST. The engine carries no key and guards four" >&2
         echo "       prefixes, not its own control plane -- serve/gateway.py is the front door and the only" >&2
         echo "       LAN socket (GATEWAY_BIND). Point the clients at the door, or say what you mean:" >&2
         echo "       ALLOW_LAN_ENGINE=1 (and then put a real --api-key on the engine yourself)." >&2
         exit 1
       fi
       echo "WARN: engine bound to $HOST, past the front door: no key here, control plane reachable. Read the"             "comment above before shipping that." ;;
esac
# stock ROCm 7.2-era vLLM wheels link OpenMPI; on a box without root we unpacked the runtime debs locally
OPENMPI=${OPENMPI:-$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu}
[ -d "$OPENMPI" ] && export LD_LIBRARY_PATH=$OPENMPI${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
LOG=${LOG:-$HOME/logs/vllm-$(date +%H%M%S).log}; mkdir -p "$(dirname "$LOG")"

# the plugin's kernels, built by kernels/build.sh for gfx1201
SO=$REPO/r9700_vllm/kernels/libr9k.so
[ -f "$SO" ] || { echo "missing $SO (cd kernels && HIPCFLAGS=-I\$HOME/opt/rocm-dev/opt/rocm/core-10.1/include ./build.sh)" >&2; exit 1; }

# plugin defaults from serve/flashnext.sh (measured; the reason for each is in that file)
: ${R9K_FOLD:=1}; : ${R9K_AR_QUANT:=1}
: ${R9K_HC_FP8:=r9k}; : ${R9K_HC_FP8_DECODE:=1}; : ${R9K_HC_FP8_DECODE_MAXM:=255}
: ${R9K_HC_FP8_DOWN:=1}; : ${R9K_HC_FREE_BF16:=1}
: ${R9K_FP8_BLOCK:=block}; : ${R9K_FP8_QA:=1}
: ${R9K_DRAFT_LMHEAD:=mxfp4}; : ${R9K_TARGET_LMHEAD:=mxfp4}
export R9K_FOLD R9K_AR_QUANT R9K_HC_FP8 R9K_HC_FP8_DECODE R9K_HC_FP8_DECODE_MAXM \
       R9K_HC_FP8_DOWN R9K_HC_FREE_BF16 R9K_FP8_BLOCK R9K_FP8_QA R9K_DRAFT_LMHEAD R9K_TARGET_LMHEAD

# The load-time requant (NVFP4 -> MXFP4: 40,960 expert matrices on Super VL 120B, ~30 min on a cold start,
# and until 2026-11-26 EVERY cold start paid it again). quant/convertcache.py keeps the converted tensors in
# VLLM_CACHE_ROOT/r9700-convert keyed by a checkpoint fingerprint, the layer, the shapes and the TP/EP rank,
# so the bill is once per checkpoint. R9K_CONVERT_CACHE=0 turns that off; a path relocates it. A checkpoint
# edited in place at unchanged shard names and sizes is indistinguishable -- remove the cache directory (or
# set 0) after doing that. Any cache fault degrades to converting; it never fails a load.
: ${R9K_CONVERT_CACHE:=1}
export R9K_CONVERT_CACHE
for v in $(env | grep -o '^R9K_[A-Z0-9_]*'); do export "$v"; done

# GDN diagnosis, off in production: 1 runs host range checks on the stock path plus stage syncs, on layer 0 only
# (r9700_vllm/models/gdn.py:_dbg_here, notes/bug-causal-conv1d-oob.md §8). It is spelled ${NAME:=} here rather
# than left to the loop above on purpose: tmux starts its session in the tmux SERVER's environment, and a knob this
# file does not mention silently stops existing at the shell that typed it (launch-methodology.md §4). The proof it
# crossed is the plugin's own boot line (`r9700 gdn debug armed`) and /proc/<pid>/environ, not the command typed.
# R9K_GDN_DEBUG_ALL=1 pays for it on all 36 GDN layers instead, which is what localizes a fault to a layer -- the
# per-step metadata is the same for every layer, so it costs ~3 host syncs x 36 per step and moves the timing it is
# chasing; it is a reproduction knob, never a production one. Both are named here for the same tmux reason.
: ${R9K_GDN_DEBUG:=0}
: ${R9K_GDN_DEBUG_ALL:=0}
export R9K_GDN_DEBUG R9K_GDN_DEBUG_ALL

export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3} VLLM_ROCM_USE_AITER=${AITER:-0} HSA_ENABLE_IPC_MODE_LEGACY=0

# The knob that decides whether a mixed prefill+spec-decode step reaches stock's `_forward_core` at all
# (r9700_vllm/models/gdn.py:378 `_prefill_ok`: our short-prefill core runs when the step's prefill tokens are
# <= this AND the step has no plain (non-drafting) decode rows). 256 is where the one-page conv work was validated;
# the steps that carried the six device faults in notes/bug-causal-conv1d-oob.md held ~300-600 prefill tokens,
# just past it, which makes raising it a trigger-side dodge for that fault.
#
# RAISED TO 1024 FOR PRODUCTION on 2026-11-15, with the price measured rather than assumed (tuning/prefill_ttft.py,
# stock-path 1300-token control row matching to 0.2% between runs): +45 ms TTFT at conc 1 and +48 ms at conc 8 for
# a 900-token prefill, level with stock's at 610 tokens, decode untouched (46.8 / 46.9 tok/s per request in the
# soak). Matched instrumentation, 256 hit the fault four times in 45-536 s and 1024 came through two 20-minute
# arms clean.
#
# What is NOT claimed: that this is a fix, or that the dodge was proven protective -- the arm that would decide
# that (a soak whose long arrivals exceed 1 024 tokens, so stock's core keeps running regularly) was deferred in
# favour of uptime, and the uninstrumented 256 control ran 20 clean minutes too. If a fault returns with 1024
# armed, the fingerprint is specific and worth keeping in mind: the only steps still reaching stock's core are
# those with more than 1 024 prefill tokens (measured in the 1024 arms: `prefills=5 ... act=2047`,
# `prefills=15 ... act=5913`).
: ${R9K_GDN_PREFILL_MAX:=1024}
export R9K_GDN_PREFILL_MAX
export GPU_MAX_HW_QUEUES=${HWQ:-1} HSA_ENABLE_MWAITX=${MWAITX:-1} OMP_NUM_THREADS=8
: ${R9K_MTP_QUANT_ROWS:=32768}   # bf16->MXFP4 requant chunk: 2.68 GiB of fp32 temporaries at 2^18 rows, 0.34 GiB here
export R9K_MTP_QUANT_ROWS PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export R9K_LIB=$SO VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/vllm-native-cache} TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/vllm-native-triton}

# AITER=1 (arm opened 2026-12-04; notes/qwen4-35b-a3b.md). We had recorded "AITER is not installed here" -- that was
# wrong: amd-aiter 0.1.24.post1 and flydsl 0.3.4.1 are both in this venv (the earlier probe missed it). The pinned
# wheel gates RDNA4 explicitly -- rocm_aiter_ops.is_rdna_aiter_enabled() (vllm/_aiter_ops.py:2139) is "library present
# + on_rdna4() + the user enabled aiter", and its docstring says on gfx12 only aiter's Triton kernels exist (no CK
# build). The three probes behind is_rdna_gdn_triton_kernels_available() all resolve in the installed aiter:
# ops/triton/conv/causal_conv1d_update_single_token.py, ops/triton/gated_delta_net/, and fused_rms_gated_fp8_group_quant
# (ops/triton/quant/fused_fp8_quant.py:396). Upstream's AMD recipe column for this exact model sets VLLM_ROCM_USE_AITER=1.
# UNMEASURED no longer: gate G20 booted this arm 2026-12-04 against a same-day baseline at the production shape -- 0% on
# throughput (835-846 agg both), power (median 178 W a card both), KV pool, effect gate, and depth-curve prefill (-1..-4%).
# Nothing visibly attached: the plugin registration line is byte-identical with the flag off. Default stays OFF; re-run when
# RDNA4 AITER kernels exist for these paths (aiter#9015, #7558) or a pin brings the newer amd-aiter line.
if [ "${AITER:-0}" = 1 ]; then
  export VLLM_ROCM_USE_AITER=1
  echo "r9700: AITER=1 -> VLLM_ROCM_USE_AITER=1 (gfx1201: Triton paths only, no CK build -- sub-flags LINEAR/MOE/RMSNORM default on)"
fi

# Pre-flight. Measured 2026-10-31: SIGTERM does not stop the ranks -- pkill'ing the API server leaves four
# VLLM::Worker_TP* holding 27-31 GiB a card, and the next launch dies with "Free memory on device cuda:0
# (0.0/31.86 GiB)". Refuse rather than eat a 2-minute failure; STOP=1 clears them, FORCE=1 launches anyway.
# (notes/launch-methodology.md: this check, why a launch is started in tmux, and what notices a death.)
if [ "${STOP:-0}" = 1 ]; then
  pkill -9 -f 'VLLM[::]' 2>/dev/null; pkill -9 -f 'vll[m] serve' 2>/dev/null; sleep 5
  echo "leftover vLLM processes after STOP: $(pgrep -cf 'VLLM[::]|vll[m] serve')"
  echo "STOP=1 stops and exits: nothing was launched. Rerun the same command without STOP=1 to bring it back."
  exit 0
fi
LEFT=$(pgrep -cf 'VLLM[::]' || true)
# Reading the recipe is not a launch, so GPU occupancy is not its business: making ENVRECIPE need FORCE=1 would
# mean the gate could not be run while a serve is up, which is exactly the moment it gets asked.
if [ "${ENVRECIPE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && [ "${LEFT:-0}" -gt 0 ]; then
  echo "refusing to launch: $LEFT vLLM process(es) still holding the GPUs (SIGTERM does not stop the ranks)." >&2
  echo "  clear them: STOP=1 bash serve/native.sh    (FORCE=1 to launch anyway)" >&2
  exit 1
fi
# The other half of the pre-flight: the executable itself. A venv's console script is generated per-venv, so the
# `cp -al` + `pip uninstall` in a clone can remove it from the ORIGINAL venv while the package next to it stays
# perfectly fine (notes/upstream-0.34-audit.md records exactly that command). Production then ran for two days on
# a venv whose bin/vllm was gone, because a running process never needs the launcher again -- and the next launch
# died at `exec` AFTER the GPUs had already been cleared, with the unhelpful `No such file or directory`. Ask now,
# while a refusal still costs nothing, and say which of the two is missing (package vs script).
if [ ! -x "$VENV/bin/vllm" ]; then
  echo "refusing to launch: $VENV/bin/vllm is missing or not executable." >&2
  echo "  the package can be fine while only the console script is gone -- ask it:" >&2
  echo "    LD_LIBRARY_PATH=<the OPENMPI= path above> $VENV/bin/python3 -c 'import vllm; print(vllm.__version__)'" >&2
  echo "  if that answers, regenerate the script from the dist RECORD (notes/upstream-0.34-audit.md has the recipe)." >&2
  [ "${DRY:-0}" = 1 ] || exit 1
  echo "r9700: WARN DRY=1 anyway, so the launch line below would fail at exec on this box" >&2
fi

# Data parallelism, and the two arithmetic checks that decide whether this box may even ask for it (gate G14,
# notes/qwen4-35b-a3b.md). Why the arm exists at all: this checkpoint has TWO KV heads, so on TP4 a rank can hold at
# most one of them (5,120 B/token at fp8) while our own boot measures 5,986 B/token/rank -- TP4 stores this model's KV
# twice across four cards. Another box runs the same checkpoint at TP=2 in 24.18 GiB a card with a full 1,050,624-token
# window (1,050,624 x 10,240 B / 2 cards = 5.01 GiB a card, plus ~18.5 GiB of weights = 23.5 against their 24.18), which is
# the existence proof that the weights fit at TP2. So TP2 x DP2 should take the KV pool from 2.90M to roughly 5.0M tokens and give two schedulers instead
# of one, at the cost of streaming 18.5 rather than 9.25 GiB of expert weights per card per token. **MEASURED and REJECTED
# (2026-12-04, two windows).** With graphs it OOM-killed a worker at graph capture (VLLM::Worker_DP invoked the oom-killer
# -> EngineCore_DP1 died), which is why the guard below refuses DP under graphs unless DP_GRAPHS=1; and `tools/plebudget-check.py`
# used to judge the promised shared host bytes instead of the worst case, which was the bug that let it through. Eager +
# ENGRAM_EADP=1 did boot: pool 2,864,165 tokens a engine (~5.73M box-wide), but @16 x300 collapsed to 168-171 aggregate
# (10.5-10.7 a stream) and DP's first-token logprobs spread across repeats -- a 5x throughput loss for a capacity win.
# NSEQ/NBT at TP2 are still inherited from the sibling launcher, not measured. One trap
# to keep in mind when anyone compares the numbers: --max-num-seqs is PER ENGINE, so DP=2 with this family's NSEQ=16 is
# 32 slots in flight across the box -- which is what `probe32.sh @32` already measures at TP4. Compare like for like.
#
# Guard one: TP x DP must equal the visible card count. vLLM fails later with something longer; say it now.
#
# Guard two, and the reason this is a pre-flight rather than a hope: DP REPLICATES this checkpoint's 19.07 GiB pinned
# n-gram table per replica unless the engine is told otherwise. The wheel does share it (vllm/config/engram.py
# `resolve_dp_shared_memory`: on whenever cpu_offload and DP>1 and use_thp is off), but our own `ENGRAM_THP=1`
# silently cancels that, because `use_thp` requires `dp_shared_memory=False`. On a box that reads ~23 GiB of host RAM
# available with production up, DP2 with the table copied would be an OOM discovered after the GPUs were taken.
: ${DP:=1}
NGPU=$(echo "${GPUS:-0,1,2,3}" | tr ',' '\n' | grep -c .)
if [ "$(( ${TP:-4} * DP ))" != "$NGPU" ]; then
  echo "refusing to launch: TP=${TP:-4} x DP=$DP = $(( ${TP:-4} * DP )) ranks, but $NGPU card(s) are visible (GPUS=${GPUS:-0,1,2,3})." >&2
  echo "  the arm gate G14 wants is: GPUS=0,1,2,3 TP=2 DP=2 bash serve/native.sh" >&2
  [ "${DRY:-0}" = 1 ] || exit 1
fi
if [ "$DP" -gt 1 ]; then
  "$VENV/bin/python3" "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../tools/plebudget-check.py" \
      --model "$MODEL" --dp "$DP" --tp "${TP:-4}" \
      --thp "${ENGRAM_THP:-}" --dpsh "${ENGRAM_DPSH:-}" --eadp "${ENGRAM_EADP:-}" >&2
  rc=$?
  # A contradiction (3) is not a pessimistic estimate: the engine raises on it, so FORCE does not make it legal and
  # DRY still has to show the launch line it would have run. Only the fit (4) is overridable, because MemAvailable
  # is a snapshot the operator may legitimately know better than this script.
  if [ "$rc" = 3 ] && [ "${DRY:-0}" != 1 ]; then
    exit 3
  fi
  if [ "$rc" -ne 0 ] && [ "${FORCE:-0}" != 1 ] && [ "${DRY:-0}" != 1 ]; then
    exit "$rc"
  fi
  # Measured, not modeled: on 2026-12-04 a TP=2 DP=2 boot with graphs ON got through weight load (11.59 GiB a worker,
  # 70 s) and died during `Capturing CUDA graphs (PIECEWISE)` -- kernel: "VLLM::Worker_DP invoked oom-killer", and at
  # the kill the kernel summary read ~90 GB of anon plus ~79 GB of shmem/mapped on a 93 GB box. Four ranks at TP2 each
  # carry a bigger weight share AND a bigger PLE shard, and the graph-capture host cost is per engine. So graphs+DP is
  # refused here rather than rediscovered in someone's downtime window at minute four; the arm that still has a chance
  # is graphs OFF plus one PLE shard a rank.
  if [ "${EAGER:-0}" != 1 ] && [ "${DP_GRAPHS:-0}" != 1 ]; then
    echo "refusing to launch: DP=$DP with CUDA graphs ON OOM-killed this box on 2026-12-04 (13:08:30, during graph capture)." >&2
    echo "  retry it graphs-off and with one table shard a rank: EAGER=1 ENGRAM_EADP=1 ... DP=2" >&2
    echo "  (DP_GRAPHS=1 says you have a reason to relive the measurement)." >&2
    [ "${DRY:-0}" = 1 ] || exit 1
  fi
fi

# Defaults by tensor-parallel size. NBT=8192 / NSEQ=32 are measured at TP4 with everything resident in VRAM:
# the chunk is +5.4% prefill at 7.8k (9,331 -> 9,831) and +3.5% at 31k, +4.4% aggregate at conc 16, for 64k KV
# tokens (563,692 -> 499,815, still 15.2x at 32k); the slots are +18% aggregate at 32 clients in flight
# (1,216 -> 1,433, 48 is worse at 1,366), with single-stream decode and long-context prefill untouched, and the
# per-stream rate reads 50.5 tok/s at 32 in flight against 79.8 at 16. At TP2 neither default is measured and
# both cost KV the two ranks do not have -- serve/flashnext.sh keeps 8 / 4096 there (conc-8 283 -> 401 tok/s),
# so use those until someone repeats the sweep on a two-card box.
: ${NSEQ:=$([ "${TP:-4}" = 4 ] && echo 32 || echo 8)}
: ${NBT:=$([ "${TP:-4}" = 4 ] && echo 8192 || echo 4096)}

# TP3 does not exist for this checkpoint, and the shape of that wall is worth knowing before anyone reaches for it:
# model construction calls vllm's divide() on the GDN head counts, and `linear_num_key_heads = 16` (with
# `linear_num_value_heads = 48`, `num_key_value_heads = 2`, `vision_config.num_heads = 16`) means TP must divide
# 16 -- so 1, 2, 4, 8. As of 2026-11-15 the attempt fails with `AssertionError: 16 is not divisible by 3` inside
# `initialize_model`, which is BEFORE any KV/memory profiling: a TP3 experiment buys no capacity measurement at
# all, it just fails faster than an OOM would. Measured while trying to run without the faulting card
# (GPUS=1,2,3 TP=3, notes/bug-causal-conv1d-oob.md §16): `~/logs/TEST-3card-1115-1015.log`.

# Context. The checkpoint itself declares text_config.max_position_embeddings = 262144, and this box's own
# request ledger says 262144 is the traffic it carries: 1,483 kept requests, p99 prompt 245,792 tokens, 1,195 of
# them at or above 32,000. A 32,768 default is therefore not conservative, it refuses four requests in five.
# Raising it does not cost KV either -- README.md measures the pool getting BIGGER at the full context (540,202
# against 497,588 tokens) because the sizing run is bounded by NBT, not by MAXLEN. Note that every launch logged
# on this box before 2026-11-03 came up at 32,768 even though README.md's own "what this box runs" line says
# MAXLEN=262144: the default was the trap, so it is now that line's value. MAXLEN= still overrides.
: ${MAXLEN:=262144}

# What one request may COMMIT, and why raising MAXLEN made every collapse more expensive: stock's default
# commitment is the REST OF THE WINDOW, so a request that sends no `max_tokens` is granted the whole context. Four
# arrived on 2026-11-16 with prompt 515-532 and were each given 261,612-261,629 tokens, each ran 3,196-4,214 s at
# finish_reason=length, and 1,046,516 tokens of resident rows in a 902,153-token pool took aggregate decode down to
# 8.9-51.7 tok/s (serve/gateway.py:136-143). The door's own docstring had already named that fix and ruled itself out
# of doing it (serve/gateway.py:441-444): "a limit on what a request may COMMIT ... token arithmetic the engine can
# do and a byte pipe cannot". This line is that limit, and it is a CLAMP, not a default. vLLM's whitelist at
# config/model.py:1869-1887 carries max_new_tokens, the serving layer turns it into override_max_tokens, and
# serve/utils/api_utils.py:195-204 folds it in as min(model_max, fallback, override, platform) -- so it caps the
# client that sends nothing AND the client that asks for 200k, on /v1/completions and /v1/chat/completions alike,
# with no request body ever read here.
#
# 8,192 is the only judgement in this line, and it sits above the longest ask this box has measured needing: the
# 3,000-word essay benches (bench/ds41/ledger/workload.py:18, ~6k tokens once thinking is counted) and the OCR paths,
# which already cap themselves at 800 (bench/mm_ocr_ab.py:147). What it buys is wall clock: the `in in in in` shape --
# ~19 collapses per 1,000 turns on the progress-reporting workload that produced notes/repetition-loop-defenses.md
# §7 -- ends in seconds instead of hours, with a visible finish_reason=length instead of a wedged pool.
#
# MAX_NEW_TOKENS=0 passes no flag at all: stock behaviour back, the 2026-11-16 incident available again. Neither the
# number nor the clamp has been measured on this box yet; the box test, and the essay-bench check that decides
# whether 8,192 is too low, are proposals P1 in notes/repetition-loop-proposals.md.
: ${MAX_NEW_TOKENS:=8192}

# Main KV in e4m3. Twelve of the 48 layers do full attention, and their K/V is 12,288 of the 14,348 bytes a token
# costs a card, so quantizing exactly those -- the side/indexer caches QSA selects with stay bf16, so top-k selection
# does not move -- is a capacity change. Measured on this box 2026-11-03 with two paired fresh instances
# (notes/kv-fp8-qsa.md): pool 540,202 -> 1,021,931 tokens, 262,144-token concurrency 2.06x -> 3.90x, GSM8K no-think
# 800 @8 95.6% -> 96.0%, HumanEval 164 96.95% -> 98.17% (McNemar b=2, c=0, p=0.50), needle intact cold and warm out
# to 250,078-token prompts, prefill flat to +-0.5% at every size to 77,811 tokens. The price: 1.5-4% of aggregate
# decode, and it is MTP acceptance (2.61 -> 2.55 tokens a step), not the kernel, which measures 7-11% FASTER by
# itself; one 32 s AOT recompile on the first fp8 launch (the next one is 0.5 s); and an attention block size of
# 880 instead of 448, so a freed block is twice as coarse. With this box's ledger (p99 prompt 245,792, KV usage seen
# at 82% under three streams) that trade is worth taking, so it is the default. It is also two settings that travel
# together: stock vLLM's AMD QSA raises on a non-bf16 main cache unless the plugin's reader is installed, so the
# launcher refuses the combination that cannot start. bf16 rollback:
# What precision this cache "wants", checked 2026-12-04: vLLM's recipe page for this checkpoint says the model is
# TRAINED (QAT) for a native NVFP4 KV cache -- "about 3.6x smaller than BF16 K/V" -- with the QSA indexer cache in fp8.
# This wheel cannot use it: the AMD QSA backend whitelists only auto/bfloat16, so nvfp4, nvfp4_4over6 and mxfp4 are all
# rejected, and even fp8_e4m3 below works only because R9K_QSA_KVF8=1 walks it past those guards. Upstream's own `amd`
# recipe column passes no --kv-cache-dtype at all. So fp8 is the lowest rung we have today, and 4-bit KV on RDNA4 is a
# kernel project (e2m1 QSA writer + reader), not a flag -- see notes/qwen4-35b-a3b.md gate G17.
# R9K_QSA_KVF8=0 KVDTYPE= bash serve/native.sh
: ${R9K_QSA_KVF8:=1}
if [ "${R9K_QSA_KVF8}" = 1 ]; then
  : ${KVDTYPE:=fp8_e4m3}
elif [ -n "${KVDTYPE:-}" ]; then
  echo "R9K_QSA_KVF8=0 with KVDTYPE=$KVDTYPE: stock QSA refuses a non-bf16 main KV cache." >&2
  echo "  bf16: R9K_QSA_KVF8=0 KVDTYPE= bash serve/native.sh" >&2
  exit 1
fi
export R9K_QSA_KVF8

# nvfp4 KV on this backend is ALLOCATION ONLY until the e2m1 writer and reader land (gate G18, P3/P4). The plugin raises
# for any real checkpoint rather than serving a pool full of garbage -- so refuse HERE, before the GPUs are taken from
# production, instead of failing after the stop.
if [ "${KVDTYPE:-}" = nvfp4 ] || [ "${KVDTYPE:-}" = nvfp4_4over6 ]; then
  if [ "${KVDTYPE:-}" = nvfp4_4over6 ]; then
    echo "KVDTYPE=nvfp4_4over6: this stack implements plain nvfp4 only -- the 4over6 scale rule has no encoder in the" >&2
    echo "  pinned wheel and we refuse to guess it (r9700_vllm/utils/nvfp4.py, gate G18)." >&2
    exit 1
  fi
  : ${R9K_QSA_KVF4:=1}
  export R9K_QSA_KVF4
  case " ${EXTRA:-} " in
    *" --load-format dummy "*)
      echo "r9700: KVDTYPE=$KVDTYPE with a dummy load -- probing the packed pool/page math only (gate G18 P2)." ;;
    *)
      if [ "${R9K_KVF4_FORCE:-0}" != 1 ]; then
        echo "KVDTYPE=$KVDTYPE: nvfp4 KV for ROCm QSA is allocation-only (gate G18)." >&2
        echo "  The page math is wired (compat/qsa_kvf4.py); the e2m1 writer (amd/ops/qsa_prepare.py:_to_dst_dtype) and" >&2
        echo "  the reader (kernels/r9k_qsa.hip) are not, so the plugin raises rather than serving garbage. Probe it with:" >&2
        echo "    MODEL=... KVDTYPE=$KVDTYPE EAGER=1 CTX=32k EXTRA='--load-format dummy' bash serve/native.sh" >&2
        exit 1
      fi ;;
  esac
fi

# The MoE gate cap, baked. Four launches on this box have died inside r9k_router_gemm_kernel<8, 2, true>: two on
# 2026-11-04 (notes/launch-methodology.md section 12) and two on 2026-11-08 (notes/bug-router-gemm-oob.md). The
# 11-04 discriminator was this cap at 4: 9 h 37 m of real traffic, zero illegal-access lines, zero
# EngineDeadError, and it was reverted only to test whether the fault came back at M <= 8. It did, twice, so the
# cap is now part of the recipe instead of something an operator has to remember. M <= 4 keeps our kernel for the
# widths it wins at (a 1-2 stream decode step is 3-6 rows; the cap-0 arm measured +0.3 ms of single-stream ITL,
# which is the step at issue) and never picks the MT=8 instantiation the device names. Opt back in with
# R9K_ROUTER_MAX_M=8. If it faults at this cap the next move is AMD_SERIALIZE_KERNEL=3, not a different cap.
: ${R9K_ROUTER_MAX_M:=4}
export R9K_ROUTER_MAX_M

# The recipe includes the ENVIRONMENT, not only the flags. Half of this stack's switches are env names (R9K_*),
# they decide which kernel runs and therefore what a measured number means, and a gate that reads only the
# engine's measured config cannot see any of them: on 2026-11-04 two launches died inside r9k_router_gemm_kernel
# and the experiment that followed was a single env name (R9K_ROUTER_MAX_M=4) that recipe-check said nothing
# about. ENVRECIPE=1 prints the block as JSON and touches nothing -- the same no-write rule as DRY, because a
# preview that writes the recipe of a running serve is a page that lies (see the DRY note further down).
# The snapshot sits after the last default this script sets: taken earlier it missed R9K_QSA_KVF8, and the gate
# then blamed the live serve for a name the launcher itself exports.
r9k_env_json() { env | sed -n 's/^\(R9K_[A-Z0-9_]*\|R9700_[A-Z0-9_]*\)=\(.*\)$/\1\t\2/p' \
  | python3 -c 'import json, sys
d = {}
for ln in sys.stdin:
    k, _, v = ln.rstrip("\n").partition("\t")
    d[k] = v
print(json.dumps(d, sort_keys=True))'; }
# Only the images of the turn being answered, not the whole conversation's. A chat client replays the transcript on
# every turn, so turn N carries N-1 pictures again, and stock vLLM re-encodes each one (a vision-tower step, and
# the turn's pictures share a budget of MM_MAX_PIX/1024 image tokens) -- and since --limit-mm-per-prompt counts
# images PER PROMPT, the replay by itself reaches MM_IMAGE and answers 400 on the turn that adds the new one. r9700_vllm/compat/mm_last_turn.py
# drops them; R9K_MM_LAST_TURN=0 restores stock behavior. Baked here, not left to whoever starts the box -- and set
# ABOVE the env-recipe print, because a knob exported below it is missing from the tree's own answer: the recipe
# file (written later) had R9K_MM_LAST_TURN while ENVRECIPE=1 did not, and tools/recipe-check.py read that as the
# tree not setting a knob the live engine had.
# R9K_MM_HISTORY_IMAGE (2026-11-21) is the exception inside that rule, and it is the shape a chat client actually
# produces: the screenshot rides in the message it was attached to, the NEXT user message is plain text, and the
# strict rule then sends the model a request with no picture in it at all -- measured, the same question with its
# picture is 232 prompt tokens and the follow-up asked one turn later is 84 (the question alone). The model then
# either says it cannot see one or invents a same-family glyph (猫 read out as 猛), which from the client's side
# reads as "cannot read Chinese". One replayed picture stays in that case; R9K_MM_HISTORY_IMAGE=0 is the strict
# rule back, and the engine's own MM_IMAGE count cap still bounds the total either way.
: ${R9K_MM_LAST_TURN:=1}
: ${R9K_MM_HISTORY_IMAGE:=1}
# No knob here for an OCR pre-pass: one was built and measured the same day (96.8% -> 32.3% CER with the tower
# sharded) and then deleted -- the pictures were unreadable because of `MM_TP_MODE`, not because the model could not
# read them. The strategy and its CER table live in bench/mm_ocr_ab.py; the plugin is in git history (6cc716c).
export R9K_MM_LAST_TURN R9K_MM_HISTORY_IMAGE

if [ "${ENVRECIPE:-0}" = 1 ]; then echo "env recipe: $(r9k_env_json)"; exit 0; fi

# The prefix cache, ON -- which is upstream's default (`config/cache.py`: `enable_prefix_caching: bool = True`).
# This launcher has been passing --no-enable-prefix-caching since it was written, inherited from
# serve/flashnext.sh, where the choice WAS measured: 5056943 (2026-09-25, "prefix caching off by default for
# Flash-Next; short-prefill root cause"). The mechanism serve/serve.sh documents next to its own ON default: on a
# hybrid GDN/attention model caching moves the recurrent state to "align" mode, the scheduler then aligns every
# prefill chunk end to the mamba block size, and a prompt that is not a multiple of it pays an extra forward pass
# (~285 ms of CPU-bound Python each; a 1.5k prompt ran as two), which read 2.8k tok/s of 2k-token prefill against
# ~4.7k with the cache off. That is a real cost and it is a SHORT-prompt cost.
# What this box carries is not short prompts: p50 in the 30k tier and p99 245,792 prompt tokens in its own request
# ledger. Measured against this box's traffic, tools/prefix-replay.py replays 6,560 model calls / 581.9M prompt
# tokens out of the local conversation records through the engine's own rules (880-token hybrid blocks, contiguous
# prefix reuse only, LRU-evictable retained blocks, this pool's 1,175 blocks): 98.2% of prompt tokens are already
# resident, 77,851 s of prefill back over four days, and zero admission queueing at every load tried, while OFF
# (which has 186 blocks free at its peak) starts queueing at 2x. The endpoint those same conversations go through
# reports cacheRead for 99.1% of their prompt tokens: measured on the identical calls, not simulated.
# The price, measured on this box rather than modelled: mamba_cache_mode goes "none" -> "align", the attention
# block 880 -> 832, and the pool reads 989,534 tokens instead of 1,009,899 (-2.0%). notes/release-v0.2.4.md's
# one-page GDN state is Stage-1 for mode "none" only, so with the cache on this runs on vLLM's stock pages -- and
# the -2.0% above is that cost as the engine published it here, not the 27B table's +18% quoted there.
# What owed a measurement was taken on 2026-11-04, on the cache-on launch, 15 distinct prompts a tier:
# `ITEMS=0,66,152 bench/ttft_breakdown.py http://127.0.0.1:8080 cacheon` -> TTFT 37 ms at 45 tokens, 188 ms at
# 1,412, 371 ms at 3,323 -- 3x better than 2026-09-25's cache-on numbers and better than that day's cache-off ones --
# with EXACTLY 1.00 iterations per request at every tier, i.e. the align-mode extra pass no longer happens on this
# stack. notes/prefix-cache-decision.md. PREFIX_CACHE=0 still turns it off, and tools/recipe-check.py fails the
# launch if the running engine disagrees with this line.
: ${PREFIX_CACHE:=1}

# Images are ON by default since 2026-11-05. MM=0 puts them back off, and that is a restart, not a code change.
# What the flag does when off: --language-model-only puts every multimodal limit at 0 (boot says "All limits of
# multimodal modalities supported by the model are set to 0, running in text-only mode", and an image request
# answers 400 "At most 0 image(s) may be provided in one prompt"). Either way the checkpoint carries a vision tower
# (config.json has vision_config / image_token_id / vision_{start,end}_token_id, and the directory has
# preprocessor_config.json and video_preprocessor_config.json): it was the flag keeping the box text-only, never
# the weights.
# The measured cost of this default (notes/multimodal-input.md): the vision tower takes 33,851 prompt tokens of KV
# (1,242 -> 1,199 blocks; 977,726 -> 943,875 tokens at util 0.97) and boot gains ~60 s. The text path did not move:
# GSM8K 10/10, needles 3/3, and 1.725 accepted tokens per MTP draft against the 1.715-1.740 the same gate gives with
# images off, with 0 preemptions and 0 crashes.
# What is NOT measured, and is the risk this default takes on: images UNDER CONCURRENCY. Every probe so far was one
# request at a time on an idle box, and boot enables a different attention mode (`mm_prefix`) when mm is on. So
# encoder steps interleaving with 32 concurrent deep-context decodes is unmeasured here -- watch the first hours,
# and MM=0 is the way back.
# The live answer is not in the engine's measured config, so tools/recipe-check.py compares the launch FLAGS:
# launcher truth against the live process's own argv, published by the merged plugin in /api/status.
# MM_DEFAULT exists as a name because the About page quotes this tree's default, and a page that hardcodes "MM=0" is
# a page that quietly becomes a lie the day the default flips -- which it did on 2026-11-05. The recipe records the
# default, so the page repeats what the launcher actually says.
: ${MM_DEFAULT:=1}; : ${MM:=$MM_DEFAULT}; : ${MM_IMAGE:=4}; : ${MM_VIDEO:=0}
# `--limit-mm-per-prompt` caps HOW MANY images, not how big they are, and on this checkpoint the default size cap is
# enormous: preprocessor_config.json says size.longest_edge = 16,777,216 pixels (with shortest_edge = 65,536). With
# patch 16 and merge 2, one image token covers 32x32 = 1,024 pixels, so that default is 16,384 image tokens per
# image -- and boot agrees: "Encoder cache will be initialized with a budget of 16384 tokens". Measured on
# 2026-11-05: a 2,560x6,236 screenshot arrived as 15,664 prompt tokens, 6% of a 262,144-token window, from one image.
# MM_MAX_PIX is therefore the knob that bounds what the pictures of ONE TURN cost TOGETHER, and it is back to
# 4,194,304 px (~4,096 tokens) as of the same day it was raised: that raise rested on a theory that has now been
# measured and found wrong. Reading one hand-drawn card at three scales, the cliff is at the BOTTOM, not the top --
# 765 image tokens reads `i il i il i il i` where 3,062 tokens reads `机 器 学 习 模 型 识 别`, and 6,878 tokens is
# WORSE than 3,062 (a repetition cycle starts, and the first line becomes 机机机机). So the band is what gets set
# here, and both edges are the model's, not the box's:
#   floor  1,048,576 px = 1,024 image tokens. llama.cpp says it out loud ("Qwen-VL models require at minimum 1024
#          image tokens to function correctly on grounding tasks"), and the engine serving this same base model
#          from a GGUF runs its picture reader at max_tokens 1024 while measuring CER 12.1% at a 300-token cap
#          against 1.66% at 1,024 (Strata #5443). The checkpoint's own shortest_edge, 65,536 px = 64 tokens, is a
#          floor it was never meant to be run at -- and a client that resizes pasted pictures down sends its
#          screenshots in at 450-800 tokens, straight into the cliff (the `l l l l` TIME-cover answer).
#   ceiling 4,194,304 px = 4,096 tokens: the same number that other engine uses, and past it this checkpoint
#          starts repeating. Against yesterday's 16,777,216 this is 4x CHEAPER in the worst case.
# One turn's pictures still share the budget, and mm_last_turn.py shrinks each oversized picture of a k >= 2 turn
# to budget/k -- with these two numbers every picture that survives lands on or above the floor by construction.
# The price of the floor, measured: a 400x300 thumbnail costs 1,099 prompt tokens where it cost ~120 (0.82 s).
: ${MM_MAX_PIX:=4194304}; : ${MM_MIN_PIX:=1048576}
# MM_EMBEDS=1 (on for this family) lets a caller send PRE-COMPUTED picture encodings instead of pixels --
# `{"type":"image_embeds","image_embeds":<npy/torch payload>}` -- and the model then skips `self.visual(...)`
# (vllm/models/qwen4_exp/amd/model.py builds Qwen3_VisionTransformer, the same tower Strata ships as a BF16
# mmproj; bench/mm_encoder.py is this stack's own encoder over the checkpoint's 333 BF16 visual tensors). It is
# the seam for reading the same picture through a different preprocessor without touching the engine's vision
# path, and the request must carry image_grid_thw with it (Qwen2VLMultiModalDataParser.embedding_fields: the grid
# is what sizes the placeholder range and the mrope positions). Off costs nothing; on accepts tensors a client
# chose -- which on this box is exactly what the front door's key is for.
: ${MM_EMBEDS:=1}
# MM_TP_MODE decides how the VISION TOWER is parallelised (the LM's TP is unaffected): "weights" (vLLM's default)
# splits each ViT layer across the TP ranks, "data" replicates the tower on every rank and splits the pictures instead.
# Worth a knob because the tower here is Qwen3-VL's: 27 blocks, hidden 1152, 16 heads -> head_dim 72 (not a power of
# two), bilinear-interpolated position embeddings and 3D RoPE, all of which have to be sliced correctly to stay
# equivalent. vLLM's own ROCm maintainer handed `--mm-encoder-tp-mode data` to the RDNA4 multimodal report
# (vllm-project/vllm#49851) as the way to run a ViT on these cards, and our model file supports it
# (vllm/models/qwen4_exp/amd/model.py:866 -> use_data_parallel).
# MM_TP_MODE decides how the VISION TOWER is parallelised (the LM's TP is unaffected): "weights" (vLLM's default)
# splits each ViT layer across the TP ranks, "data" replicates the tower on every rank and splits the pictures instead.
# THIS IS THE ANSWER TO "THE BOX CANNOT READ PICTURES" (measured 2026-11-21, same cards, same asks, everything else
# identical): with `weights` on 4x R9700 a dense Chinese card transcribes at CER 32.3% -- 96.8-100% and a repetition
# cycle if the OCR pass below is off -- and with `data` the SAME request is **CER 0.0% with 0/4 collapses**, exact
# character for character, with or without the pass. Everything blamed earlier (the MXFP4 pack's vision_sequences: 0,
# the pixel band, MTP, fp8 KV, the resample filter, the sampler, the length of the ask) was a symptom of a vision
# encoder that was being sliced into quarters and was not equivalent for it: 27 blocks, hidden 1152, 16 heads ->
# head_dim 72 (not a power of two), bilinear-interpolated position embeddings and 3D RoPE. vLLM's own ROCm maintainer
# handed `--mm-encoder-tp-mode data` to the RDNA4 multimodal report (vllm-project/vllm#49851), and our model file
# supports it (vllm/models/qwen4_exp/amd/model.py:866 -> use_data_parallel).
# The price, measured in the same pair of boots: the replicated tower costs 0.65 GiB of KV per rank -- KV cache 6.55
# GiB / 887,983 tokens / 3.39x concurrency becomes 5.9 GiB / 797,453 tokens / 3.04x. That is the trade this box makes:
# fewer cached tokens for pictures that are actually read. `MM_TP_MODE=weights` is the old behaviour, and the OCR pass
# below is what makes it usable at all.
: ${MM_TP_MODE:=data}

ARGS=(--served-model-name "${SERVED_NAME:-Qwen3.8}" --host "$HOST" --port "${PORT:-8080}"
      --tensor-parallel-size "${TP:-4}" --max-model-len "${MAXLEN}"
      --max-num-seqs "$NSEQ" --max-num-batched-tokens "$NBT"
      --gpu-memory-utilization "${UTIL:-$([ "${TP:-4}" = 4 ] && echo 0.96 || echo 0.94)}"
      --reasoning-parser "${REASONING:-qwen3}" --tool-call-parser "${TOOLCALL:-qwen3_coder}" --enable-auto-tool-choice)
# The Nemotron-H omni checkpoint ships its own config/processor classes (configuration_nemotron_h_omni.py and the
# RADIO vision tower behind them), so its config.json carries auto_map entries and vLLM cannot even build the model
# config without this. It belongs to the family, not to the multimodal branch: MM=0 still needs it.
[ "$FAM" = nemotronh ] && ARGS+=(--trust-remote-code)
# G8, measured 2026-12-04 (notes/qwen4-35b-a3b.md). Qwen4-35B-A3B-FP8 ships its chat template ONLY under
# tokenizer-compat/: the top-level tokenizer_config.json names Qwen4Tokenizer behind an auto_map, and the tokenizer
# vLLM actually builds with no remote code (TokenizersBackend) carries no template of its own. The engine starts,
# /v1/completions answers correctly (17*23 -> 391), and /v1/chat/completions 400s with "you must provide a chat
# template" -- a silent-until-used hole. Pointing at the pack's own copy closes it: chat answered, and the qwen3
# reasoning parser split its reasoning tokens out. tools/qwen4moe-shim.py links tokenizer-compat/, so this path
# resolves for a composed dir too. CHAT_TEMPLATE=<path> overrides; CHAT_TEMPLATE=none passes no flag.
if [ "$FAM" = qwen4moe ] && [ -z "${CHAT_TEMPLATE:-}" ] && [ -f "$MODEL/tokenizer-compat/chat_template.jinja" ]; then
  CHAT_TEMPLATE=$MODEL/tokenizer-compat/chat_template.jinja
fi
if [ -n "${CHAT_TEMPLATE:-}" ] && [ "$CHAT_TEMPLATE" != none ]; then
  if [ ! -f "$CHAT_TEMPLATE" ]; then
    echo "r9700: CHAT_TEMPLATE=$CHAT_TEMPLATE is not a file -- refusing to start a serve whose chat path will 400." >&2
    [ "${DRY:-0}" = 1 ] || exit 2
  fi
  ARGS+=(--chat-template "$CHAT_TEMPLATE")
fi
if [ "$MM" = 1 ]; then
  ARGS+=(--limit-mm-per-prompt "{\"image\": ${MM_IMAGE}, \"video\": ${MM_VIDEO}}")
  if [ "$FAM" = nemotronh ]; then
    # Its processor takes no `size` kwarg: the pixel budget is the checkpoint's own (preprocessor_config.json says
    # patch 16 with min_patches 1,024 and max_patches 13,312, so an image arrives as at most 3,328 merged tokens),
    # and passing Qwen's kwargs aborts the launch with a TypeError. MM_MAX_PIX therefore has nothing to set here.
    ARGS+=(--mm-processor-kwargs "{}")
  else
    # videos_kwargs is scoped SEPARATELY from the unscoped `size` above: vLLM reads images through `images_kwargs`
    # (falling back to the unscoped/global size) and video through `videos_kwargs` ONLY
    # (vllm/model_executor/models/qwen3_vl.py::get_max_video_tokens -> merged_mm_kwargs.get("videos_kwargs")),
    # so without this key a video frame is capped by video_preprocessor_config.json's own longest_edge = 25,165,824 px
    # -- 6x the image cap -- and the encoder-cache budget (max(NBT, max tokens per item across ACTIVE tower
    # modalities), vllm/multimodal/encoder_budget.py) is sized off that. Semantics of the video longest_edge: it
    # set to MM_MAX_PIX itself: the REQUEST path (_get_vision_info, modality=video) resizes each frame with
    # max_pixels = longest_edge taken as SPATIAL, so this prices a frame exactly like an image (<= MM_MAX_PIX/1024
    # tokens). NOTE the budget path reads the same number differently -- get_max_video_tokens divides it by
    # temporal_patch_size (=2), "video_max_pixels contains the temporal compression factor" -- so under that reading
    # the reserved per-item estimate is half the request-path worst case; harmless here because the encoder budget is
    # max(NBT, per-item) and NBT=8192 dominates either way. shortest_edge stays at the checkpoint's own 4,096: the
    # image floor (MM_MIN_PIX) is a measured OCR cliff for STILL pictures; upscaling every video frame to 1M px would
    # multiply token cost for nothing.
    ARGS+=(--mm-processor-kwargs "{\"size\": {\"longest_edge\": ${MM_MAX_PIX}, \"shortest_edge\": ${MM_MIN_PIX}}, \"videos_kwargs\": {\"size\": {\"longest_edge\": ${MM_MAX_PIX}, \"shortest_edge\": 4096}}}")
  fi
  [ "${MM_EMBEDS}" = 1 ] && ARGS+=(--enable-mm-embeds)
  ARGS+=(--mm-encoder-tp-mode "${MM_TP_MODE}")
else
  ARGS+=(--language-model-only)
fi
[ "${OFFLOAD_GB:-0}" != 0 ] && ARGS+=(--cpu-offload-gb "$OFFLOAD_GB" --cpu-offload-params experts)
[ -n "${KVDTYPE:-}" ] && ARGS+=(--kv-cache-dtype "$KVDTYPE")
# Gate G19 -- arm kept, but it is a NO-OP on qwen4moe, and the reason is recorded so nobody re-burns a boot on it (2026-12-04).
# This comment originally claimed the wheel resolves mamba_ssm_cache_dtype=auto to the model dtype (bf16), citing
# mamba_utils.py:104-110. That calculator is not the one this family uses. CPU-side on the pinned wheel:
# Qwen4Exp*.get_mamba_state_dtype_from_config -> (torch.bfloat16 conv, torch.float32 state) under "auto", and CacheConfig itself
# resolves "auto" to float32 -- we already run f32. Booting MAMBA_SSM=float32 changed nothing (pool 2,902,889 identical, padding
# 0.76% identical) and the drift was unchanged (MTP=0 4/48 -> 3/48, MTP=1 13/48 -> 12/48 at depth 160). Radiance's
# `state-cache-dtype: f32` is parity with us, not an edge. gdn.py now logs the resolved dtypes at boot so this is never guessed.
# Kept because the flag is real for families that DO use the generic calculator.
[ -n "${MAMBA_SSM:-}" ] && ARGS+=(--mamba-ssm-cache-dtype "$MAMBA_SSM")
[ "$PREFIX_CACHE" = 0 ] && ARGS+=(--no-enable-prefix-caching)
[ "${EAGER:-0}" = 1 ] && ARGS+=(--enforce-eager)
# Gate G11 (greedy reproducibility: bench/greedy_stability.py measures first-token logprobs moving up to 0.4 nats
# between two identical sequential requests at batch 1 with a warm prefix cache) needs an arm set, and every arm is
# one restart. Three of the four knobs already existed and are named here so the window runs them mechanically
# instead of rediscovering them:
#   MTP=0            no drafter at all (see the MTP block below -- it already maps 0/off/none to no spec config)
#   EAGER=1          graphs off: is it a replay / piecewise-capture effect?
#   PREFIX_CACHE=0   no prefix cache: is reading a cached block numerically different from computing one?
# The two that did not exist, and are the reason this line exists:
#   ROUTED=1         ask the engine to return per-token expert ids, so bench/greedy_stability.py can compare the
#                    MoE routing across identical repeats rather than inferring it from the answer. UNMEASURED cost
#                    here -- an extra output tensor per token; treat it as a diagnostic boot, not a production flag.
#   ENGRAM_THP=1     pin the Engram/PLE n-gram table behind transparent huge pages (wheel default is False; its own
#                    docstring says best effort, falling back to ordinary pinned pages, with slower prefault at
#                    startup). Aimed straight at this family's 19.08 GiB pinned table.
#   ENGRAM_DPSH=0/1  force the wheel's `dp_shared_memory` (one copy of the table per node, mapped into every
#                    co-located DP rank). It defaults ON whenever DP>1 and use_thp is off, so this is only needed to
#                    turn it OFF -- and note the wheel refuses use_thp together with it (see the DP pre-flight above).
#   ENGRAM_EADP=1    `embedding_across_dp`: one logical table sharded across TP *and* all DP ranks, so a rank holds
#                    table/(TP*DP) instead of a per-replica copy. The other way to keep DP from costing a second
#                    19 GiB; unlike DPSH it needs no /dev/shm, at the cost of a lookup that can reach across ranks.
# All three end up in ONE --engram-config JSON, built below so they compose instead of overwriting each other.
[ "${ROUTED:-0}" = 1 ] && ARGS+=(--enable-return-routed-experts)
ENGRAM_KEYS=()
if [ -n "${ENGRAM_THP:-}" ] && [ "$ENGRAM_THP" != 0 ]; then
  ENGRAM_KEYS+=("\"use_thp\": true")
fi
if [ -n "${ENGRAM_DPSH:-}" ]; then
  [ "$ENGRAM_DPSH" = 0 ] && ENGRAM_KEYS+=("\"dp_shared_memory\": false") || ENGRAM_KEYS+=("\"dp_shared_memory\": true")
fi
if [ -n "${ENGRAM_EADP:-}" ] && [ "$ENGRAM_EADP" != 0 ]; then
  ENGRAM_KEYS+=("\"embedding_across_dp\": true")
fi
if [ "${#ENGRAM_KEYS[@]}" -gt 0 ]; then
  # One flag, composed keys: three separate --engram-config arguments would each replace the previous one, so the
  # last knob typed would silently win. None of the values below contains a comma, which is what makes this join safe.
  _ek="$(printf '%s,' "${ENGRAM_KEYS[@]}")"; _ek="${_ek%,}"; _ek="${_ek//,/, }"
  ARGS+=(--engram-config "{${_ek}}")
fi
# DP is only passed when asked for: a default launch must keep the exact command line it has always had
# (tests/test_qwen4moe_shim.py checks both halves of that).
[ "${DP:-1}" -gt 1 ] && ARGS+=(--data-parallel-size "$DP")
# The committed-token clamp: what it is and why this number are the knob's comment above. This flag is the one
# whose value reaches get_max_tokens as override_max_tokens -- the min() that makes it a CLAMP rather than a
# suggestion -- which is why it is --override-generation-config and not --generation-config here.
[ "${MAX_NEW_TOKENS:-0}" != 0 ] && ARGS+=(--override-generation-config "{\"max_new_tokens\": ${MAX_NEW_TOKENS}}")
# Draft depth, measured 2026-11-01 on this box (fresh instances, 3 x 300-token @32 samples each side, plus ITL):
#   MTP=2: @32 1,762 / 1,538 / 1,750 -> median 1,755 aggregate at 57.6 tok/s a stream; @16 1,265 / 83.4;
#          median ITL 13.0 ms (1 stream), 20.8 (8), 37.1 (32); single-stream 179.8 tok/s; GSM8K 98/100, needles 3/3
#   MTP=3: @32 1,385 / 1,488 / 1,509 -> median 1,488 at 48.8 a stream; @16 1,202 / 80.7;
#          median ITL 14.0 / 23.4 / 49.8 ms; single-stream 197.6 tok/s; GSM8K 97/100, needles 3/3
# So 2 wins everything except one-stream latency: +18% aggregate and +18% per-stream at 32 in flight, ITL at 32
# down 26%, and it frees 10,922 KV tokens (491,520 -> 502,442). It costs ~9% of single-stream decode (197.6 ->
# 179.8; bench.py's decode-only metric reads 180.1 -> 170.4). The mechanism is the row budget: a decode step runs
# NSEQ x (MTP+1) rows -- 128 at MTP=3, 96 at MTP=2 -- while the third draft row only adds ~0.3 accepted tokens a
# step (2.54 -> 2.21 accepted at conc 1). Above ~16 streams the four cards are sitting on the ~300 W envelope, so
# those 32 rows a step are exactly what is scarce. MTP=3 is the better choice for a single interactive stream:
# MTP=3 bash serve/native.sh.
MTP=${MTP:-2}
# Gate G22 (notes/qwen4-35b-a3b.md). The drafter upstream receipts show actually scaling on this architecture is
# DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, 395M bf16, 5 GQA layers, block 8 = anchor + 7 proposals), and this wheel
# ships its loader (`DFlash2DraftModel` -> `qwen3_dflash2`, Triton speculator, dispatched by the V2 runner we already
# use). Stock refused it at config time -- "Qwen4Exp speculative decoding supports only its native MTP checkpoint and
# linear n-gram proposers" (model_executor/models/config.py:951) -- and behind that allowlist the target has to emit the
# HyperConnection aux hidden states the drafter was trained on, which upstream (#66787) implements in
# `qwen4_exp/nvidia/model.py` only while we run `qwen4_exp/amd/model.py`. Since 2026-12-05 the plugin carries both
# halves: `r9700_vllm/spec/dflash_allowlist.py` (admits the method; the CPU probe now clears config) and
# `r9700_vllm/spec/dflash_target.py` (the AMD-side aux capture: the HC-stream mean at the layer entry, handed back in the
# drafter pack's concat order). Nothing here has been BOOTED yet -- the first boot is G22 S2 -- and
# `tests/test_dflash2_support.py` plus `tests/test_aux_capture.py` fail on purpose if upstream lands the same thing or
# moves the wall.
# MTP=0 (also accepted: off, none) means no drafter at all. vLLM rejects num_speculative_tokens=0, so until now
# there was no way to ask for it -- and what it is worth switching off for is a correctness question, not a speed
# one. Upstream carries open reports of MTP turning generation into a repetition loop on hybrid/PLE models:
# "correct first token, garbage from the second", draft acceptance collapsing, finish_reason=length on a loop
# (vllm#55357, the same qwen4_exp family; vllm#52475 with a quantized KV cache; their own control is "no
# speculation: 0/46 corrupted"). Same fingerprint seen here reading text out of a picture -- see notes/
# multimodal-input.md. Costs ~18% of aggregate decode at 32 streams; it is a diagnosis knob, not a default.
case "${MTP,,}" in 0|off|none) MTP= ;; esac
[ -n "$MTP" ] && ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP${SPEC_EXTRA:+, $SPEC_EXTRA}}")
# DFLASH=<dir> asks for the DFlash2 drafter instead of MTP (gate G22). DFLASH_N is the pack's block minus one: it ships
# block_size 8 = 1 anchor + 7 proposals. PixelML's own measurement is that N=5 is the fastest even though N=7 accepts
# more per step, so the default follows the pack and the cheaper arm is one flag away: DFLASH_N=5.
DFLASH=${DFLASH:-}
: ${DFLASH_N:=7}
if [ -n "$DFLASH" ]; then
  if [ -n "$MTP" ]; then
    echo "REFUSE DFLASH=$DFLASH and MTP=$MTP: one drafter at a time -- drop the drafter with MTP=0." >&2
    exit 2
  fi
  if [ ! -f "$DFLASH/config.json" ]; then
    echo "REFUSE DFLASH=$DFLASH has no config.json; point it at a DFlash2 drafter directory:" >&2
    echo "  DFLASH=\$HOME/models/Qwen4-35B-A3B-Dflash2 bash serve/native.sh" >&2
    exit 2
  fi
  # Measured on the box 2026-12-05, not stylistic: with the drafter left to its own default backend the boot dies at
  # KV-layout negotiation -- "No KV cache layout satisfies every supported set: [['BLNHC', 'BLHNC'], ['LHBNC',
  # 'LBHNC']]" (target QSA declares BLNHC/BLHNC in qsa_cache.py; ROCM_ATTN declares LHBNC/LBHNC). TRITON_ATTN declares
  # no layouts (base returns None = any layout works), so the intersection becomes QSA's own pair. Overridable: pass
  # your own attention_backend in SPEC_EXTRA.
  case "${SPEC_EXTRA:-}" in
    *attention_backend*) ;;
    *) SPEC_EXTRA='"attention_backend": "TRITON_ATTN"' ;;
  esac
  ARGS+=(--speculative-config "{\"method\": \"dflash\", \"model\": \"$DFLASH\", \"num_speculative_tokens\": $DFLASH_N${SPEC_EXTRA:+, $SPEC_EXTRA}}")
  if [ "${EAGER:-0}" != 1 ]; then
    echo "NOTE  DFLASH with graphs on: the aux capture appends to a Python dict inside the compiled region, which" >&2
    echo "      dynamo may graph-break or reorder. Run the first arm EAGER=1 (gate G22 S1/S2); a graphs arm is a" >&2
    echo "      measurement, not an assumption -- re-check the KV pool and graph pool against production's 2,899,840." >&2
  fi
fi
[ -n "${ATTN:-}" ] && ARGS+=(--attention-backend "$ATTN")
CC=()
# Each size also costs HOST memory: 1.2-2.1 GB a size, doubled when adapters are pinned (§13e). Read the family's
# own default above for this box's list.
: ${CGSIZES:=1,2,4,8,16,24,32,40,48,64,96,128,192,256}   # graphs for prefill chunks <= 256 (serve/flashnext.sh)
# The decode batch is NSEQ x (MTP+1) rows, and a shape that is not captured runs padded to the next size: at NSEQ=8
# MTP=4 that is 40 rows padded to 48, 20% of every GEMM in the step thrown away. Measured on Super VL 120B
# (notes/nemotron-super-vl.md): adding 40 to the list moved an 8-stream wave from 262-272 to 306-328 tok/s on stock
# kernels, and 475-479 -> 523-559 with the plugin's. Keep the list covering streams x (MTP+1) for whatever this box
# actually serves; the cost is one more captured graph (~0.15 GiB of graph pool a card).
[ -n "${CGSIZES:-}" ] && CC+=("\"cudagraph_capture_sizes\": [$CGSIZES], \"max_cudagraph_capture_size\": ${CGSIZES##*,}")
[ ${#CC[@]} -gt 0 ] && ARGS+=(--compilation-config "{$(IFS=,; echo "${CC[*]}")}")

# R9K_DENSE_MXFP4 changes weight dtypes AFTER load (r9700_vllm/dense.py::quantize_after_load swaps linears onto
# packed MXFP4 parameters), and vLLM's standalone AOT compile cache does not know that happened: its key covers the
# model, the shapes and the rank, not which modules carry a quant method. Measured 2026-12-08 -- the dense arm loaded
# the SAME artifact hash as production (torch_aot_compile/0ffa2afb...), i.e. a graph compiled against bf16 weights,
# and died in profile_run's dummy pass on `assert_size_stride(arg9_1, (3072, 2048), ...)` -- the per-rank merged GDN
# in_proj_qkvz ([8192+4096]/TP4 = 3072 rows x K=2048) handed a packed tensor where the cached graph wanted bf16.
# So: an arm that repacks weights must not read another arm's compiled graph. VLLM_DISABLE_COMPILE_CACHE=1 is the
# switch (vllm/compilation/decorators.py gates _try_load_aot_compiled_fn on it, and save_aot_compiled_function on
# the same flag, so nothing of this arm's is written back into production's cache either). Cost is one cold compile.
if [ -n "${R9K_DENSE_MXFP4:-}" ] && [ "${VLLM_DISABLE_COMPILE_CACHE:-0}" != 1 ]; then
  export VLLM_DISABLE_COMPILE_CACHE=1
  echo "r9700: R9K_DENSE_MXFP4 set -> VLLM_DISABLE_COMPILE_CACHE=1 for this launch (the AOT cache key ignores"
  echo "       post-load dtype swaps; reusing production's graph crashes at profile_run -- measured 2026-12-08)"
fi

# LoRA injection (education line -- notes/lora-injection.md). LORA=1 turns the route on with no static adapters
# (hot-mount only); LORA_MODULES=names=paths pins adapters at boot. Both are stock vLLM flags; the one piece the
# flags do NOT carry is the router gate for POST /v1/load_lora_adapter -- vllm/entrypoints/serve/lora/api_router.py
# only attaches that router when VLLM_ALLOW_RUNTIME_LORA_UPDATING=1, and the process environment a serve inherits
# is not something the caller's shell guarantees (the education harness passes it explicitly for the same reason).
# Exported HERE so both the exec line and the recipe's env snapshot see it. Request convention after mount:
# model=<lora_name> -- the adapter registers under its own name, never base:lora_name (that 404s).
#
#   LORA=1 LORA_MODULES=course_s32=/home/jiulu/models/lora/s32 GPUS=0 TP=1 PORT=8181 bash serve/native.sh
#   LORAS=2 LORARANK=64 LORACPU=2  the defaults; the caps are the education eval harness's own (its --max-loras 2
#   --max-lora-rank 64 --max-cpu-loras 2 line in KnowledgeLora/run_eval.py) -- rank 32 adapters fit the 64 cap.
#
# THREE KNOBS, BECAUSE THE THREE NUMBERS ARE NOT THE SAME NUMBER. LORAS is how many adapters can be RESIDENT (one
# slot each, in the punica stacks); LORACPU is how many the host keeps, i.e. how many a request can warm up to reach
# without an eviction; LORARANK is the ceiling every adapter is padded to, and each adapter is charged its own rank,
# not the ceiling -- measured, TP4 against production's 7.85 GiB baseline: (1,32) = 4.22 GiB, (2,64) = 16.86 GiB,
# ratio 4.00 = (2*64)/(1*32). So a second book at rank 32 costs 4.22 GiB of card, and per BOOK the host half is the
# cheap half: ~/models/lora/q4m32_shim/adapter_model.safetensors is 76,755,704 B (73.2 MiB) at r=32. That is why
# LORACPU defaults to LORAS, and the measurement is why it is not above it. It may never be BELOW LORAS:
# vllm/config/lora.py:121-126 raises "max_cpu_loras (2) must be >= max_loras (4)" at boot, so a smaller pool is not a
# saving, it is a refusal. Above LORAS it was a CREEP: tools/reload_ladder.sh, TP4 with two books, production down,
# 2026-12-13 (notes/lora-injection.md §13) -- at LORACPU=4 every unload/load/hit cycle grew Shmem (+195MB, +288MB,
# +5MB) until the THIRD cycle of the same book answered 500 and VllmWorker-1 died; at LORACPU=2, 36 steps (6 cycles
# per book) left Shmem FLAT at 77595MB with MemAvailable never below 755MB, PASS on both books. The boot's own
# 77.5GB of Shmem moves with neither setting -- 77552MB at LORACPU=4, 77137MB at LORACPU=2 -- so the pool is what a
# RELOAD spends, not what the engine costs, and serve/serve.sh:55 had the right number all along (LORACPU:=2).
#
# LORASHARD=1 adds --fully-sharded-loras (vllm/config/lora.py:37, default False; engine/arg_utils.py:1589). It
# divides the rank across TP, so the LoRA bytes divide too: (2,64) at TP4 is 16.86/4 = 4.21 GiB, the SAME as (1,32)
# unsharded, because (2*64)/4 = 32 units. Two caveats, both read off the wheel and not guessed: it is mutually
# exclusive with VLLM_LORA_ENABLE_DUAL_STREAM, which vllm/config/lora.py:129-134 turns OFF when both are set; and
# upstream says TRITON is the MoE path that supports it (vllm-project/vllm#61286, fix #61301 -- the TRT-LLM LoRA path
# asserts "add_inputs=False is only supported when fully_sharded=False" at profile_run). This box runs Triton/punica.
: ${LORAS:=2}; : ${LORARANK:=64}; : ${LORACPU:=2}; : ${LORASHARD:=0}
if [ "${LORA:-0}" = 1 ] || [ -n "${LORA_MODULES:-}" ]; then
  ARGS+=(--enable-lora --max-loras "$LORAS" --max-lora-rank "$LORARANK" --max-cpu-loras "$LORACPU")
  [ "$LORASHARD" = 1 ] && ARGS+=(--fully-sharded-loras)
  if [ -n "${LORA_MODULES:-}" ]; then
    # One --lora-modules flag, space-separated name=path entries (vllm's LoRAModulePath parser).
    _LM_OK=1; _LM_VALUES=()
    IFS=, read -r -a _LM_LIST <<< "$LORA_MODULES"
    for _m in "${_LM_LIST[@]}"; do
      [ -z "$_m" ] && continue
      case "$_m" in *=*) ;; *) echo "refusing: LORA_MODULES entry '$_m' has no name=path" >&2; _LM_OK=0 ;; esac
      _p=${_m#*=}
      if [ ! -d "$_p" ]; then
        echo "refusing: adapter path '$_p' (entry '$_m') is not a directory on this box" >&2; _LM_OK=0
      fi
      _LM_VALUES+=("$_m")
    done
    if [ "$_LM_OK" != 1 ] && [ "${DRY:-0}" != 1 ]; then exit 2; fi
    [ "${#_LM_VALUES[@]}" -gt 0 ] && ARGS+=(--lora-modules "${_LM_VALUES[@]}")
    # How many books a launch can hold at once, said where the books are named. Pinning more adapters than LORAS is
    # not an error -- all of them register, and requests name any of them (model=<lora_name>) -- but only LORAS can be
    # resident simultaneously, and the rest arrive when one is evicted. That is a scheduling fact a reader of the
    # launch line cannot see, so it is printed rather than left to be discovered by a slow first request.
    if [ "${#_LM_VALUES[@]}" -gt "$LORAS" ]; then
      echo "r9700: note -- LORA_MODULES pins ${#_LM_VALUES[@]} adapters into --max-loras $LORAS slots: all register,"
      echo "       at most $LORAS are resident at once; the rest wait for an eviction (scheduler.py:941-950 skips a"
      echo "       request rather than admitting it past the cap)."
    fi
    _LMNAMES=$(IFS=,; echo "${_LM_VALUES[*]%%=*}" | sed 's/,/, /g')
    _LMN=${#_LM_VALUES[@]}
  else
    _LMN=0
  fi
  export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
  # The recipe's LoRA face: what the flags carry, which adapters were pinned at boot, and the env name the
  # hot-mount router is gated on -- so a recipe file answers what the engine's measured config does not.
  LORA_REC=$(printf '{"enable_lora": true, "max_loras": %d, "max_lora_rank": %d, "max_cpu_loras": %d, "fully_sharded": %s, "boot_modules": [%s], "boot_module_count": %d, "hot_mount": "VLLM_ALLOW_RUNTIME_LORA_UPDATING=1, requests use model=<lora_name>"}' \
    "$LORAS" "$LORARANK" "$LORACPU" "$([ "$LORASHARD" = 1 ] && echo true || echo false)" "${_LMNAMES:+$(printf '"%s",' ${_LM_VALUES[*]%%=*} | sed 's/,$//')}" "$_LMN")
  echo "r9700: LoRA on -- enable-lora, max_loras=$LORAS max_lora_rank=$LORARANK max_cpu_loras=$LORACPU fully_sharded=$LORASHARD, hot-mount route live${LORA_MODULES:+, boot modules: ${_LM_VALUES[*]}}"
  echo "       requests address an adapter as model=<lora_name>; unload with POST /v1/unload_lora_adapter"
else
  LORA_REC='{"enable_lora": false}'
fi

# PROF=1: attach the torch profiler so POST /start_profile + /stop_profile exist (bench/weight_bytes.py needs them;
# without this flag that route is not registered at all and it gets a 404 -- measured 2026-12-07 on the production
# serve, which is why its weight_bytes rows failed with no receipt while depth_curve and probe32 came back fine).
# serve/serve.sh has carried this since the container days; the native path had no equivalent, so every trace on
# this box went through a hand-typed EXTRA= that nothing recorded. Same flag, same default dir.
#
# Two things about it are NOT obvious and both cost a window to learn:
#   1. /start_profile's body CANNOT move the output directory. vllm/entrypoints/serve/profile/api_router.py's
#      StartProfileRequest is `extra="ignore"` and carries only profile_prefix/delay_iterations/max_iterations, so
#      weight_bytes.py posting {"output_dir": ...} has that key silently dropped and the trace lands in whatever
#      torch_profiler_dir says HERE. Run the reader with PROF_DIR=<this dir> or it globs an empty directory.
#   2. Do not narrow torch_profiler_activities on this box. The default (CPU+CUDA, vllm/profiler/wrapper.py's
#      _DEFAULT_TORCH_PROFILER_ACTIVITIES for device_type "cuda", which is what ROCm reports) is the shape that has
#      produced traces here before -- notes/glm53.md's eight-rank decode breakdown. The narrowed form
#      ["CUDA"] is documented as FATAL on this hardware: notes/nemotron-super-vl.md records it starting cleanly
#      ("Profiler started.") and then the workers stopping all progress until EngineCore dies on a sample_tokens
#      RPC timeout with an empty trace directory. PROFACT= exists to reproduce that mistake on purpose, not to use.
: ${PROFDIR:=$HOME/wb-prof}
if [ "${PROF:-0}" = 1 ]; then
  mkdir -p "$PROFDIR"
  ARGS+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROFDIR\", \"torch_profiler_with_stack\": ${PROFSTACK:-false}, \"torch_profiler_use_gzip\": false${PROFACT:+, \"torch_profiler_activities\": [\"$PROFACT\"]}}")
  echo "r9700: PROF=1 -> torch profiler on $PROFDIR (POST /start_profile is live; read it with PROF_DIR=$PROFDIR)"
fi

# WEBUI=1: the Monitor/About pages on this same host at PORT+1 (serve/webui.py; notes/webui.md). observe mode
# by default -- it only GETs /health, /v1/models and /metrics, so the launch itself is untouched -- plus this
# launch's recipe as a meta file, which is what the About page shows as the recipe. Started before vllm is up
# on purpose: the sidecar says "engine unreachable" until it answers, rather than dying with the launch.
#
# WEBUI=same: the same pages INSIDE this serve, on its own port, from serve/plugin (an endpoint plugin for the
# routes and a stat-logger plugin for the per-request records). Cheaper and richer: /metrics comes from this
# process's own registry instead of a socket, and every finished request carries the engine's own
# queued/prefill/decode split instead of a window mean. It costs two things a route cannot invent: the pages
# die with the launch, and no request TEXT is ever seen (the engine reports tokens and timings, not bodies).
# Needs the plugin installed in $VENV: pip install -e serve/plugin. Needs one API server: with
# --api-server-count N>1 each server has its own registry, its own poller and its own request ring.
if [ "${WEBUI:-0}" = 1 ] || [ "${WEBUI:-}" = same ]; then
  # The recipe file is named after the port the PAGES are served on, which is PORT+1 for the sidecar and
  # PORT itself for WEBUI=same: the plugin reads the file the launch wrote, and there is no second port in
  # merged mode for WEBUI_PORT to mean. Naming it after PORT+1 in both modes is how the merged About page
  # lost its "how this box was launched" card: written to -8081.json, read from -8080.json.
  #
  # And WEBUI_PORT must not be allowed to undo that, because this box's machine-local file carries a real
  # WEBUI_PORT (8181, the standalone page's port -- notes/webui.md) and a WEBUI=same relaunch honoured it on
  # 2026-11-16: the launch then journalled requests-8181.jsonl while the standalone page was told to attach
  # requests-8180.jsonl. The gauges stayed live and the front door's request list froze at the moment of the
  # restart -- the exact hole the journal-follow work closed, reopened through a NAME. In merged mode naming
  # therefore follows the serve's own port whatever the environment says, and the launch says so out loud.
  if [ "${WEBUI:-}" = same ]; then
    if [ -n "${WEBUI_PORT:-}" ] && [ "$WEBUI_PORT" != "${PORT:-8080}" ]; then
      echo "  note: WEBUI_PORT=$WEBUI_PORT ignored -- WEBUI=same has no second port. The pages, the recipe file"
      echo "        and the request journal all take the serve's own port ${PORT:-8080}."
    fi
    WPORT=${PORT:-8080}
  else
    WPORT=$(r9k_port MONITOR)
  fi
  META=${WEBUI_META:-$HOME/r9700-web-meta-$WPORT.json}
  D="$(dirname "$(realpath "$0")")"
  VER=$($VENV/bin/python -c "import importlib.metadata as m; print('native vllm '+m.version('vllm'))" 2>/dev/null \
        || echo "native")
  # DRY must not write anything, including this file. It bit on 2026-11-04: a DRY=1 WEBUI=same run meant to read back
  # the launch line overwrote the recipe of the engine that was actually running, so the About page of a cache-off
  # serve described a cache-on launch, and tools/recipe-check.py's meta-vs-engine agreement became a lie until a
  # restart. METAONLY=1 is the deliberate version of the same thing: refresh the recipe file for a launch that is
  # already up (or was started by hand) without starting anything.
  if [ "${DRY:-0}" != 1 ]; then
    META=$META bash "$D/webmeta.sh" venv="$VENV" model="$MODEL" served_name="${SERVED_NAME:-Qwen3.8}" \
      gpus="${GPUS:-0,1,2,3}" tp="${TP:-4}" maxlen="$MAXLEN" nseq="$NSEQ" nbt="$NBT" \
      reasoning="${REASONING:-qwen3}" toolcall="${TOOLCALL:-qwen3_coder}" \
      util="${UTIL:-$([ "${TP:-4}" = 4 ] && echo 0.96 || echo 0.94)}" offload_gb="${OFFLOAD_GB:-0}" \
      kvdtype="${KVDTYPE:-}" mtp="$MTP" attn="${ATTN:-}" cg_sizes="${CGSIZES:-}" prefix_cache="$PREFIX_CACHE" \
      max_new_tokens="$MAX_NEW_TOKENS" host="$HOST" \
      eager="${EAGER:-0}" log="$LOG" fold="${R9K_FOLD:-1}" ar_quant="${R9K_AR_QUANT:-1}" hc_fp8="${R9K_HC_FP8:-r9k}" \
      hc_fp8_decode="${R9K_HC_FP8_DECODE:-1}" fp8_block="${R9K_FP8_BLOCK:-block}" fp8_qa="${R9K_FP8_QA:-1}" \
      target_lmhead="${R9K_TARGET_LMHEAD:-mxfp4}" draft_lmhead="${R9K_DRAFT_LMHEAD:-mxfp4}" \
      mtp_quant_rows="${R9K_MTP_QUANT_ROWS:-}" mm="$MM" \
      mm_default="$MM_DEFAULT" \
      mm_effective="$([ "$MM" = 1 ] && echo "on" || echo "off")" \
      mm_image="$([ "$MM" = 1 ] && echo "$MM_IMAGE" || echo 0)" \
      mm_video="$([ "$MM" = 1 ] && echo "$MM_VIDEO" || echo 0)" \
      mm_max_pix="$([ "$MM" = 1 ] && echo "$MM_MAX_PIX" || echo 0)" \
      mm_min_pix="$([ "$MM" = 1 ] && echo "$MM_MIN_PIX" || echo 0)" \
      mm_max_tok="$([ "$MM" = 1 ] && echo "$((MM_MAX_PIX / 1024))" || echo 0)" \
      mm_if_on="MM_IMAGE=${MM_IMAGE} MM_VIDEO=${MM_VIDEO} MM_MAX_PIX=${MM_MAX_PIX} MM_MIN_PIX=${MM_MIN_PIX} MM_EMBEDS=${MM_EMBEDS} MM_TP_MODE=${MM_TP_MODE}" \
      mm_limits="$([ "$MM" = 1 ] && echo "image ${MM_IMAGE}, video ${MM_VIDEO}, ${MM_MAX_PIX} px (~$((MM_MAX_PIX / 1024)) tokens) shared by one turn, each picture at least ${MM_MIN_PIX} px (~$((MM_MIN_PIX / 1024)) tokens)" \
                     || echo "image 0, video 0 (--language-model-only)")" \
      lora="$LORA_REC" \
      env="$(r9k_env_json)" extra="${EXTRA:-}"
  fi
  if [ "${DRY:-0}" = 1 ] || [ "${METAONLY:-0}" = 1 ]; then
    [ "${DRY:-0}" = 1 ] && echo "  recipe file NOT written (preview): $META"
    if [ "${METAONLY:-0}" = 1 ]; then echo "  recipe file refreshed for the launch that is running, nothing started: $META"; exit 0; fi
  fi
  if [ "${WEBUI:-}" = same ]; then
    D="$(dirname "$(realpath "$0")")"
    if ! "$VENV/bin/python" -c 'import sys; from importlib.metadata import entry_points
sys.exit(0 if any(e.name == "r9700_webui" for e in entry_points(group="vllm.endpoint_plugins")) else 1)'; then
      echo "WARN WEBUI=same: the monitor plugin is not installed in $VENV; starting WITHOUT the pages."
      echo "WARN   install it with:  $VENV/bin/pip install -e $D/plugin   (or run ./setup.sh)"
    else
      # VLLM_PLUGINS is a STRICT allowlist, not an "also load these" list. Naming only ours silently
      # disables this repo's own r9700 plugin -- the compressed-tensors scheme for this checkpoint -- and
      # the engine dies four minutes into the load with NotImplementedError on in_proj_qkvz. Build it from
      # what is discoverable (serve/webui-plugins.py), never by hand.
      PLG=$("$VENV/bin/python" "$D/webui-plugins.py" --require r9700 --quiet)
      VLLM_PLUGINS=$PLG; export VLLM_PLUGINS
      export WEBUI_META=$META                                  # the About page's recipe file
      # The request journal, on by default with the pages: this box hard resets without a shutdown record, and
      # the engine's request list dies with the launch, so the rows describing what it was doing at the moment
      # of death are worth more than the memory it costs. ~0.5 kB per finished request, fsynced once each.
      JOURNAL=${R9700_WEBUI_JOURNAL:-$HOME/logs/requests-$WPORT.jsonl}
      mkdir -p "$(dirname "$JOURNAL")"; export R9700_WEBUI_JOURNAL=$JOURNAL
      echo "  request journal: $JOURNAL (the list survives a restart or a reset)"
      echo "Monitor and About pages on http://127.0.0.1:${PORT:-8080}/monitor (inside the serve itself)"
      echo "  VLLM_PLUGINS=$VLLM_PLUGINS"
      echo "  recipe file the About page reads: $META"
    fi
  else
    # A preview writes nothing and starts nothing: the sidecar stays down for DRY and METAONLY too, or a DRY run
    # meant to read the launch line would occupy PORT+1 and the next real launch would find the port taken.
    if [ "${DRY:-0}" != 1 ] && [ "${METAONLY:-0}" != 1 ]; then
      WEBUI_PORT=$WPORT UPSTREAM=http://127.0.0.1:${PORT:-8080} META=$META VERSION="$VER" \
      JOURNAL=${JOURNAL:-$HOME/logs/requests-$WPORT.jsonl} bash "$D/webui.sh"
    fi
  fi
fi
[ "${DRY:-0}" = 1 ] && { echo "launch: $VENV/bin/vllm serve $MODEL ${ARGS[*]} $EXTRA"; exit 0; }

# The CPU sidecar group, brought up AFTER the engine reaches serving (serve/cpu-sidecars.md). This script ends in
# `exec vllm serve`, so nothing started below this line could come after the engine -- hence a detached waiter
# (serve/lib/after-up.sh) that polls /health itself instead of an ordered call. Only setup.py's step e used to do
# this, which is why a hand launch came up with the engine and the Monitor page and no embed/rerank/perception.
AU_D="$(dirname "$(realpath "$0")")"
AFTER_UP_LABEL=${AFTER_UP_LABEL:-native-$WPORT} bash "$AU_D/lib/after-up.sh" "${AFTER_UP_LABEL:-native-$WPORT}"

echo "launch: $VENV/bin/vllm serve $MODEL ${ARGS[*]} $EXTRA  (log: $LOG)"
exec "$VENV/bin/vllm" serve "$MODEL" "${ARGS[@]}" $EXTRA
