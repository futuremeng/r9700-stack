#!/bin/bash
# Qwen3.8-Flash-Next GPTQ on STOCK vLLM (ROCm 10 nightly image) + the r9700_vllm plugin, 2x R9700 TP2.
# Experts in pinned host memory (stock --cpu-offload-params) + the plugin's device LRU expert cache, PLE int6
# table in pinned host, bf16 KV (stock QSA), MTP via the plugin's allowlist patch.
# Knobs: MODEL (path inside the container, /models/...), OFFLOAD_GB (per rank, 0 = none), MAXLEN, EAGER=1, KVDTYPE=fp8, MTP=n, DRAFT=/models/x SPEC=n, ATTN=, DRAFT_ATTN=, KVMEM=GiB, CHAT_TEMPLATE=, SPEC_EXTRA=, UTIL, NBT, NSEQ, P2P=1, HWQ=, MWAITX=, CGMODE=, OVERLAYS=..., EXTRA="...",
#   GPUS=0,1 (HIP ordinals), TP=2 (4 = our N-rank P2P all-reduce with cutoffs calibrated at launch, comm/calibrate.py, RCCL above; R9K_ARN=0 for RCCL only), PORT=8080, NAME=vllmstock (two servers
#   side by side need distinct GPUS/PORT/NAME), SERVED_NAME=Qwen3.8 (the model name the API serves), DOCKER_ARGS="-e NCCL_DEBUG=INFO ..." (extra docker run args),
#   WEBUI=1 (the Monitor/About sidecar on PORT+1, with this launch's recipe: serve/webui.sh; nothing in the
#   serve itself changes),
# plus every R9K_* plugin knob (forwarded). WRAP=rocprof / PROF=1 for profiling.
IMG=${IMG:-r9700/vllm:dev}
REPO=${REPO:-$HOME/r9700-build/repo}
# HSA_ENABLE_IPC_MODE_LEGACY=0: the nightly image sets =1, which makes hipIpcGetMemHandle fail ("invalid argument")
# on this box -> no RCCL P2P -> SHM transport, whose proxy round-trips cost ~1-2 ms per all-reduce inside HIP graphs
# (130 ms/step with 99 all-reduces). tcclaviger's image runs =0.
MNT=(-v $REPO:/opt/r9700)
# Host-topology overlays (NOT the product; binary replacements for specific broken hosts). OVERLAYS=a,b sources
# overlay/<name>/overlay.sh, which appends to MNT. VM100 on the .100 PLX box needs OVERLAYS=emulated-switch.
for o in ${OVERLAYS//,/ }; do
  f=$REPO/overlay/$o/overlay.sh; [ -f "$f" ] || f=$(dirname "$(realpath "$0")")/../overlay/$o/overlay.sh
  [ -f "$f" ] || { echo "unknown overlay $o" >&2; exit 1; }
  source "$f" || exit 1
done
[ "${P2P:-1}" = 1 ] && MNT+=(-e NCCL_PROTO=Simple) || MNT+=(-e NCCL_P2P_DISABLE=1)
# (re)build libr9k.so into the mounted repo when missing or older than any kernel source
SO=$REPO/r9700_vllm/kernels/libr9k.so
if [ ! -f $SO ] || [ -n "$(find $REPO/kernels -name '*.hip' -newer $SO)" ]; then
  sudo docker run --rm --entrypoint bash -v $REPO:/opt/r9700 $IMG -c \
    "cd /opt/r9700/kernels && ./build.sh && cp libr9k.so /opt/r9700/r9700_vllm/kernels/" || exit 1
fi
# torch.compile/AOT cache per plugin configuration: vLLM's cache key does not see R9K_* knobs, and a graph traced
# with different weight layouts fails at runtime ("wrong number of dimensions").
# The plugin's own source is part of the key too: a code change can change weight layouts under the same knobs.
PSRC=$(find $REPO/r9700_vllm -name '*.py' -print0 | sort -z | xargs -0 cat | md5sum | cut -c1-8)
CKEY=$( (env | grep -E '^(R9K|VLLM)_' | sort; echo "${MTP-3}${MODEL:+ $MODEL}${DRAFT:+ $DRAFT $SPEC $DRAFT_ATTN $SPEC_EXTRA}${ATTN:+ $ATTN} $PSRC") | md5sum | cut -c1-10)
# recommended defaults (VM with >=256 GB RAM): all experts in host memory, LRU cache on every layer, fp8 LM heads
: ${R9K_EXPERT_CACHE_SLOTS:=270}; : ${R9K_TARGET_LMHEAD:=fp8}; : ${R9K_DRAFT_LMHEAD:=fp8}
export R9K_EXPERT_CACHE_SLOTS R9K_TARGET_LMHEAD R9K_DRAFT_LMHEAD
ARGS=()
# LoRA injection (education line -- notes/lora-injection.md): same knobs as serve/native.sh. LORA=1 opens the
# hot-mount route, LORA_MODULES=name=path[,name=path] pins boot adapters. The adapter paths are HOST paths, so
# each gets a read-only mount or the engine inside the container cannot see it; VLLM_ALLOW_RUNTIME_LORA_UPDATING
# is exported before the VLLM_* forwarding loop below picks it up into DOCKER_ARGS. Requests address an adapter
# as model=<lora_name>.
#
# THIS BLOCK SITS ABOVE THE TWO FORWARDING LOOPS ON PURPOSE, and it did not until 2026-12-11. It arrived below
# them -- the loops are at what was lines 40-42, the block at 44-68 -- so `export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`
# ran AFTER the loop had already copied every VLLM_* name into MNT. Measured by replaying those exact lines in their
# own order: MNT carried 0 entries for that name while the shell's own environment had it set to 1, and moving the
# block above the loops makes it 1. The failure is silent and half-shaped: --enable-lora and the caps DO reach the
# container (they are ARGS, assembled later), so the serve comes up with LoRA enabled and no router for it --
# vllm/entrypoints/serve/lora/api_router.py only attaches POST /v1/load_lora_adapter when that variable is set in
# the process, so every hot mount 404s inside a container whose flags say otherwise. serve/native.sh never had this:
# its export precedes the exec line and the child inherits. tests/test_lora_injection.py holds the order.
: ${LORAS:=2}; : ${LORARANK:=64}; : ${LORACPU:=2}
if [ "${LORA:-0}" = 1 ] || [ -n "${LORA_MODULES:-}" ]; then
  ARGS+=(--enable-lora --max-loras "$LORAS" --max-lora-rank "$LORARANK" --max-cpu-loras "$LORACPU")
  if [ -n "${LORA_MODULES:-}" ]; then
    _LM_VALUES=()
    IFS=, read -r -a _LM_LIST <<< "$LORA_MODULES"
    for _m in "${_LM_LIST[@]}"; do
      [ -z "$_m" ] && continue
      case "$_m" in *=*) ;; *) echo "refusing: LORA_MODULES entry '$_m' has no name=path" >&2; [ "${DRYRUN:-0}" = 1 ] || exit 2 ;; esac
      _p=${_m#*=}
      if [ ! -d "$_p" ]; then
        echo "refusing: adapter path '$_p' (entry '$_m') is not a directory on this box" >&2; [ "${DRYRUN:-0}" = 1 ] || exit 2
      fi
      MNT+=(-v "$_p:$_p:ro")
      _LM_VALUES+=("$_m")
    done
    [ ${#_LM_VALUES[@]} -gt 0 ] && ARGS+=(--lora-modules "${_LM_VALUES[@]}")
  fi
  export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
fi
# forward every R9K_* plugin knob from the caller's environment into the container
for v in $(env | grep -o '^R9K_[A-Z0-9_]*'); do MNT+=(-e "$v=${!v}"); done
# and every VLLM_* variable (stock vLLM env knobs, e.g. VLLM_KV_CACHE_LAYOUT)
for v in $(env | grep -o '^VLLM_[A-Z0-9_]*'); do MNT+=(-e "$v=${!v}"); done
# ATTN=<backend> (e.g. TRITON_ATTN) for the target; DRAFT_ATTN=<backend> for a separate drafter (must support
# full cudagraphs or vLLM runs the draft eagerly)
[ -n "$ATTN" ] && ARGS+=(--attention-backend "$ATTN")
# ATTN=CUSTOM routes prefill / mixed batches to libr4d's paged kernels, which need K/V-packed contiguous slots per
# head (LBHNC). Hybrid attention+GDN models otherwise end up slot-major and every prefill falls back to unified
# attention (27B: 36 ms per 4096-token chunk vs 1.4 ms).
[ "$ATTN" = CUSTOM ] && : ${VLLM_KV_CACHE_LAYOUT:=LBHNC} && export VLLM_KV_CACHE_LAYOUT
# CHAT_TEMPLATE=/host/path.jinja: served chat template (mounted read-only). SPEC_EXTRA='"k": v, ...': extra
# speculative-config fields, e.g. '"disable_padded_drafter_batch": true, "draft_sample_method": "greedy"'
# (disable_padded_drafter_batch needs EXTRA=--no-async-scheduling).
# CHAT_TEMPLATE=qwen-fixed: the repo copy of GGZ14's qwen-fixed-v22.3 (see CREDITS.md). On Qwen3.8-27B + DFlash2 it
# raised speculative acceptance 14% vs the checkpoint's template (code 3.34 -> 4.49 tok/step, BetterBench combined
# 153 -> 175 tok/s) and is the template GGZ14 measured at 98% GSM8K.
[ "$CHAT_TEMPLATE" = qwen-fixed ] && CHAT_TEMPLATE=$(dirname "$(realpath "$0")")/templates/qwen-fixed-v22.3.jinja
if [ -n "$CHAT_TEMPLATE" ]; then MNT+=(-v "$CHAT_TEMPLATE:/opt/chat_template.jinja:ro"); ARGS+=(--chat-template /opt/chat_template.jinja); fi
# KVMEM=<GiB>: fixed KV-cache budget instead of the utilization estimate. vLLM's profiling pass underestimates the
# runtime footprint once load-time requantization / merges are on (27B: OOM at the first 1.7k-token prefill with
# util 0.90-0.94; its own log suggests ~9.6 GiB); a fixed budget is exact.
[ -n "$KVMEM" ] && ARGS+=(--kv-cache-memory "$(python3 -c "print(int($KVMEM * 2**30))")")
# OFFLOAD_GB=0: no expert offload (models that fit in VRAM, e.g. the dense 27B checkpoints)
OFFL=(); [ "${OFFLOAD_GB:-34}" != 0 ] && OFFL=(--cpu-offload-gb ${OFFLOAD_GB:-34} --cpu-offload-params experts)
# UTIL: vLLM's --gpu-memory-utilization. 0.94, except TP2 with offloaded experts (Flash-Next on two cards): 0.96,
# which is 28% more KV cache there (121k -> 156k tokens on a restarted launch). Rejected on 2026-10-01 -- it ran
# at 69 MiB free and died -- because of the short-conv prefill allocation fixed in v0.2.2; soaked again 2026-10-02
# (PROGRESS.md): 42 minutes, 313 requests, none failed, 2.2 GiB free on a first launch; on a restarted launch
# 1.2 GiB free at the peak of a 5.7-minute burst (a full soak of that case is still owed). UTIL=0.94 restores.
UTIL=${UTIL:-$([ "${OFFLOAD_GB:-34}" != 0 ] && [ "${TP:-2}" = 2 ] && echo 0.96 || echo 0.94)}
# Images are ON by default here too, with the same numbers serve/native.sh measures (that launcher's
# comment block and notes/multimodal-input.md carry the cost: the vision tower's KV, the ~60 s of extra boot, and
# MM_MAX_PIX bounding what the pictures of ONE TURN cost together, and MM_MIN_PIX a floor under each one. Both
# edges are the model's, measured 2026-11-21: 4,194,304 px = 4,096 image tokens up (past that this checkpoint
# starts repeating what it already wrote -- notes/multimodal-input.md has the 6,878-token row that turned
# 机器学习模型识别 into 机机机机), and 1,048,576 px = 1,024 tokens down (below that a picture arrives as stroke
# soup: 765 tokens reads `i il i il i il i` where 3,062 reads the characters, and a client that resizes pasted
# pictures sends its screenshots in at 450-800). The checkpoint's own shortest_edge, 65,536 px = 64 tokens, is not
# a floor it was trained for. mm_last_turn.py shares the budget ~budget/k when a turn keeps k > 1 oversized
# pictures, so k=4 lands each one at the 1,024-token floor rather than under it. MM=0 is the text-only path; it
# used to be spelled LMONLY=1, and since nothing else in the tree read that name the spelling is gone rather than
# kept as an alias.
# --limit-mm-per-prompt's image count is MM_IMAGE; it applies to the last submitted turn only, which
# r9700_vllm/compat/mm_last_turn.py enforces (history images are dropped, never re-encoded).
: ${MM_DEFAULT:=1}; : ${MM:=$MM_DEFAULT}; : ${MM_IMAGE:=4}; : ${MM_VIDEO:=0}
: ${MM_MAX_PIX:=4194304}; : ${MM_MIN_PIX:=1048576}; : ${MM_EMBEDS:=1}; : ${MM_TP_MODE:=data}
if [ "$MM" = 1 ]; then
  MMARGS=(--limit-mm-per-prompt "{\"image\": ${MM_IMAGE}, \"video\": ${MM_VIDEO}}"
          --mm-processor-kwargs "{\"size\": {\"longest_edge\": ${MM_MAX_PIX}, \"shortest_edge\": ${MM_MIN_PIX}}}")
  [ "${MM_EMBEDS}" = 1 ] && MMARGS+=(--enable-mm-embeds)
  MMARGS+=(--mm-encoder-tp-mode "${MM_TP_MODE}")
else
  MMARGS=(--language-model-only)
fi
# r9700_vllm/compat/mm_last_turn.py: a chat client replays the whole conversation every turn, and stock vLLM then
# re-encodes every earlier picture (and the replay alone can reach --limit-mm-per-prompt and answer 400 on the
# turn that adds a new one). Only the last submitted turn's pictures are processed. R9K_MM_LAST_TURN=0 restores.
# R9K_MM_HISTORY_IMAGE=1 (the default, 2026-11-21) is the exception the same file argues for: when the turn being
# answered carries no picture at all -- the client replayed the screenshot and the user's follow-up is plain text --
# the newest replayed picture stays, because otherwise the model is asked about a picture that is not in its
# context. 0 is the strict rule back.
: ${R9K_MM_LAST_TURN:=1}; : ${R9K_MM_HISTORY_IMAGE:=1}

[ "${EAGER:-0}" = 1 ] && ARGS+=(--enforce-eager)
# KVDTYPE=fp8: fp8 KV cache (vLLM --kv-cache-dtype; unset = "auto" = the model dtype). On GLM-5.3-Flash only the 11 sparse-MLA
# layers hold KV; the gfx1201 path for an fp8 pool is aiter's Triton sparse_mla_fwd (plugin models/glm5next.py), scales 1.0.
[ -n "$KVDTYPE" ] && ARGS+=(--kv-cache-dtype "$KVDTYPE")
# PREFIX_CACHE=0: disable prefix caching. On hybrid (GDN + attention) models prefix caching puts the mamba cache in
# "align" mode, and the scheduler then aligns every prefill chunk end to the mamba block size, so a prompt that is
# not a multiple of it costs an extra forward pass (~285 ms of CPU-bound Python each; a 1.5k prompt ran as two).
# Measured 2026-09-25 (Flash-Next TP=4): 1325-token TTFT 563 -> 313 ms, 3086 tokens 564 -> 512 ms; KV capacity
# unchanged (the alternative, --block-size 4096, pads the mamba pages 9x and loses 2/3 of the KV cache).
[ "${PREFIX_CACHE:-1}" = 0 ] && ARGS+=(--no-enable-prefix-caching)
# CGMODE=PIECEWISE|FULL|FULL_DECODE_ONLY|FULL_AND_PIECEWISE|NONE -- how much of the model is captured into HIP
# graphs. Decode is captured either way; the interesting part is whether PREFILL / mixed batches are, because an
# eager prefill forward is ~1950 kernel launches and about 46 ms of launch gaps on a short prompt (see
# notes/picking-up.md). Leave unset for vLLM's default.
# CGSIZES=a,b,...: cudagraph capture sizes (the last is the max). Prefill chunks whose token count is at or below the
# max are padded to the next size and replayed as graphs; larger ones run eagerly. The eager prefill forward costs
# ~285 ms of CPU-bound Python regardless of length (2026-09-25 profiles), so capturing up to ~2048 tokens removes
# that floor for short prompts (236 tokens: 336 -> 91 ms TTFT; 1325: 313 -> 259) while staying below the point where
# padding costs more than it saves (GPU time passes the floor near 1.7k tokens). The graph pool costs KV cache
# capacity, more so with larger sizes (4096: -20%).
CC=()
# CCMODE=NONE|STOCK_TORCH_COMPILE|DYNAMO_TRACE_ONCE|VLLM_COMPILE: torch.compile mode (vLLM's compilation_config.mode);
# NONE with CGMODE=FULL = HIP graphs without Inductor, VLLM_COMPILE with CGMODE=NONE = Inductor without graphs (A/B).
[ -n "$CCMODE" ] && CC+=("\"mode\": \"$CCMODE\"")
[ -n "$CGMODE" ] && CC+=("\"cudagraph_mode\": \"$CGMODE\"")
[ -n "$CGSIZES" ] && CC+=("\"cudagraph_capture_sizes\": [$CGSIZES], \"max_cudagraph_capture_size\": ${CGSIZES##*,}")
[ ${#CC[@]} -gt 0 ] && ARGS+=(--compilation-config "{$(IFS=,; echo "${CC[*]}")}")
# WRAP=rocprof: rocprofv3 kernel trace, collection window ROCPROF_WINDOW="delay_s:dur_s" after process start
ENTRY=(); PRE=()
# (ROCPROF_WINDOW=all traces the whole run; PROFDIR=host dir, default ~/stock-prof)
if [ "$WRAP" = rocprof ]; then
  PD=${PROFDIR:-$HOME/stock-prof}; mkdir -p $PD; MNT+=(-v $PD:/prof)
  ENTRY=(--entrypoint /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3)
  PRE=(--kernel-trace --memory-copy-trace --stats -f csv -d /prof/rp -o %nid%_%pid%)
  [ "${ROCPROF_WINDOW:-600:20}" != all ] && PRE+=(--collection-period "${ROCPROF_WINDOW:-600:20}:1" --collection-period-unit sec)
  PRE+=(-- vllm serve)
fi
# PROF=1: torch profiler (POST /start_profile, /stop_profile) -> ~/stock-prof (use with EAGER=1 to see kernels;
# PROFSTACK=true records Python stacks so every launch has a call site -- eager only, graphs carry no stacks)
# PROFACT=CUDA records GPU activity only (no CPU ops: accurate GPU timestamps, far less overhead, no annotations)
[ "${PROF:-0}" = 1 ] && { PD=${PROFDIR:-$HOME/stock-prof}; mkdir -p $PD; MNT+=(-v $PD:/prof)
  ARGS+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"/prof\", \"torch_profiler_with_stack\": ${PROFSTACK:-false}, \"torch_profiler_use_gzip\": false${PROFACT:+, \"torch_profiler_activities\": [\"$PROFACT\"]}}"); }
MTP=${MTP-3}
# DRAFT=/models/<drafter> (e.g. a DFlash2 checkpoint) + SPEC=n: separate-drafter speculation instead of MTP
if [ -n "$DRAFT" ]; then
  ARGS+=(--speculative-config "{\"model\": \"$DRAFT\", \"num_speculative_tokens\": ${SPEC:-7}${SPEC_METHOD:+, \"method\": \"$SPEC_METHOD\"}${DRAFT_ATTN:+, \"attention_backend\": \"$DRAFT_ATTN\"}${SPEC_EXTRA:+, $SPEC_EXTRA}}")
elif [ -n "$MTP" ]; then
  ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP${SPEC_EXTRA:+, $SPEC_EXTRA}}")
fi
# DRYRUN=1: print the assembled docker command and exit (config check without touching the GPUs)
if [ "${DRYRUN:-0}" = 1 ]; then
  printf '%q ' docker run -d --name ${NAME:-vllmstock} "${MNT[@]}" "${ENTRY[@]}" "$IMG" "${PRE[@]}" \
    ${MODEL:-/models/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ} "${OFFL[@]}" "${ARGS[@]}" $EXTRA; echo; exit 0
fi
sudo docker rm -f ${NAME:-vllmstock} 2>/dev/null
# --pid=host: two servers side by side (e.g. one per PLX switch) otherwise both get worker PIDs 104/105 in their own
# PID namespaces, and with the shared host network the second one's RCCL init fails (hipIpcGetMemHandle: invalid
# argument, HSA_ENABLE_IPC_MODE_LEGACY=0). PIDNS= (empty) to keep a private PID namespace.
sudo docker run -d --name ${NAME:-vllmstock} --ipc=host --network=host ${PIDNS---pid=host} --shm-size 32g \
  --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 991 --ulimit memlock=-1 \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=${GPUS:-0,1} -e VLLM_ROCM_USE_AITER=0 -e HSA_ENABLE_IPC_MODE_LEGACY=0 \
  -e GPU_MAX_HW_QUEUES=${HWQ:-1} -e HSA_ENABLE_MWAITX=${MWAITX:-1} -e OMP_NUM_THREADS=8 -e R9K_LIB=/opt/r9700/r9700_vllm/kernels/libr9k.so \
  -e R9K_MM_LAST_TURN=${R9K_MM_LAST_TURN} -e R9K_MM_HISTORY_IMAGE=${R9K_MM_HISTORY_IMAGE} \
  $DOCKER_ARGS "${MNT[@]}" -v $HOME/models:/models -v $HOME/vllmstock-cache-$CKEY:/root/.cache/vllm \
  -v $HOME/vllmstock-triton:/root/.triton \
  "${ENTRY[@]}" $IMG "${PRE[@]}" ${MODEL:-/models/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ} \
  --served-model-name ${SERVED_NAME:-Qwen3.8} --host 0.0.0.0 --port ${PORT:-8080} \
  --tensor-parallel-size ${TP:-2} --max-model-len ${MAXLEN:-32768} --max-num-seqs ${NSEQ:-4} \
  --max-num-batched-tokens ${NBT:-4096} --gpu-memory-utilization $UTIL \
  "${OFFL[@]}" \
  --reasoning-parser ${REASONING:-qwen3} --tool-call-parser ${TOOLCALL:-qwen3_coder} --enable-auto-tool-choice "${MMARGS[@]}" \
  "${ARGS[@]}" $EXTRA
echo "started stock vLLM + r9700 plugin (offload ${OFFLOAD_GB:-34} GB/rank, maxlen ${MAXLEN:-32768})"
# WEBUI=1: the Monitor/About pages (serve/webui.py, host process, port PORT+1). It only GETs /health,
# /v1/models and /metrics unless clients are pointed at it, so the launch is untouched; what it adds is
# this launch's recipe as a meta file, which is what the About page shows.
if [ "${WEBUI:-0}" = 1 ]; then
  WPORT=${WEBUI_PORT:-$(( ${PORT:-8080} + 1 ))}   # the map's MONITOR rule, spelled with this file's own PORT
  META=${WEBUI_META:-$HOME/r9700-web-meta-$WPORT.json}
  D="$(dirname "$(realpath "$0")")"
  META=$META bash "$D/webmeta.sh" \
    image="$IMG" container="${NAME:-vllmstock}" port="${PORT:-8080}" gpus="${GPUS:-0,1}" model="${MODEL:-/models/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ}" \
    served_name="${SERVED_NAME:-Qwen3.8}" tp="${TP:-2}" maxlen="${MAXLEN:-32768}" nseq="${NSEQ:-4}" nbt="${NBT:-4096}" \
    util="$UTIL" offload_gb="${OFFLOAD_GB:-34}" kvdtype="${KVDTYPE:-}" mtp="${MTP:-}" draft="${DRAFT:-}" spec="${SPEC:-}" \
    reasoning="${REASONING:-qwen3}" toolcall="${TOOLCALL:-qwen3_coder}" \
    attn="${ATTN:-}" cgmode="${CGMODE:-}" ccmode="${CCMODE:-}" prefix_cache="${PREFIX_CACHE:-1}" chat_template="${CHAT_TEMPLATE:-}" \
    expert_cache_slots="${R9K_EXPERT_CACHE_SLOTS:-}" target_lmhead="${R9K_TARGET_LMHEAD:-}" draft_lmhead="${R9K_DRAFT_LMHEAD:-}" \
    overlays="${OVERLAYS:-}" extra="${EXTRA:-}"
  WEBUI_PORT=$WPORT UPSTREAM=http://127.0.0.1:${PORT:-8080} META=$META VERSION="$(printf '%s' "${IMG:-}")" \
    bash "$D/webui.sh"
fi

# The CPU sidecar group comes up after this launch's container answers /health (serve/lib/after-up.sh), the same
# hook serve/native.sh uses -- the container is up by the time this script reaches its last line, so the waiter
# only has to observe it. SIDECARS=off / NOSIDECARS=1 skips it; AFTER_UP_FOREGROUND=1 runs it in this shell.
AU_D="$(dirname "$(realpath "$0")")"
AFTER_UP_LABEL=${AFTER_UP_LABEL:-serve-${PORT:-8080}} bash "$AU_D/lib/after-up.sh" "${AFTER_UP_LABEL:-serve-${PORT:-8080}}"
