# vLLM 0.34.0+rocm100 against this box: what breaks, measured without touching a card

vLLM 0.34.0 shipped 2026-11-16 (`notes/upstream-watch.md` lists what it carries for us: TRITON_ATTN by default on
gfx1201, the PLE disk-offload knob, the long-context int32 overflow fix, multi-layer MTP fixes, KV sized from free
memory after graph capture, and `--block-size` 16 -> 64). The standing pin is `0.32.0+rocm723`. The last release
evaluation this box did was 0.33.0, by reading a 107-commit diff (`notes/vllm-0.33.md`).

This pass answers the same question in about ten minutes and **without opening a HIP context on a card the engine
holds at 0.96 utilisation**, which matters on a box with a documented amdgpu SVM / GPU-fence wedge
(`notes/load-oom-svm-wedge.md`). The answer is: the Python surface of the plugin does not break; two things change
at the edges, and the real cost of 0.34 is not in our plugin at all.

Everything below was run 2026-12-02 on jiulu-9700 with the production engine up and serving the whole time
(`/health` 200, 0 restarts, `probe32` untouched). Nothing was stopped, no window was taken.

---

## How it was done: an import audit, not a launch

`tools/vllm-compat-probe.py` (new in this pass, `tests/test_vllm_compat_probe.py`). It imports each of the 18 things
`r9700_vllm.register()` attaches, **one piece per process**, with `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`
forced empty, and then -- with `--apply` -- calls the piece's own `register()` / `patch()` / `install()` and reports
what it returned. Two contracts the tool has to keep straight, because a reviewer reads the row:

- `patch()` returning **False** means "I did not attach". The patch logs why on stderr under the `r9700` prefix, and
  the tool keeps that line: it is the finding, not decoration.
- `register()` returning **None** means the function has no applied/not-applied contract. Counting that with the
  declines would read as "this vLLM no longer needs it", which is a claim the code never made.

The devices being hidden is a confound, and it is the *same* confound on both sides, so the audit is a diff: run it
under the pin we ship and under the release under test, and read the rows that change.

Staging the second venv cost 2.7 s and no disk: `cp -al ~/venv-r9700 ~/venv-034` hard-links the tree (`du` says 11 G
either way, `df` does not move). The 0.34 wheel is 318,315,338 bytes and came down in 10 s. The index path is not
the obvious one -- `https://wheels.vllm.ai/rocm/0.34.0/rocm100/vllm/` 404s; the release wheel lives under the
commit directory:

    https://wheels.vllm.ai/rocm/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/rocm100-wheels/
        vllm-0.34.0+rocm100-cp312-cp312-manylinux_2_34_x86_64.whl

---

## The one thing that went wrong was mine, and it is worth writing down

```
cp -al ~/venv-r9700 ~/venv-034
~/venv-034/bin/pip uninstall -y -q vllm        # <-- this deleted vllm from ~/venv-r9700
```

A venv's console scripts are generated with a **shebang naming the venv that created them**. `cp -al` copies that
file, so `~/venv-034/bin/pip` was still `#!/home/jiulu/venv-r9700/bin/python`: pip resolved the *production*
`site-packages` and uninstalled the production vLLM. Recovery took one command, because the clone was hard-linked
from the same inodes before the deletion:

```
cp -al ~/venv-034/lib/python3.12/site-packages/vllm{,-0.32.0+rocm723.dist-info} ~/venv-r9700/lib/python3.12/site-packages/
```

Verified after: 460 entries back in place, `import vllm` -> `0.32.0`, and `_C.abi3.so` / `_C_stable_libtorch.abi3.so`
byte-for-byte the same sizes as before the deletion (35,115,960 / 370,705,160). The running engine never restarted
and never skipped a beat (`/health` 200 in 0.7 ms, `/v1/models` normal). **Rule: in a copied venv, only ever use
`<venv>/bin/python -m pip`.** `sys.prefix` is derived from `pyvenv.cfg` next to the interpreter and is correct; the
script's shebang is not.

---

## Import and ABI: 0.34+rocm100 loads against the torch we already have

```
interpreter : /home/jiulu/venv-034/bin/python
vllm        : 0.34.0+rocm100
torch       : 2.13.0+git733fca1        (torch.version.hip = 7.2.53211)
from vllm import _C                    -> loads
from vllm.platforms import current_platform -> R9700Platform   (our platform plugin, on 0.34)
```

That is not nothing: 0.34 is built `+rocm100` and pins `torch==2.13.0+rocm10.0.0`, while this box's torch is a ROCm
7.2 build (`+git733fca1`, the exact pin of the 0.32.0+rocm723 wheel). The extension still loads because 0.34 ships
`_C_stable_libtorch.abi3.so` -- the stable libtorch ABI -- and our plugin's own `.so` files load through the same
seam. **It loads; that is not a claim that it serves.** Kernel-level pairing is a launch question, and it is the
open one.

## Plugin attach table: the same code, two vLLMs, one row changed

`tools/vllm-compat-probe.py --apply --jobs 3`, run twice. 18/18 import clean in both. Of the eight pieces with an
apply function, exactly one changes verdict:

| piece | 0.32.0+rocm723 (production) | 0.34.0+rocm100 (clone) |
|---|---|---|
| ops | ran, returns None | ran, returns None |
| platform | ok, `R9700Platform` selected | ok, `R9700Platform` selected |
| quant:ct / modelopt / exl3 | ok | ok |
| models:qwen4 / dflash / q35 / gdn / dsv4-exl3 | ok | ok |
| models:glm5 | applied (gate warns: untested pin) | applied (gate warns: untested pin) |
| models:dsv41 | applied, sub-hook missing `aiter.ops.triton.fp8_mqa_logits` | same |
| attn:triton3d | ran, returns None | ran, returns None |
| **spec:mtp** | **applied** | **declined** |
| compat:mm_last_turn | applied | applied (after one missing dep, see below) |
| compat:qsa_kvfp8 | declined | declined |
| moe:exl3_place | declined (env-gated, expected) | declined (env-gated, expected) |

### `spec:mtp` -- the patch's target is gone, and so is the thing it worked around

```
r9700: MTP allowlist hook not installed (cannot import name 'llm_base_proposer' from 'vllm.v1.spec_decode')
```

On 0.32, `vllm/v1/spec_decode/` holds `llm_base_proposer.py`, `eagle.py`, `dflash.py`, `medusa.py`,
`draft_model.py`..., and `self.allowed_attn_types` is the ROCm-only allowlist our patch appends
`FlashAttentionMetadata` + `QSAForwardMetadata` to (upstream PR #55292, closed unmerged 2026-10). On 0.34 that
package contains only `dynamic/` and `metrics.py`, and **`allowed_attn_types` does not appear anywhere in the whole
vLLM tree** (`grep -rn` over `site-packages/vllm`), nor does any `*Proposer` class under that name. The spec-decode
layer was rewritten, not renamed.

Two readings, and this file will not pick one without a launch:

- the ROCm-only allowlist check went away with the rewrite, so QSA + `num_speculative_tokens=2` is allowed natively
  and our patch retires itself (the gate's retirement pointer, #55292, finally arrives by another route); or
- the check moved somewhere the grep does not see, in which case the **0.34 launch fails at spec-decode setup** -- a
  startup failure, cheap to detect, and better than a silent behaviour change.

Either way this is the one plugin-side port item, and it is a two-line change: drop the import, or re-anchor it.

### `compat:mm_last_turn` -- first decline was a missing dependency, not a moved seam

```
r9700 mm last-turn: no chat serving module to patch: ModuleNotFoundError("No module named 'orjson'")
```

0.34 makes `orjson>=3.11.6` a hard requirement and the chat-serving module imports it; the clone still carried 0.32's
dependency set (the wheel was installed `--no-deps` on purpose, to keep the diff about our code). After
`~/venv-034/bin/python -m pip install orjson`, the patch **applies at the same seam**:
`entrypoints/openai/chat_completion/serving.py:render_chat_request` (0.32: line 258, 0.34: line 265). That patch is
not cosmetic -- without it, a chat client that replays history re-encodes every earlier picture and the standing
`image: 4` limit answers the turn that adds a fifth with `400` (`notes/multimodal-input.md`).

### `compat:qsa_kvfp8` declines on **both** -- probe limit, not a 0.34 finding

It needs a model config in hand to decide, and there is no engine in a probe process. Same verdict on 0.32, which is
the pin we run with `R9K_QSA_KVF8=1` every day. Read it as "the probe cannot answer this", and check it on the
launch instead (`serve/lib/asr-auto.py`'s recipe, and the KV-pool line in the log).

---

## What 0.34 would actually take: the dependency delta, package by package

`importlib.metadata` over the 0.34 wheel's requirements, evaluated against the clone (which is the production venv
up to the vllm swap):

- **98 requirements already satisfied** by the 0.32 venv, including `transformers 5.19.0` (0.34 wants `>=5.16.1,<5.23`),
  `numba 0.65.0`, `fastapi 0.136.3`, `triton 3.8.0+git669b31ac` (identical string to the 0.34 pin).
- **missing**: `orjson>=3.11.6` (installed into the clone, 3.13.0, trivial), and the `rocm[...]` extras -- i.e. the
  ROCm 10 SDK for the target GPU (`rocm-sdk-device-gfx1201`, `amd-torch-device-gfx1201` from
  `https://stable.repo.amd.com/rocm/whl-next/`, which returns no `content-length` so the size is unknown until pulled).
- **pinned differently**: `torch / torchaudio / torchvision` `==2.13.0+rocm10.0.0` (we have the 7.2-era builds),
  `amdsmi==27.0.0+6b0e43f3` (we have `26.2.2+c2d9476115`), `amd-aiter==0.1.28.post1` (we have `0.1.24.post1`; the
  0.34 wheel is 0.62 GB), `runai-model-streamer==0.17.1` (we have 0.15.7).

And the box itself, which is the part that turns "pin bump" into "migration":

| layer | today |
|---|---|
| KMD | `amdgpu-dkms 1:7.1.9.31600000` |
| system userspace ROCm | **10.1.0** (`amdrocm-core10.1-*`, `/opt/rocm/core-10.1`) |
| python-side ROCm (torch) | **7.2.53211** |
| engine | `vllm 0.32.0+rocm723`, pinned to `torch==2.13.0+git733fca1` by its own METADATA |

So the current production stack is a ROCm-7.2 Python userspace sitting on a ROCm-10.1 system and a 7.1.9 KMD, and it
has run that way for months. Adopting `+rocm100` as intended means moving the Python side to ROCm 10.0 as well --
the torch trio plus the gfx1201 SDK packages, multi-GB, from AMD's index. That is the cost the audit found; our own
plugin is the cheap part.

---

## Verdict, and what a launch still has to answer

1. **Do not move the pin yet.** 0.34 imports clean and 18/18 plugin pieces attach; one patch (`spec:mtp`) has lost
   its target, and whether that retires it or breaks `num_speculative_tokens=2` is only answerable on cards.
2. The port work is small and CPU-side: re-anchor or drop `spec/mtp_rocm.py`, add `orjson`, and add `0.34.0` to the
   `compat/gate.py` TESTED tuples **only after a launch validates it** (the gate's warning on an untested pin is
   correct behaviour and it worked: every 0.34 row printed it).
3. The launch is the expensive part and it needs an idle window, per `notes/vllm-0.33.md`'s protocol: `bench/gate.sh`
   (MemAvailable >= 55 GiB, SwapFree >= 6 GiB, VRAM < 512 MiB), `--no-sidecars`, `probe32` arms, then the rows 0.34
   actually changes -- **`--block-size` 16 vs 64** (#63231 changed the default under us), the KV pool after graph
   capture (#56492), MTP acceptance (our 2x decode claim), needles at 30k/150k/250k, and a paired GSM8K.
4. Estimated from the 0.33 evaluation and today's timings: ~1-1.5 h of machine time for a smoke pass (5-30 min of
   downtime), 3.5-5 h for a publishable paired run across two windows. The zero-risk part -- this audit -- is now
   done and repeatable:

       ~/venv-r9700/bin/python3 tools/vllm-compat-probe.py --apply --jobs 3     # the pin we ship
       ~/venv-034/bin/python3    tools/vllm-compat-probe.py --apply --jobs 3    # the release under audit

**Machine state left behind:** `~/venv-034` is a hard-link clone of the production venv with `vllm 0.34.0+rocm100`
and `orjson 3.13.0` in it, and nothing else; production `~/venv-r9700` is back to exactly the 0.32.0+rocm723 set.
The wheel is at `~/dl/wheels/vllm-0.34.0+rocm100-cp312-cp312-manylinux_2_34_x86_64.whl`. Delete `~/venv-034` when the
question is settled (it is hard links: `rm -r` frees nothing but the few files that differ, and cannot hurt
production either way).

## The other half of that cleanup never happened, and it surfaced at the first relaunch (2026-12-04)

The line above -- "production `~/venv-r9700` is back to exactly the 0.32.0+rocm723 set" -- was true of
`site-packages` and false of `bin/`. The `pip uninstall` in the clone removed **both** of the paths the dist's
RECORD lists: the package **and** the console script. The restore put back the package; nobody regenerated
`~/venv-r9700/bin/vllm`. `bin/`'s mtime (`Dec 2 01:43`) is the trace, and it sat there because a running engine
never calls the launcher again: production had been up since 12-01 15:38, so the first relaunch in two days was
the first check. It died at `exec` -- *after* `STOP=1` had already cleared the cards -- with the least useful
message in this file's radius:

    serve/native-flashnext.sh: line 664: /home/jiulu/venv-r9700/bin/vllm: No such file or directory

**Ask the dist, not your memory** (any venv, prints every console script the RECORDs promise and the disk lacks):

    ~/venv-r9700/bin/python3 - <<'PY'
    import os, csv
    V=os.path.expanduser("~/venv-r9700"); SP=V+"/lib/python3.12/site-packages"
    miss=[]
    for d in sorted(os.listdir(SP)):
        rec=os.path.join(SP,d,"RECORD")
        if not (d.endswith(".dist-info") and os.path.exists(rec)): continue
        for row in csv.reader(open(rec)):
            if row and row[0].startswith("../../../bin/"):
                p=os.path.join(V,"bin",os.path.basename(row[0]))
                if not os.path.exists(p): miss.append((d.replace(".dist-info",""),os.path.basename(p)))
    print("\n".join(f"  {s}  <- {d}" for d,s in miss) or "  nothing missing")
    PY

On this box that returned exactly one real casualty (`vllm <- vllm-0.32.0+rocm723`; the `jp` row is jmespath's
compiled entry script and serves nothing).

**Regenerating it is a RECORD check, not a guess.** RECORD promises `../../../bin/vllm,sha256=74061828...,190`;
take the clone's copy of the same script (its body is identical, its shebang names the clone), rewrite the
shebang to the venv that owns the dist, and compare the hash:

    body=$(tail -n +2 ~/venv-034/bin/vllm)
    printf '#!/home/jiulu/venv-r9700/bin/python3\n%s\n' "$body" > /tmp/vllm-shim
    # 190 bytes == RECORD's size; sha256 740618287b7382c8...4792 == RECORD's hash  -> byte-identical
    install -m 755 /tmp/vllm-shim ~/venv-r9700/bin/vllm
    ~/venv-r9700/bin/vllm --version          # -> 0.32.0+rocm723

**Now guarded at the only moment a refusal is cheap.** `serve/native-flashnext.sh` checks `-x $VENV/bin/vllm`
in its pre-flight -- before `STOP`, before the recipe file, before `exec` -- and separates the two failure modes
(package fine / script gone, which is what this was) instead of saying "No such file or directory" at `exec`.
Rehearsed on the box: hide the script, `FORCE=1 ... bash serve/native-flashnext.sh` -> exit 1 with the
diagnostic; restore it, `DRY=1` -> the launch line prints again.

---

## Addendum 2026-12-05: one of the things we were waiting for has landed in main (not in any release)

Checked on GitHub rather than remembered: **`vllm#71659 [Model] Add Qwen4 MoE` was merged 2026-12-04T17:23Z** (+5,437/−836, 95
files). It brings the native `qwen4_moe` tree, the qwen4 renderer/parser/reasoning+tool parsers, a Rust tiktoken path, AMD QSA
tests (`tests/models/qwen4_exp/test_qsa_amd.py` +171), `amd/ops/qsa.py` changes (+176/−12), and a new NVIDIA
`ops/qsa_nvfp4.py` (+561) that stores NVFP4 QSA KV in Triton. `#71879` (native Python tokenizer, no `trust_remote_code`) is open
on top of it.

What that does to this audit's conclusion: **nothing yet, and that is the point.** The newest *release* is still v0.34.0
(2026-11-16), so none of this is installable without a source build; and the cost side of this audit is unchanged -- the wheel line
is `+rocm100` with `torch==2.13.0+rocm10.0.0` plus the gfx1201 SDK packages, while this box runs a ROCm 7.2 python userspace on a
ROCm 10.1 system and a 7.1.9 KMD. Re-ask the question **when v0.35 is cut**: at that point the shim (`tools/qwen4moe-shim.py`) and
the G8 `--chat-template` workaround become deletable rather than load-bearing, and the only remaining blocker is the platform
migration. Also on the 0.35 checklist from the same sweep: AMD QSA on main accepts `fp8/fp8_e4m3` natively (which would retire
`R9K_QSA_KVF8`) and ships Octave 3-4 bit KV with RDNA4 kernels (`octave_k3v3_compact` 196 B, `octave_k3v3` 216 B, `octave_k3v4`
248 B per K+V token) -- see gate G17/G18 in `notes/qwen4-35b-a3b.md`.

**Update 2026-12-09 -- v0.35.0 was cut 2026-12-08 and this re-ask fired; both premises moved. Full write-up:
`notes/vllm-0.35.md`.** In brief: (a) #71659 is 267 commits *ahead* of the v0.35.0 tag -- the native Qwen4 MoE
tree did **not** make it in, so the shim and the `--chat-template` workaround stay load-bearing and the
retirement waits for 0.36; (b) the AMD QSA `fp8/fp8_e4m3` acceptance this checklist attributes to 0.35 is
already in **0.34.0's** source (`amd/qsa.py:111-127` at the tag), so `compat/qsa_kvfp8.py` retires one release
earlier than recorded. 0.35 itself adds Python 3.14-only, rocm101-only wheels on top of the 0.34 migration --
the recommendation is to hold 0.32 and pay the platform move once, at 0.36.
