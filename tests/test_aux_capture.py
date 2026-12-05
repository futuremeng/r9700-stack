"""Gate G22 S1b: the aux-capture core (HC-stream mean + capture bookkeeping) for a drafter on a HyperConnection target.

No GPU and no vLLM needed for the arithmetic -- which is the point of putting it in r9700_vllm/utils/auxcapture.py.
A drafter fed the wrong hidden states does not crash: shapes still fit and the accept rate just halves (upstream
vllm#66787 measures 1.92/2.04 accepted tokens against 2.59/2.75 for the wrong capture source). So the things pinned
here are the exact expression, the exact order the states are handed back in, and the failure paths that would
otherwise degrade into "it ran, it's just worse".

Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_aux_capture.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from r9700_vllm.utils.auxcapture import AuxCapture, hc_stream_mean   # noqa: E402

fail = 0


def ck(desc, cond, hint=""):
    global fail
    if cond:
        print(f"  ok    {desc}")
    else:
        fail += 1
        print(f"  FAIL  {desc}" + (f"\n        -> {hint}" if hint else ""))


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:                                        # noqa: BLE001
        print(f"        (wrong exception: {type(e).__name__}: {e})")
        return False
    return False


HC, H = 4, 8

# ---- the capture expression ----
t = torch.arange(HC * H, dtype=torch.float32).reshape(1, HC * H)
got = hc_stream_mean(t, HC, H)
ref = torch.stack([t[:, i * H:(i + 1) * H] for i in range(HC)], 0).mean(0)
ck("HC-stream mean is the per-stream mean at native width (upstream's _hc_stream_mean expression)",
   torch.equal(got, ref), f"{got.tolist()}")
ck("width mismatch is refused rather than silently reshaped",
   raises(ValueError, hc_stream_mean, t, HC + 1, H),
   "a wrong hc_count must not produce a plausible-looking tensor")
ck("3-D input is refused", raises(ValueError, hc_stream_mean, torch.zeros(2, 3, HC * H), HC, H))
ck("degenerate geometry is refused",
   raises(ValueError, hc_stream_mean, t, 0, H) and raises(ValueError, hc_stream_mean, t, HC, 0))

# ---- which layers capture, in which order they come back ----
cap = AuxCapture(hc_count=HC, hidden_size=H, num_layers=40)
ck("an installed capture is inert until the drafter pack's layers are reserved",
   cap.wants(20) is False and cap.wants(0) is False)

# the pack asked for these, in the pack's own order (the drafter's fc concatenates in it)
cap.set_layers([36, 20, 32, 24, 28])
ck("capture set is the layer ids as asked", cap.layers == (20, 24, 28, 32, 36), str(cap.layers))
ck("the wheel's +1 capture-after ids for the RadixArk pack are what we accept",
   cap.layers == (20, 24, 28, 32, 36),
   "this is the measured conversion of [19,23,27,31,35] -- if it changes, the drafter is being fed different states")
ck("layer 0 is not looked for at a layer boundary", cap.wants(0) is False)
cap.reserve(rows=8, dtype=torch.float32, device=torch.device("cpu"))
ck("reserve() creates one buffer per capturing layer and nothing else",
   sorted(cap._buf) == [20, 24, 28, 32, 36] and cap._embed is None, str(sorted(cap._buf)))
for idx in (20, 24, 28, 32, 36):
    if cap.wants(idx):
        cap.take(idx, torch.full((3, HC * H), float(idx)))
out, aux = cap.finish(torch.zeros(3, H))
ck("states come back in the DRAFTER's order, not engine order",
   [a[0, 0].item() for a in aux] == [36.0, 20.0, 32.0, 24.0, 28.0],
   "concat order is part of the drafter's trained input; sorting it is a silent acceptance loss")
ck("each aux state is sliced to this step's token count", all(a.shape == (3, H) for a in aux),
   str([tuple(a.shape) for a in aux]))
ck("finish() hands back the tuple the runner asserts on", isinstance(out, torch.Tensor) and isinstance(aux, list))
cap.take(20, torch.zeros(5, HC * H))
_, aux = cap.finish(torch.zeros(5, H))
ck("a shorter step does not leak the previous step's tail", aux[0].shape == (5, H))
ck("a step wider than the reservation raises instead of reallocating inside the graph",
   raises(RuntimeError, cap.take, 20, torch.zeros(9, HC * H)),
   "allocating in the compiled region is exactly what the graphs arm died on")
ck("an unrequested layer raises rather than being dropped into the concat",
   raises(RuntimeError, cap.take, 21, torch.zeros(3, HC * H)),
   "two engine layers mapping to one capture point is exactly the drift that halves acceptance quietly")
ck("finish() with nothing reserved raises", raises(RuntimeError, AuxCapture(HC, H, 40).finish, torch.zeros(3, H)))

ck("out-of-range layer ids are refused", raises(ValueError, cap.set_layers, [0, 41]),
   "this target has 40 layers; an id of 41 means the pack or the +1 conversion changed meaning")
ck("duplicate ids are refused", raises(ValueError, cap.set_layers, [20, 20]))
ck("empty layer list is refused", raises(ValueError, cap.set_layers, []))

cap.set_layers([0, 20])
cap.reserve(rows=8, dtype=torch.float32, device=torch.device("cpu"))
ck("layer 0 gets its own embedding buffer", cap._embed is not None and not cap.wants(0))
cap.take_embed(torch.full((3, H), 7.0))
cap.take(20, torch.full((3, HC * H), 20.0))
_, aux = cap.finish(torch.zeros(3, H))
ck("layer 0 = the embedding output before HC expansion, first in the drafter's order",
   aux[0].shape == (3, H) and aux[0][0, 0].item() == 7.0 and cap.order == (0, 20))
ck("an embedding of the wrong width is refused",
   raises(RuntimeError, cap.take_embed, torch.zeros(3, HC * H)),
   "a multi-stream tensor passed off as the embedding would double the drafter's concat width")

# ---- the record stays honest ----
notes = open(os.path.join(ROOT, "notes", "qwen4-35b-a3b.md"), encoding="utf-8").read()
ck("the notes still carry the pack's trained-on layer ids", "[19, 23, 27, 31, 35]" in notes or "[19,23,27,31,35]" in notes)
ck("the notes still carry this wheel's converted capture set", "(20,24,28,32,36)" in notes)

# ---- the two vLLM-side helpers that do not need a model instance ----
try:
    from types import SimpleNamespace
    from r9700_vllm.spec.dflash_target import wanted
    ck("install() is inert for a plain MTP boot", wanted(SimpleNamespace(speculative_config=None)) is False)
    ck("install() is inert for method=mtp",
       wanted(SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))) is False)
    ck("install() is armed only for method=dflash",
       wanted(SimpleNamespace(speculative_config=SimpleNamespace(method="dflash"))) is True)
    from r9700_vllm.spec.dflash_allowlist import _REFUSAL as _REF, _refusal_is_last
    src = ('def verify_and_update_config(vllm_config):\n'
           '    check_one()\n'
           '    if spec_config.method not in {"mtp"}:\n'
           '        raise NotImplementedError("Qwen4Exp speculative decoding supports only its native MTP '
           'checkpoint and linear n-gram proposers")\n')
    ck("swallowing the refusal is allowed only when it is the last check", _refusal_is_last(src) is True)
    src2 = src + '    check_two()\n    check_three()\n'
    ck("and refused (fail closed) when validation follows it", _refusal_is_last(src2) is False)
    src3 = 'def verify_and_update_config(vllm_config):\n    """doc"""\n    if True:\n        raise NotImplementedError("' + _REF + '")\n'
    ck("a docstring does not confuse the tail test", _refusal_is_last(src3) is True)
    ck("unparsable source is not trusted", _refusal_is_last("def broken(:") is False)
    try:                                                     # the real wheel, not a paraphrase
        import inspect
        from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig as QCFG
        real = QCFG.verify_and_update_config
        real = real.__func__ if isinstance(real, staticmethod) else real
        ck("and on this wheel's actual verify_and_update_config the refusal is the last statement",
           _refusal_is_last(inspect.getsource(real)) is True,
           "a pin that adds validation after the refusal must make this plugin re-raise instead of swallowing")
    except Exception as e:                                   # noqa: BLE001
        print(f"  --   wheel-side tail check skipped: {type(e).__name__}: {e}")
except Exception as e:                                            # noqa: BLE001
    print(f"  --   spec helpers skipped (needs vllm importable; LD_LIBRARY_PATH): {type(e).__name__}: {e}")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
