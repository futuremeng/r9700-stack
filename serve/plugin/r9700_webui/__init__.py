"""The Monitor and About pages served by the vLLM serve itself, on its own port (r9700-stack).

One package, two entry points, which is the pairing vLLM documents for exactly this case
(`vllm/plugins/endpoint_plugins/interface.py`: an endpoint plugin "must not open new paths into the
engine"; pair it with a plugin registered under another group that does the engine-side work):

  `vllm.stat_logger_plugins` -> `RequestLog`
      Sees every FINISHED request as the engine reports it: prompt / generation tokens and the
      queued / prefill / inference / decode split (`vllm/v1/metrics/stats.py:288-306`). No relay, no
      byte-sniffing, no estimating -- this is a strictly better per-request record than `--proxy` can
      build, which is why merging the pages into the serve's port is not a downgrade of the Monitor.

  `vllm.endpoint_plugins` -> `WebMonitor`
      The routes: `/`, `/monitor`, `/about`, `/web/*`, `/api/*`. Replacing `GET /` is supported by
      design (`attach_endpoint_plugins` logs "Endpoint plugin overrides GET /").

Both are opt-in twice over: the entry points have to be pip-installed, and an endpoint plugin is never
loaded unless it is named in `VLLM_PLUGINS` (`vllm/plugins/__init__.py`: a stricter posture than other
plugin groups, because it is a larger exposed network surface). `WEBUI=same` in the launch scripts sets
that; `setup.sh` installs the package.

Three things merged mode does not have, and no in-process route can invent them:

- **the request text.** The engine's per-request stats carry tokens and timings, not bodies. Captured
  bodies need the sidecar in proxy mode (`serve/webui.sh`, `WEBUI_MODE=proxy`).
- **in-flight rows.** A stat logger sees a request when it finishes. The running / waiting COUNTS are
  on the page anyway, from the gauges.
- **a page that outlives the engine.** Same port, same process: when the launch dies the monitor dies
  with it -- which is the whole reason the sidecar on 8081 exists (notes/webui.md) and why both stay.

The polling, the amdgpu sysfs reads (which can block on EBUSY) and the rocm-smi subprocess (when
`R9700_WEBUI_SMI=1`) all run on their own daemon threads, and every route handler is a plain `def`, so
FastAPI runs it on its threadpool rather than on the event loop. Nothing here may sit on the loop that
produces the numbers the page displays.
"""

import hmac
import os
import sys
import threading
from pathlib import Path

# The Monitor's own code -- parser, rings, sysfs reader, page serving -- is one implementation, shared
# with the sidecar: serve/webui.py. This package is installed editable from serve/plugin, so the repo
# layout is known; R9700_WEBUI_SERVE overrides it for the container path, where the repo is mounted.
_SERVE = Path(os.environ.get("R9700_WEBUI_SERVE") or Path(__file__).resolve().parents[2])
if str(_SERVE) not in sys.path:
    sys.path.insert(0, str(_SERVE))

import webui as W                                             # noqa: E402

# The journal is why the request list outlives this process. A box that hard resets without writing a shutdown
# record loses the engine's in-memory list along with the launch, and "what was it doing when it died" has to be
# answered from side logs written by hand. R9700_WEBUI_JOURNAL names the file; empty means memory only, as before.
_KEEP = int(os.environ.get("R9700_WEBUI_KEEP", "100"))
_JOURNAL = os.environ.get("R9700_WEBUI_JOURNAL") or ""
STORE = W.EngineRecords(_KEEP, journal=W.Journal(_JOURNAL, _KEEP) if _JOURNAL else None)
HUB = None
KEY = [None]                                                  # the serve's own --api-key, if it has one


def registry_text():
    """/metrics without a socket: the same registry the serve's own /metrics renders.

    Reading it directly is what makes merging cost nothing -- the sidecar has to fetch its own upstream
    over HTTP, which is fine when it is a different process and silly when it is this one. Same bytes,
    same parser (vllm/entrypoints/serve/instrumentator/metrics.py mounts make_asgi_app(registry) on the
    very registry get_prometheus_registry() returns)."""
    from prometheus_client import generate_latest
    from vllm.v1.metrics.prometheus import get_prometheus_registry
    return generate_latest(get_prometheus_registry()).decode("utf-8", "replace")


def _version():
    try:
        from vllm.version import __version__
        return f"vllm {__version__} (this process)"
    except Exception:
        return "vllm (version not read)"


# The upstream fixes this box carries in its venv, as (installed path inside the vllm package, a string that only
# exists once applied, the upstream PR). Mirrors setup.py's VPATCHES; the duplication is deliberate, because this
# copy runs INSIDE the engine and can answer the only question that matters: does THIS process have it.
_PATCHES = (("v1/worker/gpu/block_table.py", "_num_dirty_rows", "#61174"),)


def patch_text():
    """Which of those patches are in the vLLM code THIS process loaded -- one boot line, said out loud.

    Why it exists: a patch applied to the venv after a launch started is not in that launch, and "running stock
    0.32.0" describes both cases, so a soak that comes out clean would not be attributable to the patch. The
    marker is read from the file the package lives in (not from an import, which would pull worker modules into
    the API-server process). A patch whose marker is missing says ABSENT rather than raising: this is a report
    line, and it must never be a reason a launch fails (patches/README.md).
    """
    try:
        import vllm
        base = Path(vllm.__file__).parent
    except Exception as e:                                          # noqa: BLE001
        return f"not read ({type(e).__name__})"
    out = []
    for rel, marker, pr in _PATCHES:
        try:
            out.append(f"{pr} {'present' if marker in (base / rel).read_text(errors='replace') else 'ABSENT'}")
        except OSError:
            out.append(f"{pr} unreadable")
    return ", ".join(out) or "nothing to report"


try:                                                      # said once per process that loads this plugin, so a
    try:                                                  # soak can be attributed to a patch instead of hoped for.
        from vllm.logger import init_logger               # vLLM's logger AND a direct fd-2 write: a plugin can be
        _R9700_LOG = init_logger("r9700.webui")           # imported before vLLM's logging config exists, and a bare
    except Exception:                                     # logging.getLogger under a non-vllm name is then held to
        import logging                                    # WARNING by lastResort, so the logger line alone never
        _R9700_LOG = logging.getLogger("r9700.webui")     # reached the launch log. (The first version of this block
    _R9700_MSG = f"r9700 webui loaded in {_version()} -- venv patch state: {patch_text()}"
    _R9700_LOG.info(_R9700_MSG)                           # printed nothing at all, because it swallowed a NameError
    import os as _os                                      # of its own: the `_R9700_LOG = ` assignment sat in the
    _os.write(2, (_R9700_MSG + "\n").encode())            # `except` arm, so the success path had no logger. Found
except Exception:                                         # by letting the traceback print -- worth remembering when
    pass                                                  # a report line is silent, silence is not "no news".)


# -------------------------------------------------------------------------------------------- engine side
try:                                                  # inside vLLM this import always resolves; the shim is
    from vllm.v1.metrics.loggers import StatLoggerBase     # for importing this module without vLLM (tests)
except Exception:                                     # and vLLM's own loader then never runs here
    class StatLoggerBase:                            # noqa: B024  - a shim, not an interface claim
        def __init__(self, vllm_config, engine_index=0): ...


class RequestLog(StatLoggerBase):
    """The engine's own per-request records, kept in this process.

    vLLM calls `record()` once per engine step batch, with `IterationStats.finished_requests` holding a
    `FinishedRequestStats` for every request that finished in it: request id, finish reason, prompt and
    generation tokens, cached tokens, and queued / prefill / inference / decode seconds
    (vllm/v1/metrics/stats.py:288-306). The queue/prefill/decode split per request is the number the
    sidecar can only give as a window mean -- here it is measured, per row.
    """

    def __init__(self, vllm_config, engine_index: int = 0):
        self.vllm_config, self.engine_index = vllm_config, engine_index

    def log_engine_initialized(self):
        pass

    def record(self, scheduler_stats=None, iteration_stats=None, mm_cache_stats=None, engine_idx: int = 0):
        if iteration_stats is None:
            return
        for fin in getattr(iteration_stats, "finished_requests", ()) or ():
            STORE.add(fin)


# ----------------------------------------------------------------------------------------------- routes
class WebMonitor:
    name = "r9700_webui"
    required_tasks = None                             # not tied to a supported task: it serves pages

    # ---- pages and assets (the same files the sidecar serves, the same guard) ------------------------
    def attach_router(self, app):
        from fastapi import APIRouter, Request
        from fastapi.responses import JSONResponse, Response

        rt = APIRouter()

        def send(path, request=None):
            """Same asset logic as the sidecar (`W.asset_response`): content ETag, 304 on If-None-Match, and
            immutable caching only for a ?v= that still matches the file. Two implementations of freshness -- one
            per port -- is how "is this page new?" starts depending on which port you typed."""
            if not path.is_file():
                return JSONResponse({"error": {"message": f"{path.name} not found"}}, status_code=404)
            asked = request.query_params.get("v") if request is not None else None
            body, etag, cache = W.asset_response(path, asked)
            if request is not None and (request.headers.get("if-none-match") or "").strip() == etag:
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache})
            return Response(body, media_type=W.KIND.get(path.suffix, "application/octet-stream"),
                            headers={"ETag": etag, "Cache-Control": cache})

        def page(name, request=None):
            return send(W.WEB / name, request)

        def gated(request):
            """The serve's --api-key guards /api/*, exactly as --key guards the sidecar's: the HTML holds
            no secrets, and the numbers it would leak are already on an unauthenticated /metrics."""
            if not KEY[0]:
                return None
            got = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
            # compare_digest, not ==: see the sidecar's want_key -- a plain == is a per-byte oracle.
            return None if got and hmac.compare_digest(got.encode("utf-8", "surrogateescape"),
                                                       KEY[0].encode("utf-8", "surrogateescape")) else JSONResponse(
                {"error": {"message": "this monitor needs the serve's API key", "type": "auth"}}, status_code=401)

        @rt.get("/")
        def root(request: Request):                   # attach_endpoint_plugins puts a plugin route ahead
            return page("monitor.html", request)      # of the operation it replaces (interface.py:95ff)

        @rt.get("/monitor")
        def monitor(request: Request):
            return page("monitor.html", request)

        @rt.get("/about")
        def about(request: Request):
            return page("about.html", request)

        @rt.get("/favicon.svg")
        def favicon(request: Request):
            return page("favicon.svg", request)

        @rt.get("/web/{rel:path}")
        def asset(rel: str, request: Request):
            # the component check, not a prefix one: serve/webui.py starts with "serve/web", so a prefix check
            # would hand the sidecar's own source to anyone who asks (see webui.web_asset)
            p = W.web_asset(W.WEB, rel)
            return send(p, request) if p else JSONResponse({"error": {"message": f"{rel} not found"}},
                                                            status_code=404)

        @rt.get("/api/status")
        def status(request: Request):
            return gated(request) or JSONResponse(HUB.api("/api/status") or {"error": {"message": "no hub"}})

        @rt.get("/api/requests")
        def requests(request: Request):
            rid = request.query_params.get("id")
            if rid:
                d = HUB.record_detail(rid)
                return JSONResponse(d or {"error": {"message": f"{rid} not kept"}}, status_code=200 if d else 404)
            return JSONResponse(HUB.api("/api/requests"))

        @rt.get("/api/host")
        def host(request: Request):
            return gated(request) or JSONResponse(HUB.api("/api/host"))

        app.include_router(rt)

    # ---- and the hub that feeds them ---------------------------------------------------------------
    async def init_state(self, engine_client, state, args):
        global HUB
        port = getattr(args, "port", None) or 8000
        KEY[0] = getattr(args, "api_key", None) or None
        cfg = {"mode": "merged", "upstream": f"http://127.0.0.1:{port}", "key": KEY[0],
               # What the serve is listening on, from the args it was started with. The About page prints it as
               # "listening on", because on this box the bind is a machine-local fact and the page must not print
               # an address it hopes will answer.
               "bind": getattr(args, "host", None), "port": port,
               "poll": float(os.environ.get("R9700_WEBUI_POLL", "1")), "keep": STORE.keep,
               # the SAME knobs and defaults serve/webui.py uses, so one env works for both. Defaulting
               # gpus to None was a live bug: the merged page came up with no cards at all.
               "gpus": os.environ.get("R9K_WEB_GPUS", "/sys/class/drm"),
               # Same rule for every reader the Hub can start: a key the sidecar passes and this cfg omits is a
               # panel that silently stops updating inside the serve, which is the panel nobody looks at until
               # the box has already reset twice.
               "pci": os.environ.get("R9K_WEB_PCI", "/sys/bus/pci/devices"),
               "journal": os.environ.get("R9K_WEB_JOURNAL", ""),
               "smi": (W.SMI_DEFAULT if os.environ.get("R9K_WEB_SMI", "") == "1"
                       else os.environ.get("R9K_WEB_SMI", "").split()) or None,
               "meta": os.environ.get("WEBUI_META"),
               "version": _version(), "timeout": 4.0, "engine_records": STORE, "metrics_fn": registry_text}
        HUB = W.Hub(cfg)
        for fn in (HUB.poll, HUB.slow_poll, HUB.gpu_poll):
            threading.Thread(target=fn, name=f"r9700-webui-{fn.__name__}", daemon=True).start()
