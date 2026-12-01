"""serve/lib/fleet.py -- one read of the CPU sidecars' watcher pages, for whoever is answering a Monitor page.

Two ports serve this page: the door (serve/gateway.py) and the webui sidecar (serve/webui.py). Before this file,
only the door answered /api/sidecars, so a Monitor opened on the webui port polled a route that 404'd every tick
(measured: two 404s per poll, three polls, and the whole "the CPU serves sharing the port" band silently hidden on
the one machine where those serves are running). Same for /api/gate: the gate's counters live in the door's process,
so on every other port the strip hides.

The rule that keeps this honest:

  /api/sidecars   the watcher pages are the authority; whoever answers fans out to them through THIS function
  /api/gate       the door's process is the authority (its counters are in-process); every other port MIRRORS the
                  door rather than reconstructing a gate it does not run

An entry in the spec is "name=url" or a bare url (it becomes sidecar1, sidecar2 ...); the split is on the first "="
BEFORE the "://", so a url carrying a query string still works.
"""
import asyncio
import json
import time
import urllib.request


def state_pairs(spec):
    """[("embed", "http://127.0.0.1:8091/state.json"), ...] from a list of spec strings."""
    out = []
    for i, e in enumerate(spec, 1):
        e = e.strip()
        if not e:
            continue
        if "://" in e and "=" in e and e.index("=") < e.index("://"):
            name, url = e.split("=", 1)
        else:
            name, url = f"sidecar{i}", e
        out.append((name, url))
    return out


def fetch_one(url, timeout=4):
    """One watcher's state.json. BLOCKING on purpose: callers run this off the event loop.

    Called straight from an async handler it parks the whole loop for the duration. Measured on 2026-11-15 with
    three concurrent /api/sidecars polls (a Monitor tab polls every 2 s): streamed chat chunks arrived in bursts --
    median gap 0.0 ms instead of ~13 ms -- while the engine decoded at its normal rate. The hop was not slow; the
    page's own poll was holding the pipe shut."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


async def fetch_states(spec):
    """Fan out to every watcher CONCURRENTLY and off the loop, and return the encoded blob.

    Concurrency matters: each watcher answers in ~0.2 s, so serially this was the slowest thing the door answered
    (0.42 s for two). A watcher that is down or unanswered becomes an ENTRY in the blob, not a 500: a dead sidecar is
    data the page has to show, and one dead watcher taking the route down would turn one missing card into no cards.
    """
    pairs = state_pairs(spec)
    got = await asyncio.gather(*[asyncio.to_thread(fetch_one, u) for _, u in pairs],
                               return_exceptions=True)
    out = []
    for (name, url), d in zip(pairs, got):
        if isinstance(d, Exception):
            d = {"error": f"{type(d).__name__}: {d}", "health": None, "rates": {}, "host": {}, "serve": {}}
        d["name"], d["url"] = name, url
        out.append(d)
    return json.dumps({"sidecars": out, "at": time.time()}).encode()


def mirror_url(url, timeout=4):
    """GET a url and return its bytes, or None. Used for /api/gate: the door's answer, byte for byte.

    A port that does not run the gate must not invent one. Reconstructing "closed"/"why"/gauges from the engine's
    /metrics would be a second gate model with its own arithmetic -- so the mirror either returns the door's body or
    the route stays unanswered and the page says which port has no door."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    except Exception:                                            # noqa: BLE001 -- absent beats wrong
        return None


def fetch_states_sync(spec):
    """The same fan-out for a threaded server (serve/webui.py is a ThreadingHTTPServer, not asyncio).

    Two implementations of the SAME read would be two claims about the watchers; this is one function with two
    drivers, sharing state_pairs and fetch_one. Threads here, off the handler thread that answers the page."""
    from concurrent.futures import ThreadPoolExecutor
    pairs = state_pairs(spec)
    if not pairs:
        return json.dumps({"sidecars": [], "at": time.time()}).encode()
    out = []
    with ThreadPoolExecutor(max_workers=min(8, len(pairs))) as ex:
        got = list(ex.map(lambda u: _safe(u), [u for _, u in pairs]))
    for (name, url), d in zip(pairs, got):
        d["name"], d["url"] = name, url
        out.append(d)
    return json.dumps({"sidecars": out, "at": time.time()}).encode()


def _safe(url):
    try:
        return fetch_one(url)
    except Exception as e:                                       # noqa: BLE001 -- a dead watcher is an entry
        return {"error": f"{type(e).__name__}: {e}", "health": None, "rates": {}, "host": {}, "serve": {}}


class SyncCache:
    """TTL cache for a threaded server: one refresh wins, the others take its body. Same reasoning as Cache."""

    def __init__(self, ttl):
        import threading
        self.ttl, self.body, self.t = ttl, None, 0.0
        self._lock = threading.Lock()

    def get(self, produce):
        now = time.time()
        if self.body is not None and now - self.t < self.ttl:
            return self.body
        with self._lock:
            now = time.time()
            if self.body is not None and now - self.t < self.ttl:
                return self.body
            try:
                self.body, self.t = produce(), time.time()
            except Exception:                                    # noqa: BLE001 -- stale beats absent
                pass
            return self.body


class Cache:
    """A single-flight, TTL-cached async fetch, so N browser tabs do not buy N watcher fan-outs.

    The watchers refresh their own numbers every 2 s, so re-fanning-out on every poll amplifies the page's own
    traffic: on 2026-11-15 that amplification was the multiplier behind a fork storm inside a watcher (its own
    per-request pgrep, fixed there too) that left 6 of 12 polls unanswered. `shield` keeps one client aborting from
    cancelling the fetch the other clients are waiting on, and a FAILED refresh serves the last good body rather
    than nothing: stale beats absent for a page whose job is to answer during a jam."""

    def __init__(self, ttl):
        self.ttl = ttl
        self.body = None
        self.t = 0.0
        self.task = None

    async def get(self, produce):
        now = time.time()
        if self.body is not None and now - self.t < self.ttl:
            return self.body
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(produce())
        try:
            body = await asyncio.shield(self.task)
            self.t, self.body = time.time(), body
            return body
        except Exception:                                        # noqa: BLE001
            return self.body
