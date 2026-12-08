// serve/web/about.js -- the About page. One read of /api/status and one of /api/host; no polling
// loop beyond a slow refresh, because nothing here is a live curve (that is the Monitor's job).
"use strict";
let status = null, hostShown = null;             // the last /api/host that answered: see load()
// The alert channel as the box last saved it (masked: host, path, keyword, and the last send attempt's errcode),
// plus whatever the operator's own Save/Send click just returned. The webhook itself never reaches this page: the
// form is write-only, because a credential echoed back by an endpoint is a credential any script on the page can
// read.
let notifyPay = null, alertMsg = "", alertBusy = false;

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"
  })[c]);
}

// facts(el, [[label, value, copy?]]) -- a dash row is dropped, a copy row gets a copy button.
function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] !== null && r[1] !== undefined && r[1] !== "")
    .map(([k, v, copy]) => `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code>`
      + ` <button class="copy" data-copy="${esc(v)}" aria-label="Copy ${esc(k)}">copy</button>` : esc(v)}</dd>`)
    .join("");
}

const yesno = (v) => (v === undefined || v === null || v === "" ? null : (String(v) === "false" ? "off" : "on"));
// "Is the prefix cache in effect, and at what granularity?" Read from the engine's own cache_config labels, so the
// answer cannot drift from what the engine runs. A hit can only land on `hash_block_size` (a.k.a. prefix_match_unit)
// when that is set, and otherwise only on a whole physical block -- 832 tokens on the 2026-11-04 cache-on launch,
// measured: a 538-token repeated prompt hit nothing at all, a 3,658-token one hit 3 blocks (2,496 tokens). The
// junction checkpoint is the fork's own knob for resuming an MTP sibling at a shared prefix; it does nothing unless
// the match unit is finer than the mamba block, so it is shown only when it is on.
const cachestate = (c) => {
  if (c.enable_prefix_caching === undefined || c.enable_prefix_caching === null) return null;
  if (String(c.enable_prefix_caching).toLowerCase() !== "true") return "off";
  const none = (v) => v === undefined || v === null || String(v).toLowerCase() === "none";
  const unit = none(c.hash_block_size) ? c.block_size : c.hash_block_size;
  return `on · a hit lands on a ${unit}-token boundary`
    + (String(c.enable_mamba_shared_prefix_checkpoint).toLowerCase() === "true" ? " · junction checkpoint on" : "");
};
const num = (v) => (v === undefined || v === null || v === "" ? null : fmt(Number(v)));

function uptime(s) {
  if (!isnum(s)) return null;
  const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
  return (d ? `${d} d ` : "") + (h ? `${h} h ` : "") + `${m} min`;
}

function render() {
  const s = status || {};
  const c = s.config || {}, meta = s.meta || {}, models = s.models || [];
  const model = s.model_name || models[0]?.id || null;
  const host = s.host || {};
  // Which port is which. Since 2026-11-15 this box answers ONE port to the LAN and keeps the engine on loopback
  // behind serve/gateway.py, so "Listening on 127.0.0.1:8180" sits on the same page as a base_url on :8080.
  // Unstated, those two lines read as a contradiction; the address the browser used is the one to dial, and the
  // other endpoints answering on it are not this engine's.
  // The front door's /api/sidecars answers `{sidecars: [...]}` and the page stores the list. Accept only a list
  // here: render() throwing mid-way blanks every card below the throw with no error on screen (notes/webui.md
  // records the same failure from a missing parameter), and a payload that hands back the wrapper object is one
  // bad `.map` away from that. Object values cover the GATEWAY_STATE shape, which keys the same entries by route.
  const sco = s.sidecars || [];
  const sc = Array.isArray(sco) ? sco : Object.values(sco);
  // A sidecar entry carries the route as its name (that is how the gateway is configured) and, when the serve was
  // started with --alias, the model name a client should send. Both are things a config file needs verbatim.
  const routes = sc.map((x) => ({ path: x.name || "", model: ((x.serve || {}).alias || "").trim() }))
    .filter((r) => r.path.startsWith("/"));
  const bar = (location.origin || "").replace(/\/$/, "");
  const mm = bar.match(/^https?:\/\/[^/]*?:(\d+)$/);
  const fronted = !!(mm && s.port && String(s.port) !== mm[1]);
  brandStack(s);
  text("mode", s.mode === "proxy" ? "recording requests"
    : s.mode === "merged" ? "inside this serve (serve/plugin)" : "observing (read-only)");
  // "this page is a sidecar" is not true of the merged page, and a page that describes itself wrongly is
  // worse than one that describes nothing.
  if (s.mode === "merged")
    $("api-note").textContent = "this page IS the serve: it was mounted by serve/plugin on this same port, "
      + "it does not relay, and it never sees a request body.";

  facts($("facts-engine"), [
    ["Model", model],
    ["Engine", s.engine?.vllm_version || c.version || null],
    ["Stack", s.stack?.plugin ? `r9700_vllm ${s.stack.plugin}`
      + (s.stack.commit ? ` · ${s.stack.commit}${s.stack.dirty ? " (dirty)" : ""}` : "") : null],
    ["Max context", num(c.max_model_len ?? models[0]?.max_model_len) ? `${fmt(c.max_model_len ?? models[0].max_model_len)} tokens` : null],
    // The output clamp is not an engine label -- vLLM publishes no max_new_tokens on /v1/models or /metrics -- so
    // the recipe (--meta, written by serve/native.sh) is the honest source for what a request may COMMIT. 0 means
    // the launcher passed no flag: stock behaviour, a request that sends nothing is granted the rest of the window.
    ["Max output", isnum(meta.max_new_tokens)
      ? (Number(meta.max_new_tokens) > 0
        ? `${fmt(meta.max_new_tokens)} tokens per request`
        : "none — a request may commit the rest of the window")
      : null],
    ["Parallelism", c.tensor_parallel_size ? `TP ${c.tensor_parallel_size}`
      + (c.pipeline_parallel_size && c.pipeline_parallel_size !== "1" ? ` · PP ${c.pipeline_parallel_size}` : "")
      + (c.data_parallel_size && c.data_parallel_size !== "1" ? ` · DP ${c.data_parallel_size}` : "") : null],
    ["KV pool", isnum(s.live?.kv_tokens) ? `${fmt(s.live.kv_tokens)} tokens` : null],
    ["KV block", c.block_size ? `${c.block_size} tokens/block` : null],
    ["KV dtype", c.kv_cache_dtype || null],
    ["Prefix caching", cachestate(c)],
    ["Scheduler", c.scheduler_policy || null],
    ["Reachable", s.reachable ? `yes · /health ${s.health ?? 200}` : `no: ${s.error || "not answering"}`],
  ]);

  const keys = Object.keys(meta).sort();
  text("launch-n", keys.length ? `(${keys.length} keys)` : null);
  $("launch-card").hidden = !keys.length;
  if (keys.length) {
    text("launch-src", (s.meta_src || "--meta")
      // A sidecar can outlive the launch its recipe describes, so the card says which launch it is describing.
      // Measured 2026-11-05: :8080 reported 33 recipe keys and :8099, same path, 30 -- the sidecar had been
      // reading a recipe from before the serve it was describing.
      + (s.meta_mtime ? ` · written ${stamp(s.meta_mtime)}` : "")
      + (s.meta_error ? ` · read failed: ${s.meta_error}` : ""));
    facts($("facts-launch"), keys.map((k) => [k, Array.isArray(meta[k]) ? meta[k].join(", ")
      : typeof meta[k] === "object" ? JSON.stringify(meta[k]) : String(meta[k])]));
  }

  // Configuration and environment, as THREE lists that are allowed to disagree, each naming where it came from:
  // the recipe file is what the launcher recorded for the engine, the engine's labels are what the engine
  // resolved, and the environment / machine-local file are what these processes actually hold. Merging them into
  // one list would hide the disagreement, and `tools/recipe-check.py` exists to turn that disagreement into an
  // exit code. A sidecar's `MAXLEN` proves nothing about the engine, which is why the process rows say which
  // process they are. Nothing on this card defines anything: it reports.
  const env = s.env || {}, efile = env.file || {}, all = c._all || {};
  // A name whose value looks like a credential is listed with its value withheld, so "not printed" is never read
  // as "not set". The payload marks those with a leading ~; the page says it in words instead.
  const envrow = ([k, v]) => (k.startsWith("~")
    ? [k.slice(1), "set · value withheld", null]
    : [k, v, 1]);
  const envRows = Object.entries(env.vars || {}).map(envrow);
  const fileRows = Object.entries(efile.vars || {}).map(envrow);
  facts($("facts-config"), [
    ["This process", env.pid ? `${env.mode === "merged" ? "inside the serve" : "sidecar process"}`
      + ` · pid ${env.pid}` : null],
    ["Its command line", s.argv || null, 1],
    ["Listening on", s.bind ? `${s.bind}:${s.port ?? "?"}` : null],
    ...(fronted ? [["Reached through", `${bar} — the address in this browser's bar. Something fronts it: this `
        + `process answers only on ${s.bind}:${s.port}, which is why the base_url on this page is not this port.`]]
      : []),
    ["Local env file", efile.path || null, 1],
    ["The lists below", "recipe = what the launcher asked for · engine config = what the engine resolved · "
      + "env and file = what the processes hold. They can disagree, and recipe-check is the check that does."],
  ]);
  $("cfg-all-n").textContent = `(${Object.keys(all).length} labels)`;
  facts($("facts-cfgall"), Object.entries(all).sort().map(([k, v]) => [k, String(v), 1]));
  $("env-proc-n").textContent = `(${envRows.length} whitelisted names set)`;
  facts($("facts-env"), envRows);
  $("env-file-n").textContent = `(${fileRows.length} lines)`;
  facts($("facts-envfile"), fileRows);
  text("env-file-note", !env.pid && !efile.path
    // "No env block in the payload" and "no env file on disk" are different sentences, and the second one is what
    // the page used to say about the first: an in-process plugin started before this card existed serves a payload
    // with no env block at all, and "there is no file at undefined" sent someone looking for a file that was never
    // missing. The fix is to name which case it is, and to say what makes the difference -- a restart.
    ? "This page's payload carries no environment block, so this build predates the card: an in-process plugin "
      + "started before it existed. Restart the serve to get one (the files themselves are unchanged)."
    : efile.exists
    ? "The launchers source this file with `set -a` before their own defaults, so these reach the child processes "
      + "and not only the script. The repo keeps its defaults in the repo; what lives here is a fact about this "
      + "box (notes/launch-methodology.md section 10)."
    : `There is no machine-local env file at ${efile.path}, so every default in the repo is in force. `
      + (efile.error ? `(${efile.error})` : ""));

  // Image input gets its own card because the engine cannot testify to it: none of the labels the engine publishes
  // say whether the serve came up --language-model-only. Two witnesses remain, printed apart on purpose: the live
  // process's argv (what the running serve actually accepts) and the recipe file (what this box's launcher recorded
  // for the launch). A serve started by a test config and a recipe file from another tree is exactly the
  // disagreement the Configuration card above refuses to merge.
  const argv = s.argv || "";
  const argvTok = (f) => {            // a flag's value in a command line, JSON values taken whole
    const i = argv.indexOf(f);
    if (i < 0) return null;
    let j = i + f.length;
    while (j < argv.length && argv[j] === " ") j++;
    if (argv[j] === "{") {
      let d = 0, k = j;
      for (; k < argv.length; k++) {
        if (argv[k] === "{") d++;
        else if (argv[k] === "}") { d--; if (!d) { k++; break; } }
      }
      return argv.slice(j, k);
    }
    const m = argv.slice(j).match(/^\S+/);
    return m ? m[0] : null;
  };
  const jsonof = (t) => { try { return t ? JSON.parse(t) : null; } catch (e) { return null; } };
  const lim = jsonof(argvTok("--limit-mm-per-prompt")), mmk = jsonof(argvTok("--mm-processor-kwargs"));
  const mmLabels = Object.keys(all).filter((k) => /(^|_)(mm|vision)(_|$)|modal|image|video/i.test(k)).length;
  const live = !argv
    ? "not in this payload: an in-process page older than the argv line is answering. Restart the serve to get one."
    : argv.includes("--language-model-only")
      ? "no images, no video (--language-model-only)"
      : lim
        ? `${lim.image ?? "?"} image(s), ${lim.video ?? "?"} video(s) per prompt`
          // A limit on the COUNT is not a limit on the COST. Since 2026-11-21 the size number is a SHARED budget
          // for the last turn's images (r9700_vllm/compat/mm_last_turn.py drops history images and splits the
          // budget ~1/k at k oversized ones), and one picture may take it whole without being resampled. A missing
          // cap falls back to the checkpoint's own 16,777,216 px = 16,384 image tokens (patch 16 x merge 2).
          + (mmk && mmk.size ? ` · the last turn's images share up to ${num(mmk.size.longest_edge)} px (~${
              num(Math.round(Number(mmk.size.longest_edge) / 1024))} tokens; one image may take it whole)`
            : " · no size cap passed: the turn's images share the checkpoint's own 16,777,216 px (~16,384 tokens)")
        : "images allowed; the limit is not in the command line this page can see";
  $("mm-card").hidden = !argv && !meta.mm_effective;
  // A sidecar holds its own command line, not the serve's, so on a sidecar page the argv row cannot answer what the
  // engine accepts -- same rule the Configuration card states (a sidecar's MAXLEN proves nothing about the engine).
  facts($("facts-mm"), [
    [s.mode === "merged" ? "The serve accepts" : "Whose command line",
      s.mode === "merged" ? live
        : `the sidecar's, pid ${(s.env || {}).pid || "?"} — it proves nothing about what the serve accepts. `
          + "Open the merged page on the serve's own port for the serve's argv; the recipe row below is shared."],
    ["Recipe file says", meta.mm_effective
      ? `${meta.mm_effective}` + (meta.mm_image === undefined ? ""
        : ` · image ${meta.mm_image}, video ${meta.mm_video}`
          + (Number(meta.mm_max_pix) > 0
            ? ` · up to ${num(meta.mm_max_pix)} px (~${num(meta.mm_max_tok)} tokens) shared by one turn's images, floor `
              + `${num(meta.mm_min_pix)} px`
            : " · no image can be sent at all")) : null],
    ["Chosen by", meta.mm_if_on
      ? `this launch: MM=${meta.mm ?? "0"} · ${meta.mm_if_on}`
        // The default belongs to the launcher, not to this file. Hardcoding "MM=0 is this tree's default" here sat
        // untested until the default flipped on 2026-11-05 and the page was still saying it -- so the default is now
        // read from the recipe, and a recipe that predates the recording says so instead of inventing one.
        + (meta.mm_default === undefined
          ? " · this recipe does not record the tree's default, so this page does not state one"
          : ` · this tree's default is MM=${meta.mm_default}, and the other value is one restart away`)
      : null],
    // The recipe and the process can disagree, and this card is where a reader would notice. Saying so, with the
    // tool that turns it into an exit code, beats showing two rows and hoping.
    ["Recipe vs process", argv && meta.mm_effective
      && (argv.includes("--language-model-only") === (String(meta.mm_effective) === "on"))
      ? `the recipe file says MM is ${meta.mm_effective} and the running process was launched the other way `
        + "-- tools/recipe-check.py names this and exits 1 (notes/launch-methodology.md section 13)" : null],
    // Not payload-derived, and labelled as what it is: the arithmetic that turns pixels into prompt tokens comes
    // from this checkpoint's preprocessor_config.json (patch_size 16, merge_size 2).
    ["px per image token", "1,024 (patch 16 x merge 2 = 32 px a side) — from this checkpoint's preprocessor_config.json"],
    ["Engine config says", `${mmLabels} label(s) in the config block mention multimodal: the engine is `
      + "silent about this, so it is a flag, and recipe-check comparing the launcher against the live argv is the "
      + "check that can see it"],
  ]);
  text("mm-note", "Measured on this box (notes/multimodal-input.md): one 2,560 x 6,236 screenshot arrived as "
    + "15,664 prompt tokens uncapped and 4,123 with the old per-image cap; drawn text down to 28 px in a canvas "
    + "that size still read correctly at the cap. Since 2026-11-21 the number above is a SHARED budget for the "
    + "last turn's images (history pictures are dropped, not re-encoded): one picture may take it whole and is not "
    + "resampled; k oversized ones share it ~1/k each. The one exception is the picture this turn needs and does "
    + "not carry: when the turn being answered has no picture at all, the newest replayed one stays "
    + "(R9K_MM_HISTORY_IMAGE=1) and every message that loses a picture says so in words — before that a follow-up "
    + "question about a screenshot reached the model with no picture in it (232 prompt tokens with it, 84 without) "
    + "and got answered by invention. per-request mm_processor_kwargs are refused, so the cap is a ceiling a client "
    + "cannot lift. And the thing that decided whether pictures could be read at all: the vision tower runs REPLICATED "
    + "on every rank rather than split across them (MM_TP_MODE=data; vLLM's own default is weights). Asked to "
    + "transcribe a dense Chinese card, the split tower on four cards answered at 96.8-100% character error -- repeated "
    + "single strokes, or nothing at all -- and the same request through the replicated tower is exact: 0.0% CER, no "
    + "collapse. The price is 0.65 GiB of KV per rank (887,983 cached tokens became 797,453). "
    + "Not measured: images under concurrency (every probe so far was one request at a time on an idle "
    + "box), photographs, video.");

  facts($("facts-host"), [
    ["Hostname", host.hostname],
    ["CPU", host.cpu ? `${host.cpu}${host.threads ? `, ${host.threads} threads` : ""}` : null],
    ["RAM", isnum(host.ram) ? `${gb(host.ram, 0)} GiB` : null],
    ["Kernel", host.kernel],
    ["Up", uptime(host.uptime_s)],
  ]);

  const gpus = s.gpus || [];
  $("gpus").replaceChildren(...gpus.map((g) => gpuCard(g, s.gpus_history || [])));

  // A pasted config has to be pasteable on the machine you are sitting at. `upstream` is what this sidecar
  // dials -- 127.0.0.1 on the box that runs the serve -- which is dead wrong pasted into a client anywhere
  // else (this box is reached over the network, and wtmp says so). location.origin is the address that
  // actually answered this page, tunnel or reverse proxy included.
  const origin = (location.origin || "").replace(/\/$/, "");
  const apiBase = `${origin}/v1`;          // the SDK and LiteLLM want the base ending in /v1; the blocks below
  const name = model || "model";
  const rsn = meta.reasoning || null;      // the launcher records the parser it passed, in the recipe file
  facts($("facts-api"), [
    ["Model name", model, true],
    // No base_url row here: the cell above the block IS the base_url, at four times the size, with its own
    // Copy. A list that repeats the headline teaches the reader that lists are where the truth lives.
    ["Root URL", origin, true],
    ["Reasoning", rsn ? `separate (${rsn}) — it arrives in message.reasoning_content, and content can come back empty if max_tokens is all spent on it`
      : "not recorded by the launcher"],
    ["API key", s.key_needed ? "the serve has one -- put yours in the environment; it is never printed here"
      : "none: use api_key: none"],
    ["Through this page", s.mode === "proxy" ? `${origin} (point clients here to record them)`
      : s.mode === "merged" ? `${origin} (this IS the serve)` : "not routed here — use the base_url above"],
    ["Weights live at", models[0]?.root ? `${models[0].root} — not a name a client can ask for` : null],
    // "Also on this port" used to be a row here, listing the other routes and their model names. The three
    // sections above carry those facts in the shape a config file is built from; what stays is the part a
    // section cannot show: that those routes are answered by other processes, not by this engine.
    ...(routes.length ? [["Behind this URL", `${routes.length} route${routes.length > 1 ? "s" : ""} on this `
        + `port answered by other processes (llama.cpp on the CPU), each answering its own model name; their load `
        + `cards are on the Monitor.`]] : []),
  ]);

  // One section per model family this URL answers, each carrying the two strings a client config is made
  // of, rendered from the address this page was SERVED on: behind a gateway the base_url names the
  // front door, not the loopback port this process happens to hold.
  // The two CPU serves are separate processes with separate model names: the revision before this one named only
  // the chat model, which read as "this port does chat" on a box where it answers three families.
  const byRoute = {};
  sc.forEach((x) => { const k = (x.name || "").trim(); if (k) byRoute[k] = x; });
  const emb = byRoute["/v1/embeddings"] || null, rrk = byRoute["/v1/rerank"] || null;
  const scName = (x) => x ? ((((x.serve || {}).alias || "").trim()) || "no alias set on that serve") : null;
  // What the serve is, in one line: threads and context come from its own command line, so someone sizing a batch
  // job sees the ceiling without walking over to the Monitor.
  const scNote = (x) => x ? `a llama.cpp serve on this box's CPU, not this engine · `
    + `${(x.serve || {}).threads || "?"} threads · ctx ${(x.serve || {}).ctx || "?"}`
    + (x.health === 200 || x.health === null || x.health === undefined ? "" : ` · last health ${x.health}`) : null;
  // A family this port does not answer is dropped from the grid BY COLUMN (about.css drops the track and hides
  // every cell carrying that column class): hiding one cell of a row and leaving its neighbours would leave a hole
  // in the middle of the row, which is the whole thing the grid is for.
  const grid = $("ep-grid");
  if (grid) { grid.classList.toggle("no-embed", !emb); grid.classList.toggle("no-rerank", !rrk); }
  const col = (id, on) => { const el = $(id); if (el) el.hidden = !on; };
  col("col-embed", !!emb); col("col-rerank", !!rrk);
  text("ep-chat-model", model || null);
  // One string across the row: the Base URL cell for every family is the /v1 form an SDK wants, and the root is
  // one row down (LiteLLM's rerank api_base) plus a facts row. A row whose three cells differ for no reason teaches
  // the reader that the row means nothing.
  text("ep-chat-base", apiBase || null);
  text("ep-chat-note", s.port ? `answered by this serve, which listens on `
    + `${s.bind || ""}${s.bind ? ":" : ""}${s.port}` : null);
  document.querySelector("[data-copy-target=ep-chat-model]").dataset.copy = name;
  document.querySelector("[data-copy-target=ep-chat-base]").dataset.copy = apiBase;
  // One line per target, no loop: tests/test_webui.py compares the buttons the markup declares against the
  // payloads wired here, and a wiring built from a variable hides a dead button from every checker.
  document.querySelector("[data-copy-target=ep-embed-model]").dataset.copy = scName(emb) || "";
  document.querySelector("[data-copy-target=ep-embed-base]").dataset.copy = emb ? apiBase : "";
  document.querySelector("[data-copy-target=ep-rerank-model]").dataset.copy = scName(rrk) || "";
  document.querySelector("[data-copy-target=ep-rerank-base]").dataset.copy = rrk ? apiBase : "";
  // The LiteLLM api_base for the reranker is one level shallower than every other string on this card, and the
  // failure when it is written wrong is a request to /v1/rerank/rerank that answers with a 404 naming no path.
  document.querySelector("[data-copy-target=ep-rerank-lbase]").dataset.copy = rrk ? origin : "";
  text("ep-rerank-lbase", rrk ? origin : null);
  text("ep-embed-model", scName(emb));
  text("ep-embed-base", emb ? apiBase : null);
  text("ep-embed-note", emb ? scNote(emb) : null);
  text("ep-rerank-model", scName(rrk));
  text("ep-rerank-base", rrk ? apiBase : null);
  text("ep-rerank-note", rrk ? scNote(rrk) : null);
  // Every paste block on this page is hard-wrapped at 68 characters -- the rule the perception card's blocks
  // already follow, now applied to these too, and for the same measured reason: at a 34rem column floor a code pane
  // is 544px wide, pre.code is 12px/1.6 mono at 7.22px per glyph, so a pane line holds (544-28)/7.22 ~ 71
  // characters (84 at the 638px these panes actually get on a wide screen). A line past that wraps mid-token, and
  // these blocks are copied by eye as well as by button. tests/render-about.mjs checks the RENDERED text, with the
  // interpolations expanded, against that cap.
  const agentEnv = `# OpenAI-compatible. The base ends in /v1; the SDK and\n`
    + `# LiteLLM take it as-is.\n`
    + `OPENAI_BASE_URL=${apiBase}\n`
    + `OPENAI_API_KEY=${s.key_needed ? "<your key, never printed here>" : "none"}\n`
    + `OPENAI_MODEL=${name}\n`
    + (routes.length ? `# the same base URL also answers:\n`
        + routes.map((r) => `#   ${r.path}${r.model ? ` (model ${r.model})` : ""}\n`).join("") : "")
    + `# reasoning is separate on this launch: content can come back\n`
    + `# empty if max_tokens all goes to reasoning_content`;
  $("agent-env").textContent = agentEnv;
  document.querySelector("[data-copy-target=agent-env]").dataset.copy = agentEnv;
  const curl = `curl ${apiBase}/chat/completions \\\n`
    + `  -H 'Content-Type: application/json'${s.key_needed ? ` \\\n  -H 'Authorization: Bearer $KEY'` : ""} \\\n`
    + `  -d '{"model": "${name}",\n`
    + `       "messages": [{"role": "user", "content": "hello"}],\n`
    + `       "max_tokens": 64, "temperature": 0}'`;
  $("curl").textContent = curl;
  document.querySelector("[data-copy-target=curl]").dataset.copy = curl;
  // The CPU serves get their own blocks for the same reason they get their own sections: the model name in the
  // chat block is not a name either of them accepts, and pasting it buys a 404 listing names the reader has never
  // seen. Every block spells the full path once: base + route, never route pasted onto a base that ends in one.
  const curlEmbed = emb ? `curl ${apiBase}/embeddings \\\n`
    + `  -H 'Content-Type: application/json' \\\n`
    + `  -d '{"model": "${scName(emb)}",\n`
    + `       "input": "text to embed"}'` : "";
  const curlRerank = rrk ? `curl ${apiBase}/rerank \\\n`
    + `  -H 'Content-Type: application/json' \\\n`
    + `  -d '{"model": "${scName(rrk)}",\n`
    + `       "query": "what the search was for",\n`
    + `       "documents": ["first candidate", "second candidate"]}'` : "";
  $("curl-embed").textContent = curlEmbed;
  $("curl-rerank").textContent = curlRerank;
  document.querySelector("[data-copy-target=curl-embed]").dataset.copy = curlEmbed;
  document.querySelector("[data-copy-target=curl-rerank]").dataset.copy = curlRerank;
  // The perception layer takes a launcher, not a request, so its call instructions arrive as strings in the
  // payload instead of being written here: the commands, the measured costs and the "this box does not have that
  // model" notes all come from serve/lib/percept-usage.py, next to the file table that stats which weights exist.
  // Typing them into this file would make the page a second claim about what serve/percept.sh takes.
  const per = s.perception || null;
  const phttp = (per && per.http) || null;
  const pblk = (id) => (per && (per.usage || []).find((x) => x.id === id)) || null;
  const pcmd = (id) => { const b = pblk(id); return b ? b.cmd : ""; };
  const pcap = (id) => { const b = pblk(id); return b ? b.caption : ""; };
  col("percept-card", !!(per && (per.usage || []).length));
  // one literal line per target, exactly as the curl buttons above: a wiring built from a loop hides a dead
  // Copy button from every checker, and a dead button is invisible on screen.
  $("sh-diar").textContent = pcmd("sh-diar");
  document.querySelector("[data-copy-target=sh-diar]").dataset.copy = pcmd("sh-diar");
  text("cap-sh-diar", pcap("sh-diar"));
  $("sh-asr").textContent = pcmd("sh-asr");
  document.querySelector("[data-copy-target=sh-asr]").dataset.copy = pcmd("sh-asr");
  text("cap-sh-asr", pcap("sh-asr"));
  $("sh-aed").textContent = pcmd("sh-aed");
  document.querySelector("[data-copy-target=sh-aed]").dataset.copy = pcmd("sh-aed");
  text("cap-sh-aed", pcap("sh-aed"));
  $("sh-tts").textContent = pcmd("sh-tts");
  document.querySelector("[data-copy-target=sh-tts]").dataset.copy = pcmd("sh-tts");
  text("cap-sh-tts", pcap("sh-tts"));
  $("sh-meeting").textContent = pcmd("sh-meeting");
  document.querySelector("[data-copy-target=sh-meeting]").dataset.copy = pcmd("sh-meeting");
  text("cap-sh-meeting", pcap("sh-meeting"));
  $("sh-flags").textContent = pcmd("sh-flags");
  document.querySelector("[data-copy-target=sh-flags]").dataset.copy = pcmd("sh-flags");
  text("cap-sh-flags", pcap("sh-flags"));
  const psm = (per && per.summary) || {};
  // Ordered for the two-pairs-per-row grid, and an even count so the last row is not half empty: identity and
  // runtime paths first (the three an operator copies), then one row per model group, then the total. Pairs fill
  // left-to-right, so an odd row count leaves a hole in the bottom-right of the card.
  const prows = (per && per.model_rows) || [];
  facts($("facts-percept"), [
    ["Weights", psm.model_dir || null, true],
    ["Absent", psm.missing && psm.missing.length ? psm.missing.join(", ") : "nothing: every group is present"],
    ["Cores", psm.cores || null],
    ["Runtime", psm.sherpa_home || null, true],
    ["Ledger", ((per && per.journal) || psm.journal) || null, true],
    ["Its own page", (per && per.page) || null, true],
    // The front's own URL is the one address a reader on the box dials to see what the endpoints accept: the
    // door's /v1/models is the engine's, and the audio ids live only on the front.
    ["HTTP front", (phttp && phttp.front) || null, true],
    ["HTTP models", (phttp && phttp.models_label) || null],
  ].concat(prows.map((r) => [r.label, r.value])).concat([
    ["On disk", psm.model_mb_total
      ? `${psm.model_mb_total.toLocaleString("en-US")} MB across ${prows.length} groups` : null],
  ]));
  // LiteLLM in the two shapes people actually use it: a proxy config, and a direct call. The `openai/` prefix is
  // what makes it treat this as an OpenAI-compatible endpoint, and the key is never inlined, only named. Since
  // 2026-11-15 this one port answers three families, so the config lists three deployments -- and the two lines a
  // person gets wrong by hand are the rerank provider (litellm's rerank API has no openai provider) and the depth
  // of its api_base (litellm appends `/rerank` itself). Both learned today from a failing proxy, not from docs.
  const kp = s.key_needed ? "os.environ/LITELLM_API_KEY" : "none";
  const kpy = s.key_needed ? "os.environ[\"LITELLM_API_KEY\"]" : "\"none\"";
  const yaml = `# litellm --config litellm.yaml --port 4000\nmodel_list:\n`
    + `  - model_name: ${name}\n    litellm_params:\n      model: openai/${name}\n`
    + `      api_base: ${apiBase}\n      api_key: ${kp}\n`
    + `      # max_tokens counts reasoning too: this serve reports\n`
    + `      # reasoning_tokens separately.`
    + (emb ? `\n\n  # a different process answering the same URL, and it answers\n`
        + `  # its own model name\n  - model_name: ${scName(emb)}\n    litellm_params:\n`
        + `      model: openai/${scName(emb)}\n      api_base: ${apiBase}\n`
        + `      api_key: ${kp}\n    model_info:\n      mode: embedding\n`
        + `      # else the proxy health-checks an embedding model with a\n`
        + `      # chat completion` : "")
    + (rrk ? `\n\n  # NOT openai/: litellm's rerank API has no openai provider\n`
        + `  # ("Unsupported provider: openai")\n  - model_name: ${scName(rrk)}\n`
        + `    litellm_params:\n      model: hosted_vllm/${scName(rrk)}\n`
        + `      api_base: ${origin}\n      api_key: ${kp}\n    model_info:\n`
        + `      mode: rerank\n      # api_base stops at the root: litellm appends\n`
        + `      # /rerank, so writing the route in here asks for\n`
        + `      # ${origin}/v1/rerank/rerank, which answers a 404 that\n`
        + `      # names no path.` : "");
  const py = `import litellm\nr = litellm.completion(\n    model="openai/${name}",\n`
    + `    api_base="${apiBase}",\n    api_key=${kpy},\n`
    + `    messages=[{"role": "user", "content": "hello"}],\n`
    + `    max_tokens=128,\n)\nm = r.choices[0].message\n`
    + `print(m.content)\n    # None when max_tokens was all spent on reasoning\n`
    + `print(getattr(m, "reasoning_content", None))\n`
    + `    # where ${rsn ? `--reasoning-parser ${rsn}` : "a reasoning parser"} puts it`
    + (emb ? `\n\nlitellm.embedding(\n    model="${scName(emb)}",\n`
        + `    api_base="${apiBase}", api_key=${kpy},\n    input=["text to embed"],\n)` : "")
    + (rrk ? `\nlitellm.rerank(\n    model="hosted_vllm/${scName(rrk)}",\n`
        + `    api_base="${origin}", api_key=${kpy},\n`
        + `    query="what the search was for",\n`
        + `    documents=["first", "second"],\n)` : "");
  for (const [id, text_] of [["litellm-yaml", yaml], ["litellm-py", py]]) $(id).textContent = text_;
  // Wired one by one rather than in the loop above: a copy button whose wiring is built from a template literal
  // is invisible to the static check that every data-copy-target in the markup gets a copy payload (the same
  // lesson the Monitor's slot table learned -- a write path the checker cannot see is a check that goes blind).
  document.querySelector("[data-copy-target=litellm-yaml]").dataset.copy = yaml;
  document.querySelector("[data-copy-target=litellm-py]").dataset.copy = py;
  // The perception layer's two HTTP blocks, and here rather than with the CLI blocks because they need `kp`: the
  // key form is one fact with one spelling on this page. The addresses stay markers in the payload for the reason
  // the curl blocks above spell the base out in full: an address belongs to the reader -- the origin that actually
  // answered this page, and the front's port, which arrives from the port map -- and a page that baked in a server
  // side address advertises a socket nobody can dial from where they are sitting.
  const psub = (txt) => txt.split("{{BASE}}").join(apiBase)
    .split("{{FRONT}}").join((phttp && phttp.front) || "")
    .split("{{KEY}}").join(kp);
  // The API reference: the same {{BASE}} / {{FRONT}} substitution as the curl blocks above, because its
  // examples carry the same markers and an unswept marker is a reader pasting a template.
  // The reference lives on the Connect card (it is where a caller looks), so it has to hide itself when this
  // payload does not describe the perception layer: a reference to a front that is not running is a document
  // about nothing, and an empty pane behind a summary is worse than no summary.
  col("api-ref", !!(per && (per.usage || []).length));
  $("api-asr").textContent = psub(pcmd("api-asr"));
  document.querySelector("[data-copy-target=api-asr]").dataset.copy = psub(pcmd("api-asr"));
  text("cap-api-asr", pcap("api-asr"));
  $("api-tts").textContent = psub(pcmd("api-tts"));
  document.querySelector("[data-copy-target=api-tts]").dataset.copy = psub(pcmd("api-tts"));
  text("cap-api-tts", pcap("api-tts"));
  const httpAudio = psub(pcmd("http-audio"));
  const httpLitellm = psub(pcmd("http-litellm"));
  $("http-audio").textContent = httpAudio;
  document.querySelector("[data-copy-target=http-audio]").dataset.copy = httpAudio;
  text("cap-http-audio", pcap("http-audio"));
  $("http-litellm").textContent = httpLitellm;
  document.querySelector("[data-copy-target=http-litellm]").dataset.copy = httpLitellm;
  text("cap-http-litellm", pcap("http-litellm"));

  facts($("facts-self"), [
    ["Dials upstream", s.upstream || null],
    ["Mode", s.mode === "proxy" ? "in the request path (recording)" : "watching /health, /v1/models, /metrics only"],
    ["Poll", isnum(s.poll_s) ? `${s.poll_s} s` : null],
    ["Records kept", String(s.requests_kept ?? 0)],
    ["Series read", isnum(s.metrics_seen) ? `${s.metrics_seen} vllm:* series` : null],
  ]);
  paintAlert(notifyPay);
  text("updated", `Read ${clock(s.at)}`);
}

// -- the alert channel ------------------------------------------------------------
// The Monitor asserts a hardware claim (`.r9700-state/ALERT.json`); this card decides whether anyone is TOLD.
// It is here rather than in an env file for two reasons: the webhook is a bearer credential for a group and must
// not live in a launcher that prints its own command line at every start, and the person who pastes it needs the
// answer to "will the robot take this?" -- a DingTalk robot refuses a wrong keyword or a dead token with HTTP 200
// and a JSON errcode, so "saved" and "working" are different facts and only a send tells them apart.
function paintAlert(nt) {
  const sec = $("alert-card");
  if (!nt) { sec.hidden = true; return; }              // no /api/notify: an older monitor build, no card
  sec.hidden = false;
  const ch = nt.channel || null, last = nt.last || null, res = (last || {}).result || null;
  facts($("facts-alert"), [
    ["Channel", ch ? `${ch.host}${ch.path} · token withheld`
         : "not set -- a raised alert stays on the Monitor and in alerts.jsonl, and nobody is pinged"],
    ["Keyword", ch ? ch.keyword : (nt.keyword_default || null)],
    ["@-ed", ch ? `${ch.at_users_n} userId(s), ${ch.at_mobiles_n} mobile(s)`
                + (ch.is_at_all ? ", and everyone" : "") : null],
    ["Saved", ch && ch.updated_at ? `${clock(ch.updated_at)}${ch.updated_by ? ` by ${ch.updated_by}` : ""}` : null],
    ["Last send", res ? (res.sent ? `accepted by the robot (${res.errmsg || "errcode 0"})`
            : `NOT delivered: ${res.error || `errcode ${res.errcode}`}`)
            : "never attempted -- use Send test"],
    ...(last && last.at ? [["Attempted at", clock(last.at)]] : []),
    ...(nt.notifier_error ? [["Notifier", nt.notifier_error]] : []),
    ...(nt.error ? [["Channel file", nt.error]] : []),
  ]);
  if (!alertBusy) {
    const out = $("notify-result");
    out.textContent = alertMsg
      || (ch ? "The channel is saved on the box (0600). Send test asks the robot and prints what it said."
             : "Paste the robot's webhook, then Send test. The message always carries the keyword; without it the "
                + "robot refuses the alert and nothing reaches the group.");
  }
}

async function saveNotify(what) {
  // what: "save" | "test" | "clear". A test with an empty webhook field uses the stored channel, so an operator
  // can re-check a channel they configured last week without pasting the secret out of a chat window again.
  const body = {token: (notifyPay || {}).token, keyword: $("notify-keyword").value.trim(),
                is_at_all: $("notify-atall").getAttribute("aria-checked") === "true"};
  // A blank @ field sends NOTHING rather than an empty list, so it means "keep what is stored": the page never
  // shows the stored mobiles back (they are personal data), and sending [] would silently unsubscribe them.
  const users = splitList($("notify-users").value), mobiles = splitList($("notify-mobiles").value);
  if (users.length) body.at_users = users;
  if (mobiles.length) body.at_mobiles = mobiles;
  if (what === "clear") body.clear = true;
  else {
    const w = $("notify-webhook").value.trim();
    if (w) body.webhook = w;
    else if (what === "save") { alertMsg = "Nothing to save: the webhook field is empty, and the saved channel "
                                         + "stays as it was."; paintAlert(notifyPay); return; }
  }
  alertBusy = true;
  alertMsg = what === "test" ? "sending…" : "saving…";
  paintAlert(notifyPay);
  try {
    const r = await api("/api/notify", body);
    const sent = r && r.sent;
    alertMsg = (r.cleared ? "channel cleared -- alerts stay on the page and in the ledger"
               : `saved to ${r.saved} (mode ${r.mode.replace("0o", "")})`) + (sent
               ? (sent.sent ? " · the robot accepted the test message"
                            : ` · the robot REFUSED it: ${sent.error || `errcode ${sent.errcode}`}`)
               : "");
    $("notify-webhook").value = "";                      // never leave a pasted secret sitting in a DOM field
    notifyPay = await api("/api/notify").catch(() => notifyPay);
  } catch (e) {
    alertMsg = `${what} failed: ${e.message}`;
  } finally {
    alertBusy = false;
    paintAlert(notifyPay);
  }
}

const splitList = (s) => String(s || "").split(/[,;\s]+/).map((x) => x.trim()).filter(Boolean);

async function load() {
  // /api/host on its own, like the sidecar and notify rows below. It used to sit inside one Promise.all with
  // /api/status and render() after it, so a single slow fetch threw before anything was painted and left every field
  // on its placeholder -- the same defect reported on the Monitor the same night (2026-12-08). The host row is a
  // fact about this box that does not change per tick, so keeping the last one beats blanking it.
  const [sr, hr] = await Promise.all([api("/api/status").catch((e) => ({ __err: e })),
                                      api("/api/host").catch(() => null)]);
  try {
    if (sr.__err) throw sr.__err;
    const s = sr;
    hostShown = hr || hostShown;                 // a box fact that does not change per tick: keep the last one
    // The two optional rows, each swallowed on its own. /api/sidecars exists only behind the gateway and a 404
    // means "this page is on the engine's own port"; /api/notify exists only on a build with the alert card. Neither
    // is a fault, and letting either reach notice() would put a red line on a page that is answering everything else.
    const [sc, nt] = await Promise.all([api("/api/sidecars").catch(() => null),
                                        api("/api/notify").catch(() => null)]);
    notifyPay = nt;
    assetsStale((s.assets || {}).fingerprint);   // the same pairing the Monitor reports: this tab's assets vs the
                                                 // files the serve is handing out now
    status = {...s, host: hostShown, sidecars: (sc && sc.sidecars) || []};
    $("api-key").value = apiKey;
    render();
    notice("");
  } catch (e) {
    notice(e.message);
    // The fields already on the page are from a real answer; say how old rather than replacing them with blanks.
    text("updated", status ? `Stale · retrying (last answer ${clock(status.at)})` : "Disconnected");
  }
}

function notice(message, info) {
  const el = $("error");
  el.hidden = !message;
  el.className = `notice${info ? " notice--info" : ""}`;
  if (message) el.textContent = message;
}

$("key-btn").onclick = () => { $("api-key").focus(); $("api-key").select(); };
$("key-save").onclick = async () => { setKey($("api-key").value); await load(); };
$("api-key").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); $("key-save").click(); } };
$("notify-save").onclick = () => saveNotify("save");
$("notify-test").onclick = () => saveNotify("test");
$("notify-clear").onclick = () => saveNotify("clear");
$("notify-atall").onclick = () => {
  const on = $("notify-atall").getAttribute("aria-checked") !== "true";
  $("notify-atall").setAttribute("aria-checked", on ? "true" : "false");
};
document.addEventListener("need-key", () => $("api-key").focus());
bindTheme();

(async function loop() {
  try { await load(); } catch (e) { notice(e.message); }   // load() catches; this keeps the finally running
  finally { setTimeout(loop, 5000); }
})();
document.addEventListener("visibilitychange", () => { if (!document.hidden) load().catch(() => {}); });
