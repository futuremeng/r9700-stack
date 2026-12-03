# serve/lib/ports.sh -- ONE port allocation for the whole stack, read the same way by every launcher.
#
# Source it AFTER serve/lib/localenv.sh (the machine-local file is this box's override layer) and before the
# launcher's own port lines. It answers four questions and owns the answers:
#
#   r9k_port NAME        the port this box allocated to NAME -- empty when nothing asked for that thing
#   r9k_ports            the resolved map: "NAME port knob=... source=env|file|repo" per line
#   r9k_port_check       one line per COLLISION among the ports in play; rc 1 if there is one
#   r9k_sidecar_state    the gateway's SIDECAR_STATE value, built from the map (one Monitor card per watcher)
#
# Why this is a file instead of a comment: the ports were literals in six files, and two of those literals
# disagreed. The NAMES disagreed worse than the numbers did:
#
#   * PORT is the ENGINE's port to serve/native-flashnext.sh and serve/webui.sh and THIS sidecar's port to
#     serve/embed.sh. native.env therefore says PORT=8180 (the engine moved there on 2026-11-15 so the door
#     could own 8080) -- and serve/embed.sh sources the same file, so `bash serve/embed.sh` started its
#     llama-server on 8180 against the running engine and pointed -m at the 27B checkpoint directory. That
#     regression is tests/test_sidecars.py (b).
#   * WATCH_PORT means 8091 to serve/embed-watch.sh and 8094 to serve/percept-watch.sh, so one typed
#     WATCH_PORT=... moved whichever watcher the caller had not meant.
#
# So: one name per thing that binds, one default per name, and the spelling each launcher accepts listed here
# rather than remembered per file. Core ranges stay with the launchers (embed.sh owns 16-31 / 32-47,
# percept.sh owns 48-63 -- serve/cpu-sidecars.md's budget); this file only ever spends ports.
#
# The allocation, in the order a reader meets it (the LAN socket first, then the loopback group behind it):
#
#   DOOR          8080  serve/gateway.py       the ONLY address on the LAN; NO repo default -- a box that does
#                                               not declare it runs no door (that is setup.py's rule for "does
#                                               this box have a front door at all": env_file_var)
#   ENGINE        8080  serve/*.sh             loopback on this box, where native.env puts it at 8180
#   MONITOR       +1    serve/webui.sh         ENGINE+1, the standalone page that survives the engine
#   EMBED         8090  serve/embed.sh TASK=embed
#   EMBED_WATCH   +1    serve/embed-watch.sh   :8091
#   RERANK        8092  serve/embed.sh TASK=rerank
#   RERANK_WATCH  +1    serve/embed-watch.sh   :8093
#   PERCEPT_WATCH 8094  serve/percept-watch.sh journal-driven; the CLI sidecars it reports bind no port
#   PERCEPT       8095  serve/percept-api.sh   the perception layer's HTTP front: /v1/audio/transcriptions
#                                              and /v1/audio/speech, each request shelled to serve/percept.sh
#
# The two rules that keep the map true:
#   (1) a derived default is derived at read time, so moving ENGINE to 8180 moves MONITOR to 8181 without a
#       second edit -- and moving it onto 8090 makes r9k_port_check refuse, rather than letting two serves race
#       for one socket where the loser dies in the bind while its health loop congratulates the winner (the
#       rc=0 lie embed.sh recorded on 2026-11-15).
#   (2) every row prints where its value came from (env / the machine-local file / the repo default), because
#       "which of my three places set this port" is the question that made this file necessary.

# The names, in the order the table above reads. Anything iterating the map uses this list.
R9K_PORT_NAMES="DOOR ENGINE MONITOR EMBED EMBED_WATCH RERANK RERANK_WATCH PERCEPT_WATCH PERCEPT"

# The knob a caller (or the machine-local file) may type for a name, most specific first. In ONE place so a
# launcher's `${X:-}` line, setup.py's `NAME=` regex and this map are reading the same fact.
r9k_knobs() {
  case "$1" in
    DOOR)          echo "GATEWAY_PORT" ;;
    ENGINE)        echo "PORT" ;;
    MONITOR)       echo "WEBUI_PORT" ;;
    EMBED)         echo "EMBED_PORT" ;;
    EMBED_WATCH)   echo "EMBED_WATCH_PORT WATCH_PORT" ;;   # WATCH_PORT = embed-watch's legacy spelling
    RERANK)        echo "RERANK_PORT" ;;
    RERANK_WATCH)  echo "RERANK_WATCH_PORT" ;;
    PERCEPT_WATCH) echo "PERCEPT_WATCH_PORT WATCH_PORT" ;;
    PERCEPT)       echo "PERCEPT_PORT" ;;
    *) echo "" ;;
  esac
}

# Did THIS launcher decline a name? serve/lib/localenv.sh's LOCAL_ENV_DROP says the file's value is somebody
# else's fact: serve/embed.sh drops PORT and MODEL, because in native.env those two spell the GPU launch. A
# dropped knob is then invisible to the map -- including a value the CALLER typed under it, which is right:
# `PORT=8123 bash serve/embed.sh` is the embedder's port, not the engine's.
_r9k_live() {
  local k
  for k in ${LOCAL_ENV_DROP:-}; do [ "$k" = "$1" ] && return 1; done
  return 0
}

# Is this ROW in play for this launcher? A name whose every knob it declined is not: ask embed.sh what the
# engine's port is and it has genuinely no answer, so the row must neither print a number nor take part in a
# collision. (The orchestrator -- serve/sidecars.sh -- declines nothing, and it is the one that checks the
# engine against the door.)
_r9k_mine() {
  local k live=0
  for k in $(r9k_knobs "$1"); do _r9k_live "$k" && live=1; done
  [ "$live" = 1 ]
}

# Where a value came from: the file (serve/lib/localenv.sh records the names it supplied), else the
# environment, else the repo default below.
_r9k_origin() {
  local n="$1" k kk
  kk=$(r9k_knobs "$n")
  for k in ${R9K_LOCAL_ENV_SET:-}; do
    case " $kk " in *" $k "*) echo "file:${R9K_LOCAL_ENV_FILE}"; return ;; esac
  done
  for k in $kk; do
    _r9k_live "$k" || continue
    eval "local v=\${$k:-}"; [ -n "$v" ] && { echo "env"; return; }
  done
  echo "repo"
}

# The repo default for a name; "" means "this box did not ask for that thing".
_r9k_default() {
  case "$1" in
    DOOR)          echo "" ;;                        # declared by the box, never assumed
    ENGINE)        echo 8080 ;;
    MONITOR)       local e; e=$(_r9k_resolved ENGINE); [ -n "$e" ] && echo $((e + 1)) || echo "" ;;
    EMBED)         echo 8090 ;;
    EMBED_WATCH)   local e; e=$(_r9k_resolved EMBED); [ -n "$e" ] && echo $((e + 1)) || echo "" ;;
    RERANK)        echo 8092 ;;
    RERANK_WATCH)  local e; e=$(_r9k_resolved RERANK); [ -n "$e" ] && echo $((e + 1)) || echo "" ;;
    PERCEPT_WATCH) echo 8094 ;;
    PERCEPT)       echo 8095 ;;
    *) echo "" ;;
  esac
}

# Resolve one name: a live knob (typed or from the file) wins, then the repo default. A number that is not a
# number is caught by r9k_port_check, not here: a launcher printing one port should not die on a typo in a
# row it never reads.
_r9k_resolved() {
  local n="$1" k v
  _r9k_mine "$n" || return 0
  for k in $(r9k_knobs "$n"); do
    _r9k_live "$k" || continue
    eval "v=\${$k:-}"
    [ -n "$v" ] && { echo "$v"; return; }
  done
  _r9k_default "$n"
}

r9k_port() { _r9k_resolved "$1"; }

# The whole map as this launcher can honestly answer it. `serve/sidecars.sh STATUS` and the About page print
# this; a row this launcher declined prints "-" with the reason, so an empty cell is never a guess.
r9k_ports() {
  local n v
  for n in $R9K_PORT_NAMES; do
    if ! _r9k_mine "$n"; then
      printf '%-14s %-6s knob=%-22s %s\n' "$n" "-" "$(r9k_knobs "$n" | tr ' ' ',')" \
        "not this launcher's (LOCAL_ENV_DROP)"
      continue
    fi
    v=$(_r9k_resolved "$n")
    printf '%-14s %-6s knob=%-22s %s\n' "$n" "${v:--}" "$(r9k_knobs "$n" | tr ' ' ',')" "$(_r9k_origin "$n")"
  done
}

# The Monitor's card list, from the map: one card per watcher that has a state.json to read. The NAME half of
# each pair is the route the door answers on, so the card's label comes from the map too (gateway.py's
# _state_pairs splits on the first = before the ://).
r9k_sidecar_state() {
  local out="" n url route
  for n in EMBED_WATCH RERANK_WATCH PERCEPT_WATCH; do
    url=$(_r9k_resolved "$n"); [ -n "$url" ] || continue
    case "$n" in
      EMBED_WATCH)   route=/v1/embeddings ;;
      RERANK_WATCH)  route=/v1/rerank ;;
      PERCEPT_WATCH) route=/diarize ;;
    esac
    [ -n "$out" ] && out="$out,"
    out="$out$route=http://127.0.0.1:$url/state.json"
  done
  printf '%s\n' "$out"
}

# Collisions, in map order, named on both sides, printed once per pair. Optional name list = the scope the
# caller cares about; the whole map is the default, because a name's row costs nothing to read and a
# collision outside the caller's scope is still worth knowing before a socket is bound.
r9k_port_check() {
  local n p q bad=0 seen="" done_pairs=""
  for n in ${*:-$R9K_PORT_NAMES}; do
    _r9k_mine "$n" || continue
    p=$(_r9k_resolved "$n")
    case "$p" in ''|*[!0-9]*)
      [ -n "$p" ] && { echo "collision: $n is not a port number: '$p'"; bad=1; }
      continue ;;
    esac
    seen="$seen$p $n"$'\n'
  done
  while read -r p n _; do
    [ -n "$p" ] || continue
    other=$(printf '%s' "$seen" | awk -v p="$p" -v n="$n" '$1==p && $2!=n {print $2}' | sort | tr '\n' ' ')
    other=${other% }
    [ -n "$other" ] || continue
    # one line per pair, not one per direction: the pair key is the two names sorted.
    q=$(printf '%s\n%s\n' "$n" "$other" | sort | tr '\n' '/')
    case "$done_pairs" in *" $q "*) continue ;; esac
    echo "collision: :$p claimed by $n and by $other"
    case "$n/$other" in
      *EMBED_WATCH*PERCEPT_WATCH*|*PERCEPT_WATCH*EMBED_WATCH*)
        echo "    WATCH_PORT is the legacy spelling of EMBED_WATCH_PORT (:8091); the perception page takes
    PERCEPT_WATCH_PORT (:8094). One typed WATCH_PORT moves both -- that is why the map has two names." ;;
    esac
    done_pairs="$done_pairs $q "
    bad=1
  done <<< "$seen"
  # The engine's two spellings must agree: native.env carries both PORT and ENGINE_PORT, and a file that
  # moves one and not the other is a box whose Monitor polls a port nothing listens on.
  if _r9k_mine ENGINE && [ -n "${ENGINE_PORT:-}" ] && [ "$ENGINE_PORT" != "$(_r9k_resolved ENGINE)" ]; then
    # A warning, not a refusal: a typed PORT is the caller saying "the serve I mean is the one on THAT port"
    # (serve/webui.sh watching a second launch is the ordinary case), and a map that overrode an explicit
    # answer would be the map making the caller's decision for him. What it must not be is silent: the box
    # that puts ENGINE_PORT in its file and moves PORT by hand is the box whose death-watcher then polls a
    # port nothing listens on.
    echo "warning: ENGINE_PORT=$ENGINE_PORT but ENGINE resolves to $(_r9k_resolved ENGINE) (the engine's knob is PORT)"
  fi
  [ "$bad" = 0 ]
}

# A refusal that names the fix, in the file the fix belongs in.
r9k_port_refuse() {
  local scope=""
  [ "$#" -gt 1 ] && scope="${*:2}"
  echo "$1: the port map says no." >&2
  r9k_ports | sed 's/^/  /' >&2
  r9k_port_check $scope | sed 's/^/  /' >&2
  echo "  fix it in one place: the knobs above, in the environment or in ${R9K_LOCAL_ENV_FILE:-$HOME/.config/r9700-stack/native.env}" >&2
  exit 1
}
