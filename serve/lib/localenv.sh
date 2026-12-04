# serve/lib/localenv.sh -- source this box's machine-local env file WITHOUT overriding what the caller exported.
#
# Every launcher used to say `set -a; . "$LOCAL_ENV"; set +a`, which makes the file an OVERRIDE rather than a
# default: `GATEWAY_PORT=8090 bash serve/gateway.sh` got 8080 back because the file says 8080, and serve/webui.sh's
# own documented usage line (`PORT=8100 bash serve/webui.sh  # a second launch on 8100 -> monitor on 8101`) silently
# watched 8180 on this box. It is also the order setup.py does NOT read: `launcher_var` asks the environment first,
# then the file, then the script's default, which is precisely how a tool and a launcher come to disagree about what
# a launch MEANS (notes/launch-methodology.md §10 is the whole argument for the file existing).
#
# So: a box fact is still a box fact -- it is just a default. Everything the caller already exported survives,
# untouched, and the file fills only the names nobody typed. `set -a` is kept, because the file's facts belong to
# the child processes too, not only to the script that sourced it.
#
# LOCAL_ENV_DROP names the facts that are NOT this process's facts. native.env carries PORT=8180 and MODEL=
# .../Qwen3.8-27B because the GPU launch is what this box runs; serve/embed.sh sources the same file and used to
# inherit both, which is how `bash serve/embed.sh` came to ask llama-server for the 27B checkpoint on the
# engine's own port. A launcher that owns its own port and its own weights says so:
# `LOCAL_ENV_DROP="PORT MODEL"` before the source, and its own defaults answer instead -- while a value the
# CALLER typed still wins, because the keep-list below runs on the environment, not on the file.
: "${LOCAL_ENV:=$HOME/.config/r9700-stack/native.env}"
if [ -f "$LOCAL_ENV" ]; then
  _r9k_alt=""
  for _r9k_d in ${LOCAL_ENV_DROP:-}; do
    _r9k_alt="${_r9k_alt:+$_r9k_alt|}$_r9k_d"
  done
  # what the file supplies, minus what this launcher declined to inherit: serve/lib/ports.sh prints that
  # provenance per name (env / file / repo default), which is the question this file used to make unanswerable.
  R9K_LOCAL_ENV_FILE="$LOCAL_ENV"
  R9K_LOCAL_ENV_SET=$(sed -n -E 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' \
                      "$LOCAL_ENV" | sort -u)
  _r9k_keep=()
  for _r9k_n in $R9K_LOCAL_ENV_SET; do
    if [ -n "${!_r9k_n+set}" ]; then _r9k_keep+=("$_r9k_n=${!_r9k_n}"); fi
  done
  if [ -n "$_r9k_alt" ]; then
    set -a; . <(sed -E "/^[[:space:]]*(export[[:space:]]+)?($_r9k_alt)=/d" "$LOCAL_ENV"); set +a
    _r9k_set=""
    for _r9k_n in $R9K_LOCAL_ENV_SET; do
      case " ${LOCAL_ENV_DROP} " in *" $_r9k_n "*) continue ;; esac
      _r9k_set="$_r9k_set$_r9k_n "
    done
    R9K_LOCAL_ENV_SET="$_r9k_set"
  else
    set -a; . "$LOCAL_ENV"; set +a
  fi
  for _r9k_kv in ${_r9k_keep[@]+"${_r9k_keep[@]}"}; do
    export "${_r9k_kv%%=*}=${_r9k_kv#*=}"
  done
  # Said once per process TREE, not once per launcher: serve/sidecars.sh sources the file and then starts six
  # children that source the same file, and each of them would otherwise report the same twenty-odd names it
  # left alone. The marker rides down in the environment, which is exactly the fact being reported.
  # To STDERR, because a source-then-echo caller captures stdout as a value: tests/test_webui.py reads the port
  # map with `. serve/lib/localenv.sh; . serve/lib/ports.sh; r9k_port PERCEPT`, and this notice glued in front of
  # the number made that answer "local env: ...\n8095" -- not a digit, and the About page's front URL went empty.
  if [ -z "${R9K_LOCAL_ENV_NOTED:-}" ]; then
    export R9K_LOCAL_ENV_NOTED=1
    if [ ${#_r9k_keep[@]} -gt 0 ]; then
      echo "local env: $LOCAL_ENV (${#_r9k_keep[@]} name(s) already in the environment left alone: ${_r9k_keep[*]%%=*})" >&2
    else
      echo "local env: $LOCAL_ENV" >&2
    fi
  fi
fi
