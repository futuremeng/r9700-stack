#!/bin/bash
# COMPAT SHIM -- not a launch. The launcher this file used to be is `serve/native.sh`; the old name lied, because the
# script serves the Qwen4-35B-A3B pack and the NemotronH pack as well as Qwen3.8-Flash-Next, and `setup.py` builds its
# `--launch` list by globbing serve/*.sh and showing the file name as the claim (recipes()). Renaming it is therefore a
# fix at the entry point, not a cosmetic one -- but every note, CHANGELOG line, stored launch configuration and
# operator's muscle memory written before 2026-12-04 names THIS path, and this repo's history is meant to stay
# executable. So the old path runs, says what it is on stderr, and execs the real launcher with the same arguments and
# environment. It is in setup.py's recipe skip list, so the launch list offers one honest name rather than two.
echo "r9700: serve/native-flashnext.sh is now serve/native.sh -- this is a compat shim (STOP=1 and MODEL=... still work)." >&2
exec bash "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/native.sh" "$@"
