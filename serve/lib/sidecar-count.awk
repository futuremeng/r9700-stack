#!/usr/bin/awk -f
# serve/lib/sidecar-count.awk -- from serve/sidecars.sh STATUS's own lines: how many residents are up, how many
# processes that is, and which names. One program, so the receipt and `STATUS` cannot drift about what "up" means.
#
# STATUS states a resident as a line() row:  "  embed   :8090   16-31   1 instance(s)". printf's fourth argument
# is "1 instance(s)", so the count lands in the field BEFORE the word and the word alone is the last field --
# reading $NF gets the string, and reading a fixed column index breaks the first time cores is "-" or a port is
# absent. $(NF-1) is the only position that survives both. bench/quant_ab.sh writes the answer into its receipt, because a tok/s number needs a
# witness for what shared the box while it was taken (serve/cpu-sidecars.md budgets core ranges and pinned RAM
# beside the engine).
#
# usage: awk -f serve/lib/sidecar-count.awk <STATUS output>     -> "<residents> <processes> <name name ...>"
#        tests/test_sidecars.py feeds it a fixture and checks all three fields.

/instance\(s\)/ {
  if (NF < 2) next
  n = $(NF - 1)
  gsub(/[^0-9]/, "", n)                       # an empty field counts as zero, which is a skip, not an error
  if (n + 0 > 0) {
    c++; tot += n
    names = (names == "" ? $1 : names " " $1)
  }
}
END { printf "%d %d %s\n", c + 0, tot + 0, names }