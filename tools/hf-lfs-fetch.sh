#!/usr/bin/env bash
# Generalized version of ~/qwen4moe-fetch.sh: pull any HF repo's files with sha256 checked against the LFS oid the
# tree API reports. Same route conclusion as that script (and the same reasons, measured there): the Hub API goes
# through the LAN proxy (192.168.1.200:16236) because huggingface.co:443 is not reachable directly from this box,
# but the BYTES want the CDN with no proxy -- /resolve 302s to us.aws.cdn.hf.co, which is reachable directly, and the
# proxy stalls on big streams. --speed-time/--speed-limit so a crawling connection is retried, not nursed.
#
#   REPO=RadixArk/Qwen4-35B-A3B-Dflash2 DST=$HOME/models/Qwen4-35B-A3B-Dflash2 bash ~/hf-lfs-fetch.sh
#
# Non-LFS files (config.json, README) have no sha256 on the Hub -- the tree API's "sha" for those is a git blob
# sha1, not a content hash -- so they are size-checked and their sha256 is computed and recorded in a sidecar
# (.r9700-fetch.json) for provenance, exactly like the pack sidecars in ~/models.
set -uo pipefail

PROXY=${PROXY:-http://192.168.1.200:16236}
REPO=${REPO:?REPO=org/name}
DST=${DST:?DST=/path/to/dest}
TREE=${TREE:-/tmp/hf-tree-$(echo "$REPO" | tr '/' '_').json}
LIST=${LIST:-/tmp/hf-list-$(echo "$REPO" | tr '/' '_').tsv}
PAR=${PAR:-3}
MIRROR=${MIRROR:-0}

[ -s "$TREE" ] || { export https_proxy=$PROXY; curl -sS -m 60 "https://huggingface.co/api/models/$REPO/tree/main?recursive=true" -o "$TREE"; }
[ -s "$LIST" ] || python3 - "$TREE" > "$LIST" <<'EOF'
import json,sys
for f in sorted(json.load(open(sys.argv[1])), key=lambda x: x["path"]):
    if f["type"] != "file":
        continue
    lfs = f.get("lfs") or {}
    print(f["path"], f["size"], lfs.get("oid") or "-", sep="\t")
EOF

mkdir -p "$DST"

fetch_one() {
  path=$1; size=$2; want=$3
  out="$DST/$path"; part="$out.part"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(stat -c%s "$out")" = "$size" ] \
     && { [ "$want" = "-" ] || [ "$(sha256sum "$out" | awk '{print $1}')" = "$want" ]; }; then
    echo "$path  already there, $( [ "$want" = "-" ] && echo size || echo sha ) ok -- skip"; return 0
  fi
  for try in 1 2 3 4; do
    [ "$MIRROR" = 1 ] || { export https_proxy=$PROXY http_proxy=$PROXY; }
    [ "$MIRROR" = 1 ] && unset https_proxy http_proxy
    src="${MIRROR_URL:-https://huggingface.co/$REPO/resolve/main/$path}"
    url=$(curl -sS -m 30 -o /dev/null -D - "$src" | grep -im1 '^location:' | tr -d '\r' | awk '{print $2}')
    # Small non-LFS files are served inline (200, no redirect) -- the CDN hop only exists for LFS objects. Those
    # inline bodies must come through the proxy, because huggingface.co:443 is not reachable directly here.
    inline=0
    if [ -z "$url" ]; then url=$src; inline=1
    elif [ "${url:0:5}" != "https" ] && [ "${url:0:4}" != "http" ]; then
      # A relative Location (small files 307 to /api/resolve-cache/... on the same host) -- rebuild it, and it
      # still needs the proxy because the host is huggingface.co.
      proto=${src%%://*}; hostport=${src#*://}; url="$proto://${hostport%%/*}$url"; inline=1
    fi
    [ "$inline" = 1 ] && export https_proxy=$PROXY http_proxy=$PROXY || unset https_proxy http_proxy
    [ -n "$url" ] || { sleep 5; continue; }
    curl -sS -C - --speed-time 30 --speed-limit 2000000 -o "$part" "$url" >/dev/null 2>&1 || true
    unset https_proxy http_proxy
    have=$(stat -c%s "$part" 2>/dev/null || echo 0)
    if [ "$have" -gt "$size" ]; then
      echo "$path  .part is $have B, object is $size B -- two writers, discarding"; rm -f "$part"
    fi
    if [ "$have" = "$size" ]; then
      got=$(sha256sum "$part" | awk '{print $1}')
      if [ "$want" = "-" ] || [ "$got" = "$want" ]; then
        mv "$part" "$out"
        echo "$path  $(python3 -c "print(f'{$size/2**20:.1f} MiB')")  $( [ "$want" = "-" ] && echo "size ok sha256=$got" || echo 'sha ok' )"
        return 0
      fi
      echo "$path  SHA MISMATCH $got != $want -- refetch"; rm -f "$part"
    else
      echo "$path  try $try at $(($(stat -c%s "$part" 2>/dev/null || echo 0)/2**20))/$(($size/2**20)) MiB -- reconnecting"
    fi
  done
  echo "$path  FAILED at $(($(stat -c%s "$part" 2>/dev/null || echo 0)/2**20)) of $(($size/2**20)) MiB"; return 1
}
export -f fetch_one
export DST PROXY REPO MIRROR MIRROR_URL

n=$(wc -l < "$LIST")
echo "hf-lfs-fetch: $REPO -> $DST, $n files, $(python3 -c "import sys;print(f'{sum(int(l.split(chr(9))[1]) for l in open(\"$LIST\"))/2**20:.1f} MiB')"), $PAR at a time"
< "$LIST" xargs -d '\n' -P "$PAR" -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r p s w <<< "{}"; fetch_one "$p" "$s" "$w"'

# Provenance sidecar: what this directory is, where it came from, and the hash of every file in it.
python3 - "$REPO" "$DST" "$LIST" <<'EOF'
import hashlib, json, os, sys, time
repo, dst, listp = sys.argv[1], sys.argv[2], sys.argv[3]
want = {}
for ln in open(listp):
    p, s, w = ln.rstrip("\n").split("\t")
    want[p] = (int(s), w)
rows = {}
for p, (size, oid) in sorted(want.items()):
    fp = os.path.join(dst, p)
    if not os.path.exists(fp):
        continue
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    rows[p] = {"bytes": os.path.getsize(fp), "sha256": h.hexdigest(),
               "hub_lfs_oid": oid if oid != "-" else None, "verified_against_hub": oid != "-"}
out = {"repo": repo, "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "files": rows, "total_bytes": sum(r["bytes"] for r in rows.values())}
with open(os.path.join(dst, ".r9700-fetch.json"), "w") as f:
    json.dump(out, f, indent=2, sort_keys=True)
print(f"sidecar: {len(rows)}/{len(want)} files present, {out['total_bytes']/2**20:.1f} MiB -> {dst}/.r9700-fetch.json")
EOF
find "$DST" -name '*.part' -o -name '*.incomplete' | tee /tmp/hf-residue.txt | wc -l | xargs echo "residue (.part/.incomplete):"
du -sh "$DST"
