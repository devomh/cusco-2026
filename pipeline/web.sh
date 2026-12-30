#!/bin/sh
# Compress the models in data/processed/raw for the browser. With names: only those (near = the street tiles).
set -e
cd "$(dirname "$0")/../web"
raw=../data/processed/raw
export PATH="$PWD/node_modules/.bin:$PATH"
squeeze() {
  from="$raw/$1.glb"
  case $1 in world | plaza) node scripts/flatten.ts "$from" "$raw/$1.step.glb" > /dev/null; from="$raw/$1.step.glb" ;; esac
  gltf-transform webp "$from" "$raw/$1.step.glb" --quality 82 > /dev/null
  gltf-transform meshopt "$raw/$1.step.glb" "public/world/$1.glb" --level high --quantize-position 16 $([ "$1" = cuy ] && echo --quantize-color 16) | tail -1
  rm "$raw/$1.step.glb"
}
tiles() {
  mkdir -p public/world/near
  for old in public/world/near/*.glb; do [ -e "$raw/near/$(basename "$old")" ] || rm -f "$old"; done
  ls "$raw/near" | xargs -P 8 -I{} sh -c 'gltf-transform meshopt "$0/near/{}" "public/world/near/{}" --level high > /dev/null' "$raw"
}
pids=
for name in ${*:-world portals plaza compania front hills chapels cuy near}; do
  if [ "$name" = near ]; then tiles & else squeeze "$name" & fi
  pids="$pids $!"
done
for pid in $pids; do wait "$pid"; done
