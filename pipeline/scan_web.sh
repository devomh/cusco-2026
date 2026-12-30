#!/bin/sh
# Simplify and compress data/processed/cathedral_raw.glb into web/public/world/cathedral.glb.
set -e
cd "$(dirname "$0")/../web"
raw=../data/processed
t="pnpm exec gltf-transform"
$t weld $raw/cathedral_raw.glb $raw/step.glb
# With free borders the seams between the parts would tear open in a thousand tiny cracks.
$t simplify $raw/step.glb $raw/step.glb --ratio 0.4 --error 0.0005 --lock-border true
$t webp $raw/step.glb $raw/step.glb --quality 82
$t meshopt $raw/step.glb public/world/cathedral.glb --quantize-position 16 --quantize-texcoord 14
rm $raw/step.glb
