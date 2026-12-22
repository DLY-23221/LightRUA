#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p .runtime/models
tmp=$(mktemp -d .runtime/models/.nano.XXXXXX)
trap 'rm -f "$tmp/backbone" "$tmp/head"; rmdir "$tmp"' EXIT
base=https://raw.githubusercontent.com/HonglinChu/SiamTrackers/248663fde6bf7c40190cf10ee396d5662919ecd3/NanoTrack/models/nanotrackv2
for name in backbone head; do
    curl -fsSL --retry 2 "$base/nanotrack_${name}_sim.onnx" -o "$tmp/$name"
done
(cd "$tmp" && sha256sum -c - <<'EOF'
530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4  backbone
0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9  head
EOF
)
for name in backbone head; do
    mv "$tmp/$name" ".runtime/models/nano-$name.onnx"
done
