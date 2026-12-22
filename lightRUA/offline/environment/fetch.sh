#!/bin/sh
# Public Depth Anything V2 Small ONNX. Never install a partial or unverified file.
set -eu
cd "$(dirname "$0")"/../..
mkdir -p .runtime/models
cd .runtime/models
base=https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx
case "${1:-fp32}" in
    fp32)
        file=model.onnx
        dest=depth-v2-small.onnx
        expected=afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c ;;
    uint8)
        file=model_quantized.onnx
        dest=depth-v2-small-u8.onnx
        expected=fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d ;;
    *) echo "Expected fp32 or uint8" >&2
       exit 2 ;;
esac
check() { printf '%s  %s\n' "$expected" "$1" | sha256sum -c -; }
if test -e "$dest"; then
    check "$dest"
    exit
fi
curl -fSL -C - "$base/$file" -o "$dest.part"
check "$dest.part"
mv "$dest.part" "$dest"
