#!/usr/bin/env bash
# 在安装目录内下载并核对公开的 ONNX 模型。不会读取云端密钥。
set -euo pipefail
cd "$(dirname "$0")/../.."
fetch() (
    local url=$1 dest=$2 sha=$3 part
    check() { printf '%s  %s\n' "$sha" "$1" | sha256sum --check -; }
    if [[ -f "$dest" ]]; then
        check "$dest"
        exit
    fi
    mkdir -p "$(dirname "$dest")"
    part=$(mktemp "$dest.part.XXXXXX")
    trap 'rm -f "$part"' EXIT
    curl -fSL --proto '=https' --proto-redir '=https' --retry 2 --connect-timeout 15 "$url" -o "$part"
    check "$part"
    mv "$part" "$dest"
)
case "${1:-}" in
  dino)
    fetch https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model_int8.onnx \
      .runtime/models/dinov2-small-int8.onnx dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc5638e0f09d61
    ;;
  world)
    base=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523
    dir=.runtime/research/v3
    fetch "$base/tokenizer.json" "$dir/tokenizer.json" \
      f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd
    fetch "$base/onnx/text_model_quantized.onnx" "$dir/text_model_quantized.onnx" \
      73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a
    fetch https://huggingface.co/Instemic/yolo-world-onnx/resolve/7e1d02c9467c32b141df81890737490764776785/yolov8s-worldv2.onnx \
      "$dir/yolov8s-worldv2.onnx" 381ced485b23ed8f06de3e82bb2745e1420c181c64f0a176784c34a959d550a1
    ;;
  *) echo '用法　bash offline/vision/fetch.sh dino|world' >&2; exit 2 ;;
esac
