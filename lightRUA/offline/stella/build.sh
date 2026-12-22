#!/usr/bin/env bash
# Local-only build. Needs the native dependencies listed in docs/deployment.md.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p .runtime/stella/src
fetch() {
    if [ ! -f "$2" ]; then
        curl --fail --location --silent --show-error --retry 2 --max-time 180 "$1" -o "$2.partial"
        echo "$3  $2.partial" | sha256sum -c -
        mv "$2.partial" "$2"
    fi
    echo "$3  $2" | sha256sum -c -
}
(
cd .runtime/stella/src
fetch https://codeload.github.com/RainerKuemmerle/g2o/tar.gz/refs/tags/20230223_git g2o.tar.gz c8cf002f636ce2e83fc96f5e8257be4020cf1ae9f6a9d71838ec024f4d8a16cf
fetch https://codeload.github.com/stella-cv/stella_vslam/tar.gz/e445b5452535e781fdf6777ec33a06f5f8f5e416 slam-pinned.tar.gz 56af0b0cfaeec997f12650dba59d04823dc1d5f02f7b64093f83ee5112375b2e
fetch https://codeload.github.com/stella-cv/FBoW/tar.gz/c6e3c29e3332a0b0834021797e2aa4e8eb66a3c1 fbow-pinned.tar.gz 0287d5466a5ee16e31c974bf78c02d25888e9cf4db5b4fac681bd09f822b5349
fetch https://raw.githubusercontent.com/stella-cv/FBoW_orb_vocab/main/orb_vocab.fbow ../orb_vocab.fbow 310cdf3581b5dd5becfabd75823606e315b1f049f70e51fa23be05021dc4b107
mkdir -p g2o slam fbow
tar xf g2o.tar.gz -C g2o --strip-components=1
tar xf slam-pinned.tar.gz -C slam --strip-components=1
tar xf fbow-pinned.tar.gz -C fbow --strip-components=1
mkdir -p slam/3rd/tinycolormap/include
fetch https://raw.githubusercontent.com/yuki-koyama/tinycolormap/master/include/tinycolormap.hpp slam/3rd/tinycolormap/include/tinycolormap.hpp e3ab946f27dada9c7c4cb7e212fa09109a27bfd8533242d1294edfa0b4a1aeb9
)
(
set -e
cd .runtime/stella
export CMAKE_PREFIX_PATH="$PWD/install"
build() {
 name=$1
 shift
 cmake -S "src/$name" -B "build/$name" -DCMAKE_INSTALL_PREFIX="$CMAKE_PREFIX_PATH" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" "$@"
 cmake --build "build/$name" -j "${JOBS:-4}"
 cmake --install "build/$name"
}
build g2o -DG2O_USE_CHOLMOD=OFF -DG2O_USE_CSPARSE=ON -DG2O_USE_OPENGL=OFF -DG2O_USE_OPENMP=OFF -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF -DG2O_BUILD_LINKED_APPS=OFF -DG2O_BUILD_SLAM2D_TYPES=OFF -DG2O_BUILD_SLAM3D_ADDON_TYPES=OFF -DG2O_BUILD_ICP_TYPES=OFF
build fbow
build slam -DBUILD_TESTS=OFF -DUSE_PANGOLIN_VIEWER=OFF -DUSE_SOCKET_PUBLISHER=OFF

)
export CMAKE_PREFIX_PATH="$PWD/.runtime/stella/install"
cmake -S offline/stella -B .runtime/stella/build/replay -DCMAKE_BUILD_TYPE=Release && cmake --build .runtime/stella/build/replay
