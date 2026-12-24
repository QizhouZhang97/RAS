#!/bin/bash
# 编译并运行 two_worlds.c。
# 用法：bash run.sh [Mooncake 源码目录] [build 目录]
# 需要一份已经编好的 libmooncake_pg.so（带 PG 的 Mooncake，见 ../scripts/demos/mooncake_pg_demo/build_rocm.sh）。
set -euo pipefail
cd "$(dirname "$0")"

SRC=${1:-/apps/qizzhang/Mooncake-hip}
BUILD=${2:-$SRC/build}
LIB=$BUILD/mooncake-pg/src
[ -f "$LIB/libmooncake_pg.so" ] || { echo "找不到 $LIB/libmooncake_pg.so"; exit 1; }

# libmooncake_pg.so 依赖 glog / gflags。系统里没有时，免 root 下载 deb 解压到 deps/。
DEPS=$PWD/deps/usr/lib/x86_64-linux-gnu
if ! ldconfig -p | grep -q 'libglog.so.0' && [ ! -f "$DEPS/libglog.so.0" ]; then
    mkdir -p deps/debs && (cd deps/debs && apt download libgoogle-glog0v5 libgflags2.2)
    for f in deps/debs/*.deb; do dpkg -x "$f" deps; done
fi
export LD_LIBRARY_PATH=$LIB:$DEPS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# HIP 版 PG 目前只支持主机内存传输，不设这个变量 Context 初始化会直接报错
export MC_HIP_HOST_TRANSPORT=${MC_HIP_HOST_TRANSPORT:-1}

gcc -O1 -g -Wall -Wextra -o two_worlds two_worlds.c \
    -I"$SRC/mooncake-pg/include" -L"$LIB" -lmooncake_pg \
    -Wl,--allow-shlib-undefined -Wl,-rpath,"$LIB"

exec ./two_worlds
