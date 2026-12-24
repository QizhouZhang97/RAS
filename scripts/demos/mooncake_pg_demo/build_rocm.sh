#!/bin/bash
# 在 ROCm PyTorch 容器里编译带 PG 的 Mooncake（HIP），供 mooncake_pg_demo.py 使用。
#
# 用法（容器内）：bash build_rocm.sh /path/to/Mooncake [build 目录]
# 源码要用带 HIP PG 支持的分支，例如
#   https://github.com/AMD-yanfeiwang/Mooncake  分支 pg-hip-rdma
set -euo pipefail

SRC=${1:?用法: build_rocm.sh <Mooncake 源码目录> [build 目录]}
BUILD=${2:-$SRC/build}
PY=${PYTHON_BIN:-$(command -v python3)}

# ROCm 的位置：优先用环境变量，其次 /opt/rocm，最后是 pip 装的 ROCm SDK
ROCM=${ROCM_PATH:-}
if [ -z "$ROCM" ]; then
    if [ -d /opt/rocm ]; then
        ROCM=/opt/rocm
    else
        ROCM=$("$PY" -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')
    fi
fi
export ROCM_PATH=$ROCM HIP_PATH=$ROCM
export PATH=$ROCM/bin:$ROCM/llvm/bin:$PATH
export CMAKE_PREFIX_PATH=$ROCM${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}
echo "ROCm: $ROCM"

cd "$SRC"
git config --global --add safe.directory "*"
[ "${SKIP_DEPS:-0}" = 1 ] || bash dependencies.sh -y

cmake -G Ninja -S "$SRC" -B "$BUILD" \
    -DUSE_HIP=ON -DUSE_CUDA=OFF \
    -DWITH_PG=ON -DWITH_EP=OFF -DWITH_STORE_RUST=OFF -DWITH_CONDUCTOR=ON \
    -DENABLE_MULTI_PROTOCOL=ON \
    -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$PY"
cmake --build "$BUILD" -j"${MAX_JOBS:-32}"

# 打 wheel 并装进当前 Python
BUILD_DIR="$BUILD" "$SRC/scripts/build_wheel.sh"
"$PY" -m pip install --force-reinstall --no-deps "$(ls -t "$SRC"/mooncake-wheel/dist/*.whl | head -1)"
"$PY" -c 'from mooncake import pg; print("mooncake.pg 可用:", pg.__file__)'
