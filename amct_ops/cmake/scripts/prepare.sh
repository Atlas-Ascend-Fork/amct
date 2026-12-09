#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------------------------------------
set -euo pipefail

require_option_value() {
    local opt="$1"
    if [ $# -lt 2 ] || [ -z "${2:-}" ] || [[ "$2" == -* ]]; then
        echo "Error: Option $opt requires a non-empty value" >&2
        exit 1
    fi
}

is_prepare_option() {
    case "$1" in
        -s|-b|-p|--autogen-dir|--build-open-project|--binary-out-dir|\
        --impl-out-dir|--op-build-tool|--ascend-cmake-dir|--tiling-key|\
        --ops-compile-options|--check-compatible|--ascend-compute_unit|\
        --ascend-op_name|--op_debug_config|--enable_ccache)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

require_option_compile_value() {
    local opt="$1"
    if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "Error: Option $opt requires a non-empty value" >&2
        exit 1
    fi
    if is_prepare_option "$2"; then
        echo "Error: Option $opt cannot take prepare option $2 as its value" >&2
        exit 1
    fi
}

CPU_NUM=$(($(cat /proc/cpuinfo | grep "^processor" | wc -l)*2))
JOB_NUM="-j${CPU_NUM}"

while [[ $# -gt 0 ]]; do
    case $1 in
    -s)
        require_option_value "$@"
        PATH_TO_SOURCE="$2"
        shift 2
        ;;
    -b)
        require_option_value "$@"
        PATH_TO_BUILD="$2"
        shift 2
        ;;
    -p)
        require_option_value "$@"
        ASCEND_CANN_PACKAGE_PATH="$2"
        shift 2
        ;;
    --autogen-dir)
        require_option_value "$@"
        ASCEND_AUTOGEN_DIR="$2"
        shift 2
        ;;
    --build-open-project)
        require_option_value "$@"
        BUILD_OPEN_PROJECT="$2"
        shift 2
        ;;
    --binary-out-dir)
        require_option_value "$@"
        ASCEND_BINARY_OUT_DIR="$2"
        shift 2
        ;;
    --impl-out-dir)
        require_option_value "$@"
        ASCEND_IMPL_OUT_DIR="$2"
        shift 2
        ;;
    --op-build-tool)
        require_option_value "$@"
        OP_BUILD_TOOL="$2"
        shift 2
        ;;
    --ascend-cmake-dir)
        require_option_value "$@"
        ASCEND_CMAKE_DIR="$2"
        shift 2
        ;;
    --tiling-key)
        require_option_value "$@"
        TILING_KEY="$2"
        shift 2
        ;;
    --ops-compile-options)
        require_option_compile_value "$@"
        OPS_COMPILE_OPTIONS="$2"
        shift 2
        ;;
    --check-compatible)
        require_option_value "$@"
        CHECK_COMPATIBLE="$2"
        shift 2
        ;;
    --ascend-compute_unit)
        require_option_value "$@"
        ASCEND_COMPUTE_UNIT="$2"
        shift 2
        ;;
    --ascend-op_name)
        require_option_value "$@"
        ASCEND_OP_NAME="$2"
        shift 2
        ;;
    --op_debug_config)
        require_option_value "$@"
        OP_DEBUG_CONFIG="$2"
        shift 2
        ;;
    --enable_ccache)
        require_option_value "$@"
        ENABLE_CCACHE="$2"
        shift 2
        ;;
    *)
        break
        ;;
    esac
done

function clean() {
    if [ -n "${PATH_TO_BUILD}" ];then
        rm -rf -- "${PATH_TO_BUILD}"
        mkdir -p -- "${PATH_TO_BUILD}"
    fi
}

function convert_string() {
    local _input=$1
    _output=$(echo $_input | sed 's/::/;/g')
    echo "${_output}"
}

function set_env() {
    CONVERT_TILING_KEY="$(convert_string ${TILING_KEY})"

    CONVERT_OPS_COMPILE_OPTIONS="$(convert_string ${OPS_COMPILE_OPTIONS})"

    CONVERT_ASCEND_COMPUTE_UNIT="$(convert_string ${ASCEND_COMPUTE_UNIT})"

    CONVERT_ASCEND_OP_NAME="$(convert_string ${ASCEND_OP_NAME})"
}

function build() {
    cd -- "${PATH_TO_BUILD}"
    cmake ${PATH_TO_SOURCE} \
        -DBUILD_OPEN_PROJECT=${BUILD_OPEN_PROJECT} \
        -DPREPARE_BUILD=ON \
        -DCUSTOM_ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} \
        -DASCEND_AUTOGEN_DIR=${ASCEND_AUTOGEN_DIR} \
        -DASCEND_BINARY_OUT_DIR=${ASCEND_BINARY_OUT_DIR} \
        -DASCEND_IMPL_OUT_DIR=${ASCEND_IMPL_OUT_DIR} \
        -DOP_BUILD_TOOL=${OP_BUILD_TOOL} \
        -DASCEND_CMAKE_DIR=${ASCEND_CMAKE_DIR} \
        -DCHECK_COMPATIBLE=${CHECK_COMPATIBLE} \
        -DTILING_KEY="${CONVERT_TILING_KEY}" \
        -DOPS_COMPILE_OPTIONS="${CONVERT_OPS_COMPILE_OPTIONS}" \
        -DASCEND_COMPUTE_UNIT=${CONVERT_ASCEND_COMPUTE_UNIT} \
        -DASCEND_OP_NAME=${CONVERT_ASCEND_OP_NAME} \
        -DENABLE_CCACHE=${ENABLE_CCACHE} \
        -DOP_DEBUG_CONFIG=${OP_DEBUG_CONFIG}

    make ${JOB_NUM} prepare_build
}

function main() {
    clean
    set_env
    build
}

main
