#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

set -e

BASEPATH=$(cd -- "$(dirname -- "$0")" && pwd) || { echo "Error: cannot determine BASEPATH." >&2; exit 1; }
case "${BASEPATH}" in
  /*) ;;
  *) echo "Error: invalid BASEPATH '${BASEPATH}'." >&2; exit 1 ;;
esac
BUILD_PATH="${BASEPATH}/build/"
UT_TARGETS=("amct_utest")
TMP_PATH="${BASEPATH}/tmp/"

# print usage message
usage() {
  echo "Usage:"
  echo "  bash build.sh [-h | --help] [-v | --verbose] [-j<N>]"
  echo "                [--cann_3rd_lib_path=<PATH>] [--output_path=<PATH>]"
  echo ""
  echo "Options:"
  echo "    -h, --help        Print usage"
  echo "    -v, --verbose     Display build command"
  echo "    -j<N>             Set AMCT build threads, default is the detected host logical CPU count"
  echo "    --build-type=<TYPE>"
  echo "                      Specify build type (TYPE options: Release/Debug), Default: Release"
  echo "    --pkg             Build full amct package (amct_pytorch + graph)"
  echo "    --torch           Build amct_pytorch package only"
  echo "    --experimental    Include experimental features in the package (use with --pkg or --torch)"
  echo "    --cann_3rd_lib_path=<PATH>"
  echo "                      Set ascend third_party package install path, default ./third_party"
  echo "    --output_path=<PATH>"
  echo "                      Set output path, default ./build_out"
  echo "    -u, --utest       Build and run all unit tests"
  echo "    --cov             Enable coverage"
  echo "    --asan            Enable AddressSanitizer"
  echo ""
}

# validate positive integer option value (1..2147483647)
validate_positive_int() {
  local opt="$1"
  local val="$2"
  case "${val}" in
    '' | *[!0-9]*)
      echo "Error: Invalid value '${val}' for option ${opt} (expected a positive integer)" >&2
      usage >&2
      exit 1
      ;;
  esac
  local stripped="${val}"
  while [ "${#stripped}" -gt 1 ] && [ "${stripped#0}" != "${stripped}" ]; do
    stripped="${stripped#0}"
  done
  local overflow=0
  if [ "${#stripped}" -gt 10 ]; then
    overflow=1
  elif [ "${#stripped}" -eq 10 ]; then
    local head="${stripped%?}"
    local tail="${stripped#${head}}"
    if [ "${head}" -gt 214748364 ] || { [ "${head}" -eq 214748364 ] && [ "${tail}" -gt 7 ]; }; then
      overflow=1
    fi
  fi
  if [ "${stripped}" = "0" ] || [ "${overflow}" -ne 0 ]; then
    echo "Error: Invalid value '${val}' for option ${opt} (expected integer in 1..2147483647)" >&2
    usage >&2
    exit 1
  fi
  PARSED_POSITIVE_INT="${stripped}"
}

# validate non-empty path option and resolve safely
resolve_option_path() {
  local opt="$1"
  local raw="$2"
  local allow_missing="${3:-true}"
  local reject_spaces="${4:-false}"
  if [ -z "${raw}" ]; then
    echo "Error: Option ${opt} requires a non-empty path" >&2
    usage >&2
    exit 1
  fi
  local resolved=""
  if [ "${allow_missing}" = "true" ]; then
    if realpath -m -- / >/dev/null 2>&1; then
      resolved="$(realpath -m -- "${raw}")" || { echo "Error: Failed to resolve path '${raw}' for ${opt}" >&2; exit 1; }
    else
      resolved="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${raw}")" || { echo "Error: Failed to resolve path '${raw}' for ${opt}" >&2; exit 1; }
    fi
    if { [ -e "${resolved}" ] || [ -L "${resolved}" ]; } && [ ! -d "${resolved}" ]; then
      echo "Error: Path '${raw}' for ${opt} exists and is not a directory" >&2
      usage >&2
      exit 1
    fi
  else
    if [ ! -d "${raw}" ]; then
      echo "Error: Path '${raw}' for ${opt} does not exist or is not a directory" >&2
      exit 1
    fi
    resolved="$(realpath -- "${raw}" 2>/dev/null)" || { echo "Error: Path '${raw}' for ${opt} cannot be resolved" >&2; exit 1; }
  fi
  if [ "${reject_spaces}" = "true" ]; then
    case "${resolved}" in
      *[[:space:]]*)
        echo "Error: Invalid ${opt} '${resolved}': spaces are not supported." >&2
        exit 1
        ;;
    esac
  fi
  printf '%s\n' "${resolved}"
}

# reject unsafe --output_path targets (/, repository root, or its ancestors)
validate_output_path() {
  local opt="$1"
  local raw="$2"
  local resolved
  resolved="$(resolve_option_path "${opt}" "${raw}" "true" "false")" || exit 1
  local base_real
  base_real="$(realpath -- "${BASEPATH}" 2>/dev/null || printf '%s\n' "${BASEPATH}")"
  if [ "${resolved}" = "/" ] || [ "${resolved}" = "${base_real}" ] || [ "${resolved}" = "${BASEPATH}" ]; then
    echo "Error: Invalid ${opt} '${raw}' (resolves to unsafe directory '${resolved}')" >&2
    usage >&2
    exit 1
  fi
  case "${base_real}" in
    "${resolved}/"*)
      echo "Error: Invalid ${opt} '${raw}' (resolves to ancestor directory '${resolved}' of repository root)" >&2
      usage >&2
      exit 1
      ;;
  esac
  local workdir
  for workdir in build dist tmp amctgraph .git; do
    if [ "${resolved}" = "${base_real}/${workdir}" ]; then
      echo "Error: Invalid ${opt} '${raw}' (conflicts with internal working directory '${resolved}')" >&2
      usage >&2
      exit 1
    fi
    case "${resolved}" in
      "${base_real}/${workdir}/"*)
        echo "Error: Invalid ${opt} '${raw}' (conflicts with internal working directory '${resolved}')" >&2
        usage >&2
        exit 1
        ;;
    esac
  done
  printf '%s\n' "${resolved}"
}

# clean only dedicated build_out directory or AMCT-owned artifacts inside custom output_path
prepare_output_dir() {
  local default_out
  default_out="$(realpath -m -- "${BASEPATH}/build_out" 2>/dev/null || printf '%s\n' "${BASEPATH}/build_out")"
  local current_out
  current_out="$(realpath -m -- "${OUTPUT_PATH}" 2>/dev/null || printf '%s\n' "${OUTPUT_PATH}")"
  if [ "${current_out}" = "${default_out}" ] && [ -d "${OUTPUT_PATH}" ]; then
    echo "${OUTPUT_PATH} exist, delete old path"
    rm -rf -- "${OUTPUT_PATH:?}"
  elif [ -d "${OUTPUT_PATH}" ]; then
    rm -rf -- "${OUTPUT_PATH:?}/amct_package"
    rm -f -- "${OUTPUT_PATH:?}"/cann-amct_*.tar.gz "${OUTPUT_PATH:?}"/amct_pytorch-*.tar.gz
  fi
  echo "create path ${OUTPUT_PATH}"
  mkdir -p -- "${OUTPUT_PATH}"
}

# parse and set options
checkopts() {
  VERBOSE=""
  THREAD_NUM=$(grep -c ^processor /proc/cpuinfo)
  BUILD_TYPE="Release"
  VERSION=""

  OUTPUT_PATH="${BASEPATH}/build_out/"

  # Process the options
  parsed_args=$(getopt -a -o j:hvu -l help,verbose,pkg,torch,experimental,utest,cov,asan,build-type:,cann_3rd_lib_path:,output_path: -- "$@") || {
    usage
    exit 1
  }

  eval set -- "$parsed_args"

  while true; do
    case "$1" in
      -h | --help)
        usage
        exit 0
        ;;
      -j)
        validate_positive_int "-j" "$2"
        THREAD_NUM="${PARSED_POSITIVE_INT}"
        shift 2
        ;;
      -v | --verbose)
        VERBOSE="VERBOSE=1"
        shift
        ;;
      --cann_3rd_lib_path)
        CANN_3RD_LIB_PATH="$(resolve_option_path "$1" "$2" "false" "true")" || exit 1
        shift 2
        ;;
      --pkg)
        ENABLE_PACKAGE=TRUE
        shift
        ;;
      --torch)
        ENABLE_PYTORCH_PACKAGE=TRUE
        shift
        ;;
      --experimental)
        ENABLE_EXPERIMENTAL=TRUE
        shift
        ;;
      --output_path)
        OUTPUT_PATH="$(validate_output_path "$1" "$2")" || exit 1
        shift 2
        ;;
      --build-type)
        case "$2" in
          Release | Debug) ;;
          *)
            echo "Error: Invalid value '$2' for option '--build-type' (expected Release or Debug)" >&2
            usage >&2
            exit 1
            ;;
        esac
        BUILD_TYPE="$2"
        shift 2
        ;;
      -u | --utest)
        ENABLE_TEST=TRUE
        ENABLE_COVERAGE=TRUE
        shift
        ;;
      --cov)
        ENABLE_COVERAGE=TRUE
        shift
        ;;
      --asan)
        ENABLE_ASAN=TRUE
        shift
        ;;
      --)
        shift
        break
        ;;
      *)
        echo "Undefined option: $1"
        usage
        exit 1
        ;;
    esac
  done
}

build() {
  echo "create build directory and build amct";
  local cache="${BUILD_PATH}/CMakeCache.txt"
  if [ -f "${cache}" ]; then
    local cached_type cached_exp cached_asan
    cached_type=$(grep -oP '(?<=CMAKE_BUILD_TYPE:STRING=).*' "${cache}" 2>/dev/null || true)
    cached_exp=$(grep -oP '(?<=ENABLE_EXPERIMENTAL:UNINITIALIZED=).*' "${cache}" 2>/dev/null || true)
    cached_asan=$(grep -oP '(?<=ENABLE_ASAN:UNINITIALIZED=).*' "${cache}" 2>/dev/null || true)
    if [ "${cached_type}" != "${BUILD_TYPE}" ] \
    || [ "${cached_exp}" != "${ENABLE_EXPERIMENTAL:-}" ] \
    || [ "${cached_asan}" != "${ENABLE_ASAN:-}" ]; then
      echo "Build config changed, cleaning build cache..."
      rm -rf "${BUILD_PATH:?}"
    fi
  fi
  mkdir -p ${BUILD_PATH}

  cd "${BUILD_PATH}"
  echo "----------------BUILD_PATH  "${BUILD_PATH}"  ----------------"
  echo "----------------TOP_DIR  "${BASEPATH}"  ----------------"
  echo "----------------CMAKE_BUILD_TYPE  "${BUILD_TYPE}"  ----------------"
  echo "----------------ASCEND_HOME_PATH  "${ASCEND_HOME_PATH}"  ----------------"
  echo "----------------CANN_3RD_LIB_PATH  "${CANN_3RD_LIB_PATH}"  ----------------"

  cmake ${CMAKE_ARGS} ..

  make all ${VERBOSE} -j${THREAD_NUM}
  if [ $? -ne 0 ]
  then
    echo "execute command: make ${VERBOSE} -j${THREAD_NUM}."
    return 1
  fi
  echo "Build success!"

  # Torch-only 模式由上层函数完成打包，这里仅做编译
  if [[ "$ENABLE_PYTORCH_PACKAGE" == "TRUE" ]]; then
    return 0
  fi

  prepare_output_dir
  mkdir -p -- "${OUTPUT_PATH}/amct_package"
  mkdir -p -- "${OUTPUT_PATH}/amct_package/amct_pytorch"
  cp ${BASEPATH}/dist/*.tar.gz "${OUTPUT_PATH}/amct_package/amct_pytorch/"
  cp -r ${BASEPATH}/amctgraph/* "${OUTPUT_PATH}/amct_package/"

  VERSION=$(awk -F'=' '/^Version=/ {print $2}' ../version.info)
  echo "package ${VERSION}"
  SYS="$(uname -s)"
  PACKAGE_NAME="cann-amct_${VERSION}_${SYS,,}-$(uname -m).tar.gz"
  TAR_FILE="${OUTPUT_PATH}/${PACKAGE_NAME}"
  TARGET_DIR="${OUTPUT_PATH}/amct_package"
  tar -czf "${TAR_FILE}" -C "${TARGET_DIR}" .
  echo "tar -czf ${TAR_FILE} -C ${TARGET_DIR} ."

  if [ -f "${TAR_FILE}" ];then
    echo "package amct run success"
  else
    echo "package amct run failed"
    return 1
  fi

  rm -rf "${BASEPATH:?}/dist"
  rm -rf "${BASEPATH:?}"/amct_pytorch/*.egg-info
  [ -n "${TARGET_DIR}" ] && rm -rf "${TARGET_DIR}"
  rm -rf "${BASEPATH:?}/amctgraph"
}

assemble_cmake_args() {
  if [[ "$ENABLE_ASAN" == "TRUE" ]]; then
    set +e
    echo 'int main() {return 0;}' | gcc -x c -fsanitize=address - -o asan_test >/dev/null 2>&1
    if [ $? -ne 0 ]; then
      echo "This environment does not have the ASAN library, no need enable ASAN"
      ENABLE_ASAN=FALSE
    else
      $(rm -f asan_test)
      CMAKE_ARGS="$CMAKE_ARGS -DENABLE_ASAN=TRUE"
    fi
    set -e
  fi
  echo "$(uname -m)-$(uname -s)"
  PREX="$(uname -m)-$(uname -s)"
  echo "${PREX}"
  LOWER_PREX=$(echo "${PREX}" | tr '[:upper:]' '[:lower:]')
  echo "$LOWER_PREX"
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_PACKAGE=${ENABLE_PACKAGE}"
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_TEST=${ENABLE_TEST}"
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_UT_EXEC=${ENABLE_UT_EXEC}"
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_COVERAGE=${ENABLE_COVERAGE}"
  CMAKE_ARGS="$CMAKE_ARGS -DENABLE_EXPERIMENTAL=${ENABLE_EXPERIMENTAL}"
  CMAKE_ARGS="$CMAKE_ARGS -DCANN_3RD_LIB_PATH=${CANN_3RD_LIB_PATH}"
  CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
  CMAKE_ARGS="$CMAKE_ARGS -DTOP_DIR=${BASEPATH}"
  CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_VERBOSE_MAKEFILE=ON"
  CMAKE_ARGS="$CMAKE_ARGS -DASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
  CMAKE_ARGS="$CMAKE_ARGS -DPREX=${LOWER_PREX}"
  CMAKE_ARGS="$CMAKE_ARGS -DBUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG=ON"
}

clean_build() {
  if [ -d "${BUILD_PATH}" ]; then
    rm -rf "${BUILD_PATH:?}"/*
  fi
  if [ -d "${TMP_PATH}" ]; then
    rm -rf "${TMP_PATH:?}"/*
  fi
}

clean_build_out() {
  if [ -d "${OUTPUT_PATH}" ]; then
    rm -rf "${OUTPUT_PATH:?}"/*
  fi
}

build_package() {
  echo "--------------- build package start ---------------"
  # 清理 dist/ 避免残留旧构建产物导致重复文件
  rm -rf "${BASEPATH:?}/dist"
  bash install_graph.sh --cann_3rd_lib_path=${CANN_3RD_LIB_PATH}
  build || { echo "Build failed."; exit 1; }
  echo "--------------- build package end ---------------"
}

build_pytorch_package() {
  echo "--------------- build amct_pytorch package start ---------------"
  rm -rf "${BASEPATH:?}/dist"
  build || { echo "Build failed."; exit 1; }
  prepare_output_dir
  cp ${BASEPATH}/dist/*.tar.gz "${OUTPUT_PATH}/"

  if ls "${OUTPUT_PATH}"/*.tar.gz >/dev/null 2>&1; then
    echo "package amct_pytorch run success"
  else
    echo "package amct_pytorch run failed"
    return 1
  fi

  rm -rf "${BASEPATH:?}/dist"
  rm -rf "${BASEPATH:?}"/amct_pytorch/*.egg-info
  echo "--------------- build amct_pytorch package end ---------------"
}

build_ut() {
  echo $dotted_line
  echo "Start to build ut"
  # clean_build

  git submodule init && git submodule update
  if [ ! -d "${BUILD_PATH}" ]; then
    mkdir -p "${BUILD_PATH}"
  fi

  if [ ! -d "${TMP_PATH}" ]; then
    mkdir -p "${TMP_PATH}"
  fi

  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  cd "${BUILD_PATH}" && cmake ${CMAKE_ARGS} ..
  cmake --build . --target ${UT_TARGETS[@]} -- ${VERBOSE} -j $THREAD_NUM
  find "${BASEPATH:?}/" -name __pycache__ -exec rm -rf {} +
  rm -rf "${BASEPATH:?}/tmp/"
  rm -rf "${BASEPATH:?}/tests/amct_pytorch/amct_log/"
  if [[ ${ENABLE_COVERAGE} == "TRUE" ]]; then
    echo "Coverage XML written to ${BUILD_PATH}/coverage.xml"
  fi
}

main() {
  cd "${BASEPATH}"
  echo "----------------BASEPATH  ${BASEPATH}  ----------------"
  checkopts "$@"
  g++ -v
  assemble_cmake_args
  echo "CMAKE_ARGS: ${CMAKE_ARGS}"
  echo "----------------OUTPUT_PATH  ${OUTPUT_PATH}  ----------------"
  if [[ "$ENABLE_PYTORCH_PACKAGE" == "TRUE" ]]; then
    build_pytorch_package
  elif [[ "$ENABLE_PACKAGE" == "TRUE" ]]; then
    build_package
  fi
  if [[ "$ENABLE_TEST" == "TRUE" ]]; then
    build_ut
  fi
  echo "---------------- Build finished ----------------"
}

main "$@"
