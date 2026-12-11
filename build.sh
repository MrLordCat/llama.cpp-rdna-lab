#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./build.sh [--build-dir DIR] [--jobs N] [--clean]

Configure and build the Vulkan llama-server on Linux.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }
build_dir=build-vulkan
jobs=0
clean=0
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --build-dir|--jobs)
            option=$1
            (($# >= 2)) || die "missing value for $option"
            if [[ $option == --build-dir ]]; then build_dir=$2; else jobs=$2; fi
            shift 2 ;;
        --clean) clean=1; shift ;;
        *) die "unknown argument: $1 (use --help for usage)" ;;
    esac
done
[[ -n $build_dir ]] || die '--build-dir must not be empty'
[[ $jobs =~ ^[0-9]+$ ]] || die '--jobs must be a non-negative integer'
jobs=${jobs#"${jobs%%[!0]*}"}
jobs=${jobs:-0}
if [[ $jobs == 0 ]]; then jobs=$(nproc) || die 'cannot determine CPU count'; fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n ${VULKAN_SDK:-} && -d $VULKAN_SDK/bin ]]; then export PATH="$VULKAN_SDK/bin:$PATH"; fi

missing=0
if ! command -v cmake >/dev/null 2>&1; then
    printf '%s\n' 'missing: cmake - install cmake (Ubuntu/Debian: cmake; Fedora: cmake)' >&2
    missing=1
fi
if command -v ninja >/dev/null 2>&1; then
    generator=Ninja
else
    generator='Unix Makefiles'
    printf '%s\n' 'note: ninja not found; using Unix Makefiles (install ninja-build for Ninja)'
    if ! command -v make >/dev/null 2>&1; then
        printf '%s\n' 'missing: make - install make or ninja-build (Ubuntu/Debian and Fedora)' >&2
        missing=1
    fi
fi
if command -v g++ >/dev/null 2>&1; then
    compiler=$(command -v g++)
elif command -v clang++ >/dev/null 2>&1; then
    compiler=$(command -v clang++)
    if command -v clang >/dev/null 2>&1; then
        export CC=clang CXX=clang++
    else
        printf '%s\n' 'missing: clang - install clang, or install g++ (Ubuntu/Debian: g++; Fedora: gcc-c++)' >&2
        missing=1
    fi
else
    compiler=''
    printf '%s\n' 'missing: C++ compiler - install g++ (Ubuntu/Debian: g++; Fedora: gcc-c++) or clang' >&2
    missing=1
fi
if ! command -v glslc >/dev/null 2>&1; then
    printf '%s\n' 'missing: glslc - install glslc (Ubuntu/Debian and Fedora) or the Vulkan SDK' >&2
    missing=1
fi
if ! { command -v pkg-config >/dev/null 2>&1 && pkg-config --exists vulkan; } &&
   [[ ! -f /usr/include/vulkan/vulkan.h && ! -f ${VULKAN_SDK:-/nonexistent}/include/vulkan/vulkan.h ]]; then
    printf '%s\n' 'missing: Vulkan headers/loader - install libvulkan-dev (Ubuntu/Debian) or vulkan-loader-devel (Fedora), or the Vulkan SDK' >&2
    missing=1
fi
((missing == 0)) || exit 1
printf 'cmake : %s\n' "$(command -v cmake)"
printf 'C++   : %s\n' "$compiler"
printf 'glslc : %s\n' "$(command -v glslc)"

if ((clean)) && [[ -e $build_dir || -L $build_dir ]]; then
    [[ -d $build_dir && ! -L $build_dir ]] || die "refusing to clean a non-directory or symlink: $build_dir"
    build_abs=$(cd -- "$build_dir" && pwd -P)
    [[ $build_abs != / ]] || die "refusing to clean the filesystem root: $build_dir"
    repo_abs=$(pwd -P)
    case "$repo_abs/" in
        "$build_abs/"*) die "refusing to clean the repository or one of its parent directories: $build_dir" ;;
    esac
    rm -rf -- "$build_dir"
fi

cmake -S . -B "$build_dir" -G "$generator" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build_dir" --target llama-server -j "$jobs"
printf '\nbuilt: %s/bin/llama-server\n' "$build_dir"
printf '%s\n' 'next : ./serve.sh q6   (or q4, qwen38; add --dry-run to only see the plan)'
