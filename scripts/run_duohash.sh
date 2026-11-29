#!/usr/bin/env bash
#
# Build and run the benchmark of DuoHash, an external implementation of spaced k-mer hashing that
# the results compare against, see results/README.md.
#
# The benchmark is that of our fork of DuoHash, at a fixed commit, which this script clones into
# build-bench/duohash/src/ and checks out, once. It builds it with CMake (the fork sets -O3) in
# build-bench/duohash/<compiler>/, and runs it three times, from its example/ folder, where it
# reads its masks. The output folder gets run1.csv to run3.csv, the time and memory of each run
# (with the other output of the run on stderr) in run1_time.txt to run3_time.txt, best_of_3.csv
# with the lowest time of each row, see scripts/duohash_best_of_3.py, and the system and build in
# sys_info.txt. Each run takes a few
# minutes and about 6 GB of memory. Requires git, CMake, a C++ compiler, and python3. Written for
# bash 3.2, which macOS ships.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_duohash.sh [options]

Builds the benchmark of the DuoHash fork and runs it three times.

Options:
  --compiler <name>   C++ compiler to build with, e.g. g++ or clang++. Default: that of CMake.
  --cpu <n>           Run on this CPU only, pinned via taskset (Linux).
  --output <dir>      Folder for the results. Required, unless --download-only.
  --source <dir>      A clone of the fork at its commit, instead of build-bench/duohash/src/.
  --download-only     Only clone the fork, and print the path of the clone, for other runs to use
                      via --source.
  -h, --help          Show this help.
EOF
}

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://github.com/lczech/DuoHash.git"
COMMIT="7d640427678395a80c7b6fa82b8afdd4edb228e7"
COMPILER=""
CPU=""
OUTPUT=""
SOURCE=""
DOWNLOAD_ONLY=0

while [ $# -gt 0 ]; do
    case "$1" in
        --compiler|--cpu|--output|--source)
            if [ $# -lt 2 ]; then
                echo "Error: $1 needs a value." >&2
                exit 1
            fi
            ;;
    esac
    case "$1" in
        --compiler)    COMPILER="$2"; shift 2 ;;
        --cpu)         CPU="$2"; shift 2 ;;
        --output)      OUTPUT="$2"; shift 2 ;;
        --source)      SOURCE="$2"; shift 2 ;;
        --download-only) DOWNLOAD_ONLY=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "Error: unknown option '$1'." >&2; usage >&2; exit 1 ;;
    esac
done

# ------------------------------------------------------------------------
#   Source
# ------------------------------------------------------------------------

for tool in git cmake python3; do
    if ! command -v "$tool" > /dev/null 2>&1; then
        echo "Error: $tool is not installed." >&2
        exit 1
    fi
done

# The clone is made in a folder of its own, and renamed once it is at the commit, so that an
# interrupted clone is not taken for a finished one.
if [ -z "$SOURCE" ]; then
    SOURCE="${REPO_ROOT}/build-bench/duohash/src"
    if [ ! -d "$SOURCE" ]; then
        echo "Cloning ${URL}" >&2
        mkdir -p "$(dirname "$SOURCE")"
        rm -rf "${SOURCE}.part"
        git clone --quiet "$URL" "${SOURCE}.part"
        git -C "${SOURCE}.part" checkout --quiet "$COMMIT"
        mv "${SOURCE}.part" "$SOURCE"
    fi
fi
if [ "$(git -C "$SOURCE" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
    echo "Error: '$SOURCE' is not a clone of the DuoHash fork at commit ${COMMIT};" \
        "remove it to clone it again." >&2
    exit 1
fi
SOURCE="$(cd "$SOURCE" && pwd)"

if [ "$DOWNLOAD_ONLY" -eq 1 ]; then
    echo "$SOURCE"
    exit 0
fi
if [ -z "$OUTPUT" ]; then
    echo "Error: --output is required." >&2
    exit 1
fi

# ------------------------------------------------------------------------
#   Build
# ------------------------------------------------------------------------

# The fork writes its benchmark program into its example/ folder, the same for each compiler, so
# it is copied into the build folder of the compiler right after the build. It is removed before
# the build, so that the build always links it, instead of taking the program of another compiler
# for up to date.
BUILD="${REPO_ROOT}/build-bench/duohash/$(basename "${COMPILER:-default}")"
CMAKE_ARGS=()
if [ -n "$COMPILER" ]; then
    CMAKE_ARGS=( -DCMAKE_CXX_COMPILER="$COMPILER" )
fi
echo "Building the DuoHash benchmark in ${BUILD}" >&2
cmake -S "$SOURCE" -B "$BUILD" ${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"} > /dev/null
rm -f "${SOURCE}/example/benchmark"
cmake --build "$BUILD" --target benchmark > /dev/null
cp "${SOURCE}/example/benchmark" "${BUILD}/benchmark"

# ------------------------------------------------------------------------
#   Run
# ------------------------------------------------------------------------

PIN=()
if [ -n "$CPU" ]; then
    if ! command -v taskset > /dev/null 2>&1; then
        echo "Error: --cpu needs taskset, which is not available." >&2
        exit 1
    fi
    PIN=( taskset -c "$CPU" )
fi

# The time and memory of each run, via the time program, whose option for that differs.
TIME=()
if [ -x /usr/bin/time ]; then
    if [ "$(uname -s)" = "Darwin" ]; then
        TIME=( /usr/bin/time -l )
    else
        TIME=( /usr/bin/time -v )
    fi
else
    echo "Note: /usr/bin/time not found, running without the time and memory of each run." >&2
fi

mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"
CXX_PATH="$(grep '^CMAKE_CXX_COMPILER:' "${BUILD}/CMakeCache.txt" | cut -d= -f2-)"
{
    echo "Date:      $(date +%Y-%m-%dT%H:%M:%S)"
    echo "System:    $(uname -a)"
    if [ "$(uname -s)" = "Darwin" ]; then
        echo "CPU:       $(sysctl -n machdep.cpu.brand_string)"
        echo "Memory:    $(( $(sysctl -n hw.memsize) / 1048576 )) MiB"
    else
        echo "CPU:       $(grep -m 1 "model name" /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
        echo "Memory:    $(awk '/MemTotal/ { print int($2 / 1024) }' /proc/meminfo) MiB"
    fi
    echo "Compiler:  ${CXX_PATH}, $("$CXX_PATH" --version | head -n 1)"
    echo "DuoHash:   ${URL} at $(git -C "$SOURCE" log -1 --format='%h %s')"
    echo "CMake:     $(cmake --version | head -n 1), build type" \
        "'$(grep '^CMAKE_BUILD_TYPE:' "${BUILD}/CMakeCache.txt" | cut -d= -f2-)', the fork sets -O3"
    if [ ${#PIN[@]} -gt 0 ]; then
        echo "Pinning:   ${PIN[*]}"
    fi
} > "${OUTPUT}/sys_info.txt"

# From example/, where the program finds its masks, in Seeds/.
cd "${SOURCE}/example"
for i in 1 2 3; do
    echo "DuoHash run ${i} of 3, into ${OUTPUT}" >&2
    if ! ${TIME[@]+"${TIME[@]}"} ${PIN[@]+"${PIN[@]}"} "${BUILD}/benchmark" \
            > "${OUTPUT}/run${i}.csv" 2> "${OUTPUT}/run${i}_time.txt"; then
        cat "${OUTPUT}/run${i}_time.txt" >&2
        echo "Error: DuoHash run ${i} failed, see above." >&2
        exit 1
    fi
done
python3 "${REPO_ROOT}/scripts/duohash_best_of_3.py" "$OUTPUT"
