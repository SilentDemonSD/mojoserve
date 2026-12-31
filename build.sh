#!/bin/sh
set -e
cd "$(dirname "$0")"
mkdir -p build
[ -f web/build/index.html ] || (cd web && npm ci && npm run build)
python3 -c "
import gzip, pathlib
page = gzip.compress(pathlib.Path('web/build/index.html').read_bytes(), 9, mtime=0)
pathlib.Path('build/page.h').write_text(','.join(map(str, page)))
"

compile() {
    sed "s/mojoserve_main/mojoserve_$2/" mojo/mojoserve.mojo > "build/$1-$2.mojo"
    mojo build "build/$1-$2.mojo" -I mojo --emit object --target-triple "$3" --target-cpu "$4" ${5:+--target-features "$5"} -o "build/$1-$2.o"
}

program() {
    name=$1 triple=$2 target=$3 basic=$4 wide=$5
    shift 5
    compile "$name" basic "$triple" "$basic" &
    first=$!
    compile "$name" wide "$triple" "$wide"
    wait $first
    case $name in *-amd64)
        compile "$name" newest "$triple" "$wide" +avx512vnni
        set -- "build/$name-newest.o" "$@" ;;
    esac
    case $name in windows-*) end=.exe ;; *) end= ;; esac
    python3 -m ziglang cc -target "$target" -O2 -Wall -s -Ibuild -o "build/mojoserve-$name$end" \
        mojo/runtime.c "build/$name-basic.o" "build/$name-wide.o" "$@"
    ls -l "build/mojoserve-$name$end"
}

build() {
    case $1 in
    linux-amd64) program "$1" x86_64-unknown-linux-gnu x86_64-linux-musl x86-64-v3 x86-64-v4 -static ;;
    linux-arm64) program "$1" aarch64-unknown-linux-gnu aarch64-linux-musl generic cortex-a76 -static ;;
    windows-amd64) program "$1" x86_64-pc-windows-gnu x86_64-windows-gnu x86-64-v3 x86-64-v4 -lws2_32 -lshell32 -lapi-ms-win-core-synch-l1-2-0 ;;
    windows-arm64) program "$1" aarch64-pc-windows-gnu aarch64-windows-gnu generic cortex-a76 -lws2_32 -lshell32 -lapi-ms-win-core-synch-l1-2-0 ;;
    macos-amd64) program "$1" x86_64-apple-macosx13.0.0 x86_64-macos.13.0 x86-64-v3 x86-64-v4 ;;
    macos-arm64) program "$1" arm64-apple-macosx13.0.0 aarch64-macos.13.0 apple-m1 apple-m1 ;;
    check-*)
        python3 -m ziglang cc -target x86_64-linux-gnu -O2 -DMOJOSERVE_CHECK -c -o build/check.o mojo/runtime.c
        mojo build "mojo/checks/${1#check-}.mojo" -I mojo -Xlinker build/check.o -o "build/${1#check-}" ;;
    *) echo "unknown system: $1" >&2 && exit 1 ;;
    esac
}

for name in ${*:-linux-amd64}; do build "$name"; done
