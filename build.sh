#!/bin/sh
set -e
cd "$(dirname "$0")"
mkdir -p build
[ -f web/build/index.html ] || (cd web && npm ci && npm run build)
python3 -c "
import gzip, pathlib
page = gzip.compress(pathlib.Path('web/build/index.html').read_bytes(), 9, mtime=0)
pathlib.Path('build/page.h').write_text(','.join(map(str, page)))
recipes = b'\n'.join(path.read_bytes() for path in sorted(pathlib.Path('recipes').glob('*.recipe')))
pathlib.Path('build/recipes.h').write_text(','.join(map(str, recipes)))
"

kernel() {
    name=$1 file=$2
    shift 2
    mojo build "mojo/gpu/$file.mojo" -I mojo/gpu -I mojo "$@" --emit asm --target-triple nvptx64-nvidia-cuda \
        --target-cpu "${CARD:-sm_53}" --target-features "${WORDS:-+ptx60}" -o "build/gpu-$name.ptx"
}

kernels() {
    rm -f build/gpu-*.ptx
    for grade in small:0 large:1 mixed:2; do
        for size in 1 4 8; do
            kernel "${grade%:*}_$size" multiply -D size=$size -D grade=${grade#*:} &
        done
        wait
        CARD=sm_80 WORDS=+ptx70 kernel "${grade%:*}_press" press -D size=16 -D grade=${grade#*:} &
        CARD=sm_80 WORDS=+ptx70 kernel "${grade%:*}_wide_press" press -D size=32 -D grade=${grade#*:} &
        wait
    done
    CARD=sm_80 WORDS=+ptx70 kernel attend_press attend_press -D slab=64 &
    CARD=sm_80 WORDS=+ptx70 kernel heads_press attend_press -D slab=128 &
    wait
    for pair in "score mix" "collect pick" "heed carry" experts; do
        for name in $pair; do kernel $name $name & done
        wait
    done
    for kind in play:63 play_shapes:34 play_levels:35 play_turns:46; do
        kernel "${kind%:*}" play -D kind=${kind#*:} &
    done
    wait
    python3 -c "
import pathlib, re
paths = sorted(pathlib.Path('build').glob('gpu-*.ptx'))
assert len(paths) == 28, 'a graphics kernel did not compile'
for name in 'gpu', 'press':
    head = text = ''
    for path in paths:
        if path.stem.endswith('_press') != (name == 'press'):
            continue
        code = re.sub(r'\s*(//.*)?\n\s*', '\n', path.read_text())
        start = re.search(r'\.address_size \d+', code).end()
        head = code[:start]
        text += re.sub(r'(\.visible \.entry )(?:multiply|attend_press|play)\b', r'\1' + path.stem[4:], code[start:])
    pathlib.Path('build/' + name + '.h').write_text(','.join(map(str, (head + text).encode())))
"
}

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
    case $name in *-amd64*)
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
    linux-amd64-gpu) program "$1" x86_64-unknown-linux-gnu x86_64-linux-gnu.2.27 x86-64-v3 x86-64-v4 -ldl -lpthread -lm ;;
    linux-arm64-gpu) program "$1" aarch64-unknown-linux-gnu aarch64-linux-gnu.2.27 generic cortex-a76 -ldl -lpthread -lm ;;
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

case "$*" in *windows* | *-gpu*) kernels ;; esac
for name in ${*:-linux-amd64}; do build "$name"; done
