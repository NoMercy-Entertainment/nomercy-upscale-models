#!/bin/bash
# Tests of build.sh: it gives exactly the files of a release, each with the
# SHA-256 written in it, and it refuses everything else.
#
#   tests/build.test.sh [weights cache dir]
#
# Needs python3 with torch and numpy, curl and sha256sum. The weights are
# downloaded once into the cache dir (work/weights unless given).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
cache="${1:-$root/work/weights}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fails=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; [ $# -gt 1 ] && echo "      $2"; fails=$((fails + 1)); }

MODELS="AnimeSR_v2.gguf RealESRGAN_x2plus.gguf RealESRGAN_x4plus.gguf realesr-animevideov3.gguf realesr-general-x4v3.gguf"
# in the order of the bytes, whatever the machine's language
FILES="AnimeSR_v2.gguf AnimeSR_v2.gguf.sha256 NOTICE-animesr-models.md NOTICE-realesrgan-models.md RealESRGAN_x2plus.gguf RealESRGAN_x2plus.gguf.sha256 RealESRGAN_x4plus.gguf RealESRGAN_x4plus.gguf.sha256 realesr-animevideov3.gguf realesr-animevideov3.gguf.sha256 realesr-general-x4v3.gguf realesr-general-x4v3.gguf.sha256"

# 1. a build gives the files of a release, and nothing else
name="a build gives the five models, a .sha256 for each, and the two notices"
if out="$(bash "$root/build.sh" "$tmp/release" "$cache" 2>&1)"; then
    have="$(cd "$tmp/release" && ls -A | LC_ALL=C sort | tr '\n' ' ' | sed 's/ $//')"
    if [ "$have" = "$FILES" ]; then ok "$name"; else bad "$name" "the folder has: $have"; fi
else
    bad "$name" "build.sh failed: $(echo "$out" | tail -n 3)"
fi

# 2. every .sha256 is the SHA-256 of its file, alone on one line, and the one build.sh names
name="each .sha256 holds the SHA-256 of its file and nothing else"
what=""
for f in $MODELS; do
    [ -f "$tmp/release/$f" ] || { what="$what $f is missing;"; continue; }
    real="$(sha256sum "$tmp/release/$f" | awk '{print $1}')"
    [ "$(cat "$tmp/release/$f.sha256")" = "$real" ] || what="$what $f.sha256 is not the hash alone;"
    grep -q "$real" "$root/build.sh" || what="$what the hash of $f is not the one in build.sh;"
done
if [ -z "$what" ]; then ok "$name"; else bad "$name" "$what"; fi

# 3. a second build gives the same bytes
name="a second build gives the same bytes"
what=""
bash "$root/build.sh" "$tmp/again" "$cache" >/dev/null 2>&1 || what=" the second build failed;"
for f in $MODELS; do
    cmp -s "$tmp/release/$f" "$tmp/again/$f" || what="$what $f differs;"
done
if [ -z "$what" ]; then ok "$name"; else bad "$name" "$what"; fi

# 4. the notice names every source file by its SHA-256 and carries the licence
name="the Real-ESRGAN notice names its five source files by SHA-256 and holds the BSD licence"
what=""
for sum in b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d \
           8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292 \
           1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca \
           4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1 \
           49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb; do
    grep -q "$sum" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what $sum is not in it;"
done
grep -q "Copyright (c) 2021, Xintao Wang" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what no copyright line;"
grep -q "Redistributions in binary form must reproduce" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what no licence text;"
if [ -z "$what" ]; then ok "$name"; else bad "$name" "$what"; fi

# 4b. AnimeSR's licence asks for the licence itself, the copyright line and a
# statement of what was changed
name="the AnimeSR notice names its source file by SHA-256, holds the Apache licence and says what was changed"
what=""
n="$tmp/release/NOTICE-animesr-models.md"
grep -q "d0f29c8966b53718828bd424bbdc306e7ff0cbf6350beadaf8b5b2500b108548" "$n" 2>/dev/null || what="$what the source's SHA-256 is not in it;"
grep -q "Copyright (C) 2022 THL A29 Limited, a Tencent company" "$n" 2>/dev/null || what="$what no copyright line;"
grep -q "Version 2.0, January 2004" "$n" 2>/dev/null || what="$what no licence text;"
grep -q "END OF TERMS AND CONDITIONS" "$n" 2>/dev/null || what="$what the licence text is cut short;"
grep -q "What was changed" "$n" 2>/dev/null || what="$what it does not say what was changed;"
if [ -z "$what" ]; then ok "$name"; else bad "$name" "$what"; fi

# refused <test name> <text> <command...>: fails, says <text>, and leaves no out dir
refused() {
    local name="$1" text="$2" out
    shift 2
    rm -rf "$tmp/refused"
    if out="$("$@" 2>&1)"; then
        bad "$name" "it exited 0"
    elif [ -e "$tmp/refused" ]; then
        bad "$name" "it left $tmp/refused behind"
    elif ! echo "$out" | grep -qF -- "$text"; then
        bad "$name" "it did not say '$text': $(echo "$out" | tail -n 2)"
    else
        ok "$name"
    fi
}

# 5. no argument
refused "no argument is refused" "usage: build.sh" bash "$root/build.sh"

# 6. a weight file that was changed
mkdir -p "$tmp/cache" && cp "$cache"/*.pth "$tmp/cache/" && printf 'x' >>"$tmp/cache/realesr-general-wdn-x4v3.pth"
refused "a weight file that is not the official one is refused" "realesr-general-wdn-x4v3.pth does not have the SHA-256" \
    bash "$root/build.sh" "$tmp/refused" "$tmp/cache"

# 7. a model that does not come out with the SHA-256 written in build.sh
mkdir -p "$tmp/copy" && cp -r "$root/build.sh" "$root/converter" "$root"/NOTICE-*.md "$tmp/copy/"
sed 's/d2f6f7aae29093ffc48fac93f990c2fb323715b85aab5cc71b05775f47a95d0f/0000000000000000000000000000000000000000000000000000000000000000/' \
    "$root/build.sh" >"$tmp/copy/build.sh"
refused "a model with another SHA-256 than the one written down is refused" "realesr-animevideov3.gguf does not have the SHA-256" \
    bash "$tmp/copy/build.sh" "$tmp/refused" "$cache"

# 8. an out dir that already has something in it
mkdir -p "$tmp/full" && echo old >"$tmp/full/old-model.gguf"
name="a folder that is not empty is refused and left as it was"
if out="$(bash "$root/build.sh" "$tmp/full" "$cache" 2>&1)"; then
    bad "$name" "it exited 0"
elif [ "$(ls -A "$tmp/full")" != old-model.gguf ]; then
    bad "$name" "the folder was changed"
elif ! echo "$out" | grep -qF "is not empty"; then
    bad "$name" "it did not say 'is not empty'"
else
    ok "$name"
fi

echo
if [ "$fails" -eq 0 ]; then echo "build.sh: all passed"; else echo "build.sh: $fails failed"; fi
exit "$((fails > 0))"
