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

FILES="NOTICE-realesrgan-models.md realesr-animevideov3.gguf realesr-animevideov3.gguf.sha256 realesr-general-x4v3.gguf realesr-general-x4v3.gguf.sha256"

# 1. a build gives the files of a release, and nothing else
name="a build gives the two models, a .sha256 for each, and the notice"
if out="$(bash "$root/build.sh" "$tmp/release" "$cache" 2>&1)"; then
    have="$(cd "$tmp/release" && ls -A | tr '\n' ' ' | sed 's/ $//')"
    if [ "$have" = "$FILES" ]; then ok "$name"; else bad "$name" "the folder has: $have"; fi
else
    bad "$name" "build.sh failed: $(echo "$out" | tail -n 3)"
fi

# 2. every .sha256 is the SHA-256 of its file, alone on one line, and the one build.sh names
name="each .sha256 holds the SHA-256 of its file and nothing else"
what=""
for f in realesr-animevideov3.gguf realesr-general-x4v3.gguf; do
    [ -f "$tmp/release/$f" ] || { what="$what $f is missing;"; continue; }
    real="$(sha256sum "$tmp/release/$f" | awk '{print $1}')"
    [ "$(cat "$tmp/release/$f.sha256")" = "$real" ] || what="$what $f.sha256 is not the hash alone;"
    grep -q "$real" "$root/build.sh" || what="$what the hash of $f is not the one in build.sh;"
done
if [ -z "$what" ]; then ok "$name"; else bad "$name" "$what"; fi

# 3. a second build gives the same bytes
name="a second build gives the same bytes"
if bash "$root/build.sh" "$tmp/again" "$cache" >/dev/null 2>&1 &&
   cmp -s "$tmp/release/realesr-animevideov3.gguf" "$tmp/again/realesr-animevideov3.gguf" &&
   cmp -s "$tmp/release/realesr-general-x4v3.gguf" "$tmp/again/realesr-general-x4v3.gguf"; then
    ok "$name"
else
    bad "$name"
fi

# 4. the notice names every source file by its SHA-256 and carries the licence
name="the notice names the three source files by SHA-256 and holds the BSD licence"
what=""
for sum in b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d \
           8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292 \
           1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca; do
    grep -q "$sum" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what $sum is not in it;"
done
grep -q "Copyright (c) 2021, Xintao Wang" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what no copyright line;"
grep -q "Redistributions in binary form must reproduce" "$tmp/release/NOTICE-realesrgan-models.md" 2>/dev/null || what="$what no licence text;"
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
mkdir -p "$tmp/copy" && cp -r "$root/build.sh" "$root/converter" "$root/NOTICE-realesrgan-models.md" "$tmp/copy/"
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
