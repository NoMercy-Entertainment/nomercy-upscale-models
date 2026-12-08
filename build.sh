#!/bin/bash
# Build the files of a release: the official weights of Real-ESRGAN and of
# AnimeSR in, the GGUF models of the upscale filter out.
#
#   build.sh <out dir> [weights cache dir]
#
# For every model it downloads the official .pth by a fixed URL, checks its
# SHA-256, converts it with converter/convert.py, and checks the SHA-256 of
# the GGUF against the one written in this file. The conversion copies the
# weights and stamps no date, so the same weights always give the same bytes:
# a model that comes out different is a model that changed, and is refused.
#
# <out dir> must not exist or be empty. It is filled only when everything
# checked out: with the models, a .sha256 beside each (the hash alone, as the
# media server reads it), and the notices. Nothing else goes into it, because
# a release publishes everything in it.
#
# The weights are kept in [weights cache dir], work/weights unless given.
# Needs python3 with torch and numpy, curl and sha256sum.
set -eu

die() { echo "build.sh: $*" >&2; exit 1; }

[ $# -ge 1 ] || die "usage: build.sh <out dir> [weights cache dir]"
out="$1"
here="$(cd "$(dirname "$0")" && pwd)"
cache="${2:-$here/work/weights}"
realesrgan=https://github.com/xinntao/Real-ESRGAN/releases/download
# AnimeSR's authors publish their weights in a Google Drive folder only. The
# file is kept, unchanged, in a pre-release of this repository.
sources=https://github.com/NoMercy-Entertainment/nomercy-upscale-models/releases/download
notices="NOTICE-realesrgan-models.md NOTICE-animesr-models.md"

if [ -e "$out" ] && [ -n "$(ls -A "$out" 2>/dev/null)" ]; then
    die "$out is not empty; a release publishes everything in it"
fi
for f in $notices; do
    [ -f "$here/$f" ] || die "there is no $f beside build.sh"
done

# The official weights: the release each is an asset of, its file name and
# its SHA-256.
weights="
$realesrgan/v0.2.5.0       realesr-animevideov3.pth      b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d
$realesrgan/v0.2.5.0       realesr-general-x4v3.pth      8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292
$realesrgan/v0.2.5.0       realesr-general-wdn-x4v3.pth  1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca
$realesrgan/v0.1.0         RealESRGAN_x4plus.pth         4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
$realesrgan/v0.2.1         RealESRGAN_x2plus.pth         49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb
$sources/sources-2026.12.08  AnimeSR_v2.pth              d0f29c8966b53718828bd424bbdc306e7ff0cbf6350beadaf8b5b2500b108548
"
# The models: file name, its SHA-256, the weights it is made from, and the
# weights of its weak-denoise twin ("-" when it has none).
models='
realesr-animevideov3.gguf  d2f6f7aae29093ffc48fac93f990c2fb323715b85aab5cc71b05775f47a95d0f  realesr-animevideov3.pth  -
realesr-general-x4v3.gguf  aa4ac4acc20edb2cd937c2416387d90b85f184772a3904e7c346b5bb26954ac2  realesr-general-x4v3.pth  realesr-general-wdn-x4v3.pth
RealESRGAN_x4plus.gguf     29adef275e014db8b7039028ad86a283bacab5f1f0de3b18282a4dff192b59de  RealESRGAN_x4plus.pth     -
RealESRGAN_x2plus.gguf     1b9f5b856ebe4382ea111a9cdc37267b6cbc328d0726606f2f55f1fd1c6a8d2b  RealESRGAN_x2plus.pth     -
AnimeSR_v2.gguf            93a33094125e970244ffd08c03dfec79d25375d0c88a545948be1de7ae47bc7d  AnimeSR_v2.pth            -
'

# has_sha256 <file> <sha256>
has_sha256() { [ "$(sha256sum "$1" | awk '{print $1}')" = "$2" ]; }

mkdir -p "$cache"
echo "$weights" | while read -r url name sum; do
    [ -n "$url" ] || continue
    if [ ! -f "$cache/$name" ]; then
        curl -fsSL --retry 3 -o "$cache/$name.part" "$url/$name" || die "cannot download $url/$name"
        mv "$cache/$name.part" "$cache/$name"
    fi
    has_sha256 "$cache/$name" "$sum" || die "$cache/$name does not have the SHA-256 $sum of the official file"
done

# Built beside the out dir and moved into it at the end, so that a failure
# leaves nothing that could be published.
stage="$(mktemp -d "${out%/}.build.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
echo "$models" | while read -r name sum main pair; do
    [ -n "$name" ] || continue
    if [ "$pair" = - ]; then
        python3 "$here/converter/convert.py" "$cache/$main" "$stage/$name" >"$stage/convert.log" 2>&1 ||
            { cat "$stage/convert.log" >&2; die "cannot convert $main"; }
    else
        python3 "$here/converter/convert.py" "$cache/$main" "$stage/$name" --pair "$cache/$pair" >"$stage/convert.log" 2>&1 ||
            { cat "$stage/convert.log" >&2; die "cannot convert $main with $pair"; }
    fi
    rm -f "$stage/convert.log"
    has_sha256 "$stage/$name" "$sum" ||
        die "$name does not have the SHA-256 $sum written in build.sh, but $(sha256sum "$stage/$name" | awk '{print $1}'): the model changed"
    echo "$sum" >"$stage/$name.sha256"
done
for f in $notices; do
    cp "$here/$f" "$stage/"
done

mkdir -p "$out"
mv "$stage"/* "$out"/
for f in "$out"/*.gguf; do
    echo "$(cat "$f.sha256")  $(basename "$f")  $(($(wc -c <"$f"))) bytes"
done
echo "build.sh: $out is ready"
