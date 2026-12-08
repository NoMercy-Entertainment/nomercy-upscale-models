# nomercy-upscale-models

Pre-built super-resolution models in GGUF format for the `upscale` video
filter of [nomercy-ffmpeg](https://github.com/NoMercy-Entertainment/nomercy-ffmpeg)
(issue [#107](https://github.com/NoMercy-Entertainment/nomercy-ffmpeg/issues/107)).

Every release carries the model files, one `.sha256` sidecar per file, a
`manifest.json` and its detached signature `manifest.json.sig`, produced the
same way as the [stemsplit models](https://github.com/NoMercy-Entertainment/nomercy-stemsplit-models)
and the [whisper models](https://github.com/NoMercy-Entertainment/nomercy-whisper-models).
The NoMercy MediaServer is to download the latest release, verify the manifest
signature and the file hashes, and place the models next to its ffmpeg binary.

## Where this stands

**All five models are published.** The latest release is `v2026.12.08.2231`,
made by the release workflow and signed: the two compact models of the first
release (`v2026.12.08`), byte for byte the same files, and with them the two
RRDBNet models and AnimeSR v2. The media server can fetch it the way it
fetches the whisper and stemsplit models; what it still needs is the code that
asks for these models, and an ffmpeg that has the filter.

| What | State |
|---|---|
| `build.sh` | builds all five models and passes its tests (`tests/build.test.sh`) |
| The models it builds | byte for byte the files the filter's tests ran on |
| `.github/workflows/release.yml` | ran twice: for `v2026.12.08` with the two compact models, and for `v2026.12.08.2231` with all five |
| The latest release, checked from outside | the signature is valid for the key the media server embeds; every file agrees with the manifest and with its `.sha256`; every model is byte for byte the file the filter's tests ran on, on the CPU and on a GPU |
| The tests' files | in releases of their own, pre-releases; the newest is `test-fixtures-2026.12.08.2231`; see "Test files" |
| The filter itself | released as `v0.1.0` of ffmpeg-upscale; not in a released nomercy-ffmpeg yet |
| The media server | does not ask for these models yet |

## Models

| file | architecture | made from | size | licence |
|---|---|---|---|---|
| `realesr-animevideov3.gguf` | `srvgg-compact-v1`, 16 + 2 convolutions of 64 channels, x4, F32 | `realesr-animevideov3.pth` | 2,489,792 B | BSD 3-Clause (Xintao Wang) |
| `realesr-general-x4v3.gguf` | `srvgg-compact-v1`, 32 + 2 convolutions of 64 channels, x4, F32, with a denoise pair | `realesr-general-x4v3.pth` and `realesr-general-wdn-x4v3.pth` | 9,721,312 B | BSD 3-Clause (Xintao Wang) |
| `RealESRGAN_x4plus.gguf` | `rrdbnet-v1`, 23 blocks of 64 channels, x4, F32 | `RealESRGAN_x4plus.pth` | 66,848,256 B | BSD 3-Clause (Xintao Wang) |
| `RealESRGAN_x2plus.gguf` | `rrdbnet-v1`, 23 blocks of 64 channels, x2, F32 | `RealESRGAN_x2plus.pth` | 66,868,992 B | BSD 3-Clause (Xintao Wang) |
| `AnimeSR_v2.gguf` | `animesr-v2`, a video model, 10 residual blocks of 64 channels at three sizes, x4, F32 | `AnimeSR_v2.pth` | 5,986,848 B | Apache 2.0 (Tencent) |

- `realesr-animevideov3` is for animation: it keeps line art clean and leaves
  the texture of the drawing.
- `realesr-general-x4v3` is for everything else. The file holds the model and
  its weak-denoise twin, and the filter's `denoise` option blends the two:
  `denoise=1` is `realesr-general-x4v3` as it is, `denoise=0` is
  `realesr-general-wdn-x4v3`, and the default 0.5 is Real-ESRGAN's own default.
  So the three official weight files are two model files here.
- Both make the picture four times as wide and as high, and so does
  `AnimeSR_v2`.
- `RealESRGAN_x4plus` and `RealESRGAN_x2plus` are the quality tier for live
  action: a network thirty times the work of the compact ones, for a job that
  may take a night. The first enlarges four times, the second two times.
- `AnimeSR_v2` is a video model for animation. It does not take a frame at a
  time: it looks at the frame before and the frame after, and remembers the
  scene. The filter therefore gives its frames one frame later, and starts
  the model anew at a change of scene, which it finds the way FFmpeg's
  `scdet` does (the filter's `scene` option is the threshold). It is one and
  a half to two times the work of the compact models.
- All five run in the filter from its first release on, `v0.1.0`.
- A frame is computed in tiles when it does not fit in memory in one piece.
  With the compact models and with `AnimeSR_v2` that changes nothing in the
  picture. The RRDBNet
  models see too far for that; each of their files names the overlap at which
  a tile's edge stays under one step of an 8-bit picture, and the filter uses
  it unless told another.

The models were not made by NoMercy Entertainment. They are the official
weights of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and of
[AnimeSR](https://github.com/TencentARC/AnimeSR), copied bit for bit into
another file format. `NOTICE-realesrgan-models.md` and
`NOTICE-animesr-models.md`, in this repository and in every release, name the
sources and carry the licences.

## How a release is built

`build.sh <out dir>` does all of it, here or in the workflow:

1. It downloads the six official `.pth` files by a fixed URL and refuses any
   whose SHA-256 is not the one written in `build.sh`. Five are assets of
   Real-ESRGAN's own releases. AnimeSR's authors publish theirs in a Google
   Drive folder only, so that file is kept, unchanged, in a pre-release of
   this repository; see "Source files".
2. It converts them with `converter/convert.py`, which checks every tensor's
   name, shape and type before it writes anything.
3. Each model must have the SHA-256 written in `build.sh`. The conversion
   copies the weights and stamps no date, so the same weights give the same
   bytes every time. A model that comes out different has changed, and is
   refused. A model that has not changed keeps its SHA-256 from release to
   release, so nobody has to convert a library again for nothing.
4. It writes a `.sha256` beside every model and copies the notices in. The
   folder gets nothing else: a release publishes everything in it.

```sh
./build.sh release           # needs python3 with torch and numpy, curl, sha256sum
tests/build.test.sh          # the tests of build.sh
```

The workflow `Release` (`release.yml`, run by hand) runs the tests and the
build, makes the signed manifest with the media server's action, checks the
signature with the key the media server uses, and publishes the release as
latest, tagged `v<year>.<month>.<day>`. Any failed check stops the run before
anything is published.

Nothing model-related is committed to this repository; the models are build
artifacts regenerated from the published weights.

### The converter

`converter/convert.py` is a copy of the converter the filter was developed and
tested with. The plan of issue #107 is a converter in nomercy-ffmpeg
(`tools/upscale-gguf`); when that exists the workflow takes it from there, as
the stemsplit workflow takes its converters from a release. The hashes in
`build.sh` stay the judge of what it makes.

## Source files

One source file is kept here, because its authors do not publish it at a URL
a build can rely on: `AnimeSR_v2.pth`, in the release `sources-2026.12.08`,
with the licence file of AnimeSR's repository beside it. That release is a
**pre-release**, like the test files below, so it is never the latest and the
media server does not see it. The file is the authors' own, byte for byte
(SHA-256 `d0f29c8966b53718828bd424bbdc306e7ff0cbf6350beadaf8b5b2500b108548`);
`build.sh` checks that before it converts anything.

## Test files

The filter's tests need models, frames and PyTorch's pictures of those frames.
They are in releases of their own, tagged `test-fixtures-<year>.<month>.<day>`
and marked as a **pre-release**. A pre-release is never the latest release, so
the media server, which takes the latest, does not see them. A models release
never holds them.

Such a release has one file, `upscale-test-fixtures.tar.gz`, and its
`.sha256`. Unpacked, the folder `upscale-test-fixtures` is what the tests of
the filter take (`tests/filter.test.sh <ffmpeg> <folder>`), on any system,
with python and numpy and without PyTorch. A test run names the tag and the
SHA-256 it expects.

**These are not models to use.** One file on purpose: inside,
`realesr-general-x4v3.gguf` is the one model alone, where the published file
of that name also holds the weak-denoise twin, and one model has F16 kernels
so that the filter can be seen to refuse it. The README in the package says
which is which.

| Tag | SHA-256 of `upscale-test-fixtures.tar.gz` | Size | Made with |
|---|---|---|---|
| `test-fixtures-2026.12.08.2231` | `4ba6efe793c1cc97d1879b1ac4f7b33ed213dfca040ddee3201c672fc4a3b739` | 42,750,229 B | the filter's repository at `a531c6e`, PyTorch 2.12.1, numpy 2.5.1. With the RRDBNet tests' frames and the video model; the two RRDBNet models themselves come from the models release `v2026.12.08.2231` |
| `test-fixtures-2026.12.08` | `59aefeed36e796b4342683b43828574186f835b339b6577e5cdc028435508f06` | 29,505,045 B | the filter's repository at `53c487a`, PyTorch 2.12.1, numpy 2.5.1 |

The package is made in the filter's repository (`ffmpeg-upscale`, public on
Forgejo), where the tests are:
`tests/fixtures.sh` makes the files (the only step that needs PyTorch) and
`tests/fixtures-pack.sh` packs them, the same bytes every time for the same
files. It is published by hand. The frames and PyTorch's pictures are not
promised to come out bit for bit the same on another machine or with another
PyTorch, so a package is a record: a new one gets a new tag and a new row
above, and the old ones stay.

The command is:

```sh
gh release create test-fixtures-<date> --prerelease --latest=false \
  --title "Test files <date>" --notes-file notes.md \
  upscale-test-fixtures.tar.gz upscale-test-fixtures.tar.gz.sha256
```

A package is the file with the SHA-256 in the table, wherever it is fetched
from: check it before unpacking.

## Consuming the model

The filter takes the model as a path, and frames as planar float RGB. The
colour conversion is written out in the filtergraph. On Windows a drive
letter's colon splits the filter argument, so either run ffmpeg with the
model's directory as the working directory and pass a relative name, or escape
the colon as `\\:`.

```
ffmpeg -i dvd.mkv -vf "scale=in_color_matrix=bt601:in_range=tv:out_range=pc,format=gbrpf32le,upscale=model=realesr-general-x4v3.gguf,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p10le" out.mkv
```

This is a filter for converting ahead of time, not for playing live: a desktop
GPU with 8 GB does a 720x576 frame in about 0.14 s with a compact model, a CPU
in several seconds. On a GPU the filter gives the CPU's picture to rounding by
default; its option `gpu_exact=0` is a quarter to a third faster and off by up
to 0.011 of the full scale.
