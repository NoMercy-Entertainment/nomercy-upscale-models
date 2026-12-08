#!/usr/bin/env python3
"""Real-ESRGAN weights, .pth -> GGUF, for the upscale filter.

    convert.py <in.pth> <out.gguf> [--pair <wdn.pth>] [--f16]

Two networks, told apart by what is in the file.

Real-ESRGAN Compact, `srvgg-compact-v1` (realesrgan/archs/srvgg_arch.py):

    body.0             conv3x3(3 -> num_feat)
    body.1             PReLU(num_feat)
    body.2k, body.2k+1 conv3x3(num_feat -> num_feat), PReLU      k = 1 .. num_conv
    body.last          conv3x3(num_feat -> 3 * scale^2)
    PixelShuffle(scale), plus the input upsampled nearest-neighbour

RRDBNet, `rrdbnet-v1` (basicsr/archs/rrdbnet_arch.py):

    conv_first         conv3x3(3 * unshuffle^2 -> num_feat), after PixelUnshuffle(unshuffle)
    body.b.rdbR.convK  num_block blocks of three residual dense blocks of five
                       convolutions with LeakyReLU(0.2); a fifth of each block is
                       added to its input
    conv_body          conv3x3, added to conv_first's output
    conv_up1, conv_up2 conv3x3 with LeakyReLU, each after doubling nearest-neighbour
    conv_hr, conv_last conv3x3 with LeakyReLU between them

    It enlarges four times inside; a model with unshuffle 2 works at half the
    size and comes out at twice the input. Its tensors keep PyTorch's names.

AnimeSR v2, `animesr-v2` (animesr/archs/vsr_arch.py, MSRSWVSR): a video model.

    recurrent_cell.conv_s1_first.0     conv3x3(9 + 48 + num_feat -> num_feat): three frames,
                                       the picture of the frame before folded 4x4, the state
    recurrent_cell.conv_s2_first.0     conv3x3 at a step of 2, and again for conv_s4_first.0
    recurrent_cell.body_sN_first.b     residual blocks (conv, ReLU, conv) at the full, the
                                       half and the quarter size: 5, 3 and 2 of them
    recurrent_cell.fusion.0, .2        conv3x3 over the three sizes side by side, to 48
                                       channels of picture and num_feat of state

    Its tensors keep PyTorch's names too.

Every tensor's name, shape and type is checked before anything is written.
The GGUF is written by hand (version 3): this must not need more than
PyTorch.

This file is a copy of the converter the upscale filter was developed and
tested with (spike/convert.py of the filter's own repository). It stays here
until the converter of nomercy-ffmpeg issue #107 (tools/upscale-gguf, with
gguf-py and spandrel) exists; build.sh holds the SHA-256 every model must come
out with, whichever converter makes it.

--pair <wdn.pth> puts a second set of weights of the same network into the
file: the weak-denoise twin (realesr-general-wdn-x4v3 next to
realesr-general-x4v3). Its tensors get the prefix "wdn." and the file the key
upscale.denoise_pair = 1. The filter's denoise option blends the two, as
Real-ESRGAN's own -dn does: 1 is <in.pth> as it is, 0 is <wdn.pth>.

--f16 stores the convolution kernels as F16, for measuring what that costs;
the filter refuses such a file. Biases and PReLU slopes are always F32.
"""
import hashlib
import struct
import sys

import numpy as np
import torch

ALIGN = 32
GGUF_F32, GGUF_F16 = 0, 1
T_U32, T_STR = 4, 8


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(key, value):
    return gstr(key) + struct.pack("<II", T_U32, value)


def kv_str(key, value):
    return gstr(key) + struct.pack("<I", T_STR) + gstr(value)


def read(src, f16):
    """One .pth, checked: its SHA-256, (scale, num_feat, num_conv) and its
    tensors as (name, numpy array, gguf type) in the order of the network."""
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in ckpt:
            ckpt = ckpt[key]
            break
    sd = {k: v.detach().cpu().numpy() for k, v in ckpt.items()}

    if any(not k.startswith("body.") for k in sd):
        sys.exit("%s: not a SRVGGNetCompact state dict: keys are not body.0 .. body.N" % src)
    idx = sorted({int(k.split(".")[1]) for k in sd})
    if idx != list(range(len(idx))):
        sys.exit("%s: not a SRVGGNetCompact state dict: keys are not body.0 .. body.N" % src)
    if len(idx) % 2 == 0:
        sys.exit("%s: expected an odd number of body modules (conv, act, ..., conv), got %d" % (src, len(idx)))
    last = idx[-1]
    num_conv = (last - 2) // 2
    first = sd["body.0.weight"]
    num_feat = first.shape[0]
    if first.shape != (num_feat, 3, 3, 3):
        sys.exit("%s: body.0.weight has shape %s, expected (num_feat, 3, 3, 3)" % (src, first.shape))
    out_ch = sd["body.%d.weight" % last].shape[0]
    scale = int(round((out_ch / 3) ** 0.5))
    if 3 * scale * scale != out_ch:
        sys.exit("%s: the last conv has %d output channels, not 3 * scale^2" % (src, out_ch))

    tensors = []
    for i in idx:
        w = sd["body.%d.weight" % i]
        if i % 2 == 0:  # conv
            in_ch = 3 if i == 0 else num_feat
            oc = out_ch if i == last else num_feat
            if w.shape != (oc, in_ch, 3, 3) or w.dtype != np.float32:
                sys.exit("%s: body.%d.weight: shape %s dtype %s, expected (%d, %d, 3, 3) float32" % (src, i, w.shape, w.dtype, oc, in_ch))
            b = sd.get("body.%d.bias" % i)
            if b is None or b.shape != (oc,) or b.dtype != np.float32:
                sys.exit("%s: body.%d.bias is missing or not (%d,) float32" % (src, i, oc))
            if f16:
                tensors.append(("conv.%d.weight" % (i // 2), w.astype(np.float16), GGUF_F16))
            else:
                tensors.append(("conv.%d.weight" % (i // 2), w, GGUF_F32))
            # as [1, 1, C, 1] in ggml, so that it broadcasts over [W, H, C, N]
            tensors.append(("conv.%d.bias" % (i // 2), b.reshape(1, oc, 1, 1), GGUF_F32))
        else:  # PReLU
            if w.shape != (num_feat,) or w.dtype != np.float32:
                sys.exit("%s: body.%d.weight: shape %s dtype %s, expected a PReLU slope per channel (%d,) float32" % (src, i, w.shape, w.dtype, num_feat))
            if "body.%d.bias" % i in sd:
                sys.exit("%s: body.%d has a bias: not a PReLU" % (src, i))
            tensors.append(("prelu.%d.alpha" % (i // 2), w.reshape(1, num_feat, 1, 1), GGUF_F32))
    expected = (num_conv + 2) * 2 + (num_conv + 1)
    if len(tensors) != expected or len(sd) != expected:
        sys.exit("%s: tensor count %d (state dict %d), expected %d" % (src, len(tensors), len(sd), expected))
    return sha, (scale, num_feat, num_conv), tensors


def state_dict(src):
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in ckpt:
            ckpt = ckpt[key]
            break
    return {k: v.detach().cpu().numpy() for k, v in ckpt.items()}


def read_rrdb(src, f16):
    """One RRDBNet .pth, checked: its SHA-256, (scale, num_feat, num_block,
    num_grow_ch, unshuffle) and its tensors, under the names PyTorch gives them."""
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    sd = state_dict(src)
    first = sd["conv_first.weight"]
    num_feat = first.shape[0]
    unshuffle = int(round((first.shape[1] / 3) ** 0.5))
    if first.shape != (num_feat, 3 * unshuffle * unshuffle, 3, 3) or unshuffle not in (1, 2, 4):
        sys.exit("%s: conv_first.weight has shape %s, expected (num_feat, 3, 12 or 48, 3, 3)" % (src, first.shape))
    blocks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("body.")})
    if not blocks or blocks != list(range(len(blocks))):
        sys.exit("%s: not an RRDBNet state dict: its blocks are not body.0 .. body.N" % src)
    num_block = len(blocks)
    num_grow = sd["body.0.rdb1.conv1.weight"].shape[0]

    # every convolution of the network: name, input channels, output channels
    convs = [("conv_first", 3 * unshuffle * unshuffle, num_feat)]
    for b in range(num_block):
        for r in (1, 2, 3):
            for c in (1, 2, 3, 4, 5):
                convs.append(("body.%d.rdb%d.conv%d" % (b, r, c), num_feat + (c - 1) * num_grow, num_grow if c < 5 else num_feat))
    for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
        convs.append((name, num_feat, num_feat))
    convs.append(("conv_last", num_feat, 3))

    tensors = []
    for name, ic, oc in convs:
        w, b = sd.get(name + ".weight"), sd.get(name + ".bias")
        if w is None or w.shape != (oc, ic, 3, 3) or w.dtype != np.float32:
            sys.exit("%s: %s.weight is missing or not (%d, %d, 3, 3) float32" % (src, name, oc, ic))
        if b is None or b.shape != (oc,) or b.dtype != np.float32:
            sys.exit("%s: %s.bias is missing or not (%d,) float32" % (src, name, oc))
        tensors.append((name + ".weight", w.astype(np.float16) if f16 else w, GGUF_F16 if f16 else GGUF_F32))
        # as [1, 1, C, 1] in ggml, so that it broadcasts over [W, H, C, N]
        tensors.append((name + ".bias", b.reshape(1, oc, 1, 1), GGUF_F32))
    if len(sd) != len(tensors):
        sys.exit("%s: %d tensors, an RRDBNet of %d blocks has %d" % (src, len(sd), num_block, len(tensors)))
    return sha, (4 // unshuffle, num_feat, num_block, num_grow, unshuffle), tensors


def rrdb_radius(num_block, unshuffle):
    """How far a pixel of the output sees, in input pixels, rounded up: one
    pixel a convolution at the network's own size (conv_first, fifteen a block,
    conv_body), then a half for conv_up1 after the first doubling and a quarter
    each for conv_up2, conv_hr and conv_last after the second."""
    quarters = 4 * (2 + 15 * num_block) + 2 + 3
    return unshuffle * ((quarters + 3) // 4)


# The overlap an RRDBNet's tiles get by default, in input pixels, by the
# model's unshuffle. The radius above is exact and far too large to tile with
# (349 pixels), but what is far away weighs little. Measured in PyTorch on the
# two official models: the middle of a frame computed from a piece of it with
# a margin, against the same middle from the whole frame. Largest difference,
# on a synthetic frame and on a real one:
#
#   RealESRGAN_x4plus   margin 32: 0.037   48: 0.013   64: 0.007   80: 0.0010   96: 0.0001
#   RealESRGAN_x2plus   margin 64: 0.069   96: 0.022  128: 0.012  160: 0.0047  192: 0.0003
#
# One step of an 8-bit picture is 0.0039. These are the smallest margins tried
# that stay under it on both frames.
RRDB_TILE_OVERLAP = {1: 80, 2: 192, 4: 384}

# How far one step of AnimeSR v2 sees, in input pixels. Measured in PyTorch:
# the middle of a frame from a piece with a margin, with a state and a
# previous picture that are not zero, is off by 0.006 at a margin of 20 and by
# rounding alone (2e-7) from 24 on. A video in tiles with this overlap is the
# whole frame to rounding, frame after frame, as long as the state is kept
# for the whole frame and every tile is cut out of it.
ANIMESR_V2_RADIUS = 24


def read_animesr(src, f16):
    """AnimeSR's .pth (MSRSWVSR), checked: its SHA-256, (num_feat, blocks at
    the three sizes) and its tensors, under the names PyTorch gives them."""
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    sd = state_dict(src)
    cell = "recurrent_cell."
    num_feat = sd[cell + "conv_s1_first.0.weight"].shape[0]
    blocks = tuple(len({int(k.split(".")[2]) for k in sd if k.startswith(cell + "body_s%d_first." % s)}) for s in (1, 2, 4))
    netscale = 4
    in_ch = 9 + 3 * netscale * netscale + num_feat
    out_ch = num_feat + 3 * netscale * netscale

    # every convolution: name, input channels, output channels
    convs = [(cell + "conv_s1_first.0", in_ch, num_feat),
             (cell + "conv_s2_first.0", num_feat, num_feat),
             (cell + "conv_s4_first.0", num_feat, num_feat)]
    for s, n in zip((1, 2, 4), blocks):
        for b in range(n):
            convs.append((cell + "body_s%d_first.%d.conv1" % (s, b), num_feat, num_feat))
            convs.append((cell + "body_s%d_first.%d.conv2" % (s, b), num_feat, num_feat))
    convs.append((cell + "fusion.0", 3 * num_feat, 2 * out_ch))
    convs.append((cell + "fusion.2", 2 * out_ch, out_ch))

    tensors = []
    for name, ic, oc in convs:
        w, b = sd.get(name + ".weight"), sd.get(name + ".bias")
        if w is None or w.shape != (oc, ic, 3, 3) or w.dtype != np.float32:
            sys.exit("%s: %s.weight is missing or not (%d, %d, 3, 3) float32" % (src, name, oc, ic))
        if b is None or b.shape != (oc,) or b.dtype != np.float32:
            sys.exit("%s: %s.bias is missing or not (%d,) float32" % (src, name, oc))
        tensors.append((name + ".weight", w.astype(np.float16) if f16 else w, GGUF_F16 if f16 else GGUF_F32))
        tensors.append((name + ".bias", b.reshape(1, oc, 1, 1), GGUF_F32))
    if len(sd) != len(tensors):
        sys.exit("%s: %d tensors, an AnimeSR network with %s blocks has %d" % (src, len(sd), blocks, len(tensors)))
    if blocks != (5, 3, 2):
        sys.exit("%s: blocks %s; the radius is only measured for AnimeSR v2's (5, 3, 2)" % (src, blocks))
    return sha, (netscale, num_feat, blocks), tensors


def main():
    args, pair, f16 = [], None, False
    argv = sys.argv[1:]
    while argv:
        a = argv.pop(0)
        if a == "--f16":
            f16 = True
        elif a == "--pair" and argv:
            pair = argv.pop(0)
        elif a.startswith("--"):
            sys.exit(__doc__)
        else:
            args.append(a)
    if len(args) != 2:
        sys.exit(__doc__)
    src, dst = args

    # --- read and check everything before writing anything -----------------
    if "recurrent_cell.conv_s1_first.0.weight" in state_dict(src):
        if pair:
            sys.exit("--pair is for Real-ESRGAN Compact models; %s is an AnimeSR model" % src)
        sha, (scale, num_feat, blocks), tensors = read_animesr(src, f16)
        kvs = [
            kv_str("general.architecture", "upscale"),
            kv_u32("general.alignment", ALIGN),
            kv_str("upscale.arch", "animesr-v2"),
            kv_u32("upscale.scale", scale),
            kv_u32("upscale.num_feat", num_feat),
            kv_u32("upscale.num_block_s1", blocks[0]),
            kv_u32("upscale.num_block_s2", blocks[1]),
            kv_u32("upscale.num_block_s4", blocks[2]),
            kv_str("upscale.act_type", "leakyrelu-0.1"),
            kv_u32("upscale.receptive_radius", ANIMESR_V2_RADIUS),
            kv_str("upscale.source_sha256", sha),
        ]
        write(dst, kvs, tensors)
        print("%s: animesr-v2, scale %d, num_feat %d, blocks %d/%d/%d, %d tensors, %d parameters, kernels %s, source sha256 %s"
              % (dst, scale, num_feat, blocks[0], blocks[1], blocks[2], len(tensors),
                 sum(int(np.prod(a.shape)) for _, a, _ in tensors), "F16" if f16 else "F32", sha[:16]))
        return

    if "conv_first.weight" in state_dict(src):
        if pair:
            sys.exit("--pair is for Real-ESRGAN Compact models; %s is an RRDBNet" % src)
        sha, (scale, num_feat, num_block, num_grow, unshuffle), tensors = read_rrdb(src, f16)
        kvs = [
            kv_str("general.architecture", "upscale"),
            kv_u32("general.alignment", ALIGN),
            kv_str("upscale.arch", "rrdbnet-v1"),
            kv_u32("upscale.scale", scale),
            kv_u32("upscale.num_feat", num_feat),
            kv_u32("upscale.num_block", num_block),
            kv_u32("upscale.num_grow_ch", num_grow),
            kv_u32("upscale.unshuffle", unshuffle),
            kv_str("upscale.act_type", "leakyrelu-0.2"),
            kv_u32("upscale.receptive_radius", rrdb_radius(num_block, unshuffle)),
            kv_u32("upscale.tile_overlap", RRDB_TILE_OVERLAP[unshuffle]),
            kv_str("upscale.source_sha256", sha),
        ]
        write(dst, kvs, tensors)
        print("%s: rrdbnet-v1, scale %d, num_feat %d, num_block %d, num_grow_ch %d, unshuffle %d, %d tensors, %d parameters, kernels %s, source sha256 %s"
              % (dst, scale, num_feat, num_block, num_grow, unshuffle, len(tensors),
                 sum(int(np.prod(a.shape)) for _, a, _ in tensors), "F16" if f16 else "F32", sha[:16]))
        return

    sha, shape, tensors = read(src, f16)
    scale, num_feat, num_conv = shape
    kvs = [
        kv_str("general.architecture", "upscale"),
        kv_u32("general.alignment", ALIGN),
        kv_str("upscale.arch", "srvgg-compact-v1"),
        kv_u32("upscale.scale", scale),
        kv_u32("upscale.num_feat", num_feat),
        kv_u32("upscale.num_conv", num_conv),
        kv_str("upscale.act_type", "prelu"),
        kv_u32("upscale.receptive_radius", num_conv + 2),
        kv_str("upscale.source_sha256", sha),
    ]
    if pair:
        pair_sha, pair_shape, pair_tensors = read(pair, f16)
        if pair_shape != shape:
            sys.exit("%s and %s are not the same network: scale, channels and convolutions are %s and %s"
                     % (src, pair, shape, pair_shape))
        for (name, a, _), (pair_name, b, _) in zip(tensors, pair_tensors):
            if name != pair_name or a.shape != b.shape:
                sys.exit("%s and %s are not the same network: %s %s and %s %s" % (src, pair, name, a.shape, pair_name, b.shape))
        if pair_sha == sha:
            sys.exit("%s and %s are the same file: a pair is two different sets of weights" % (src, pair))
        tensors += [("wdn." + name, arr, gtype) for name, arr, gtype in pair_tensors]
        kvs += [kv_u32("upscale.denoise_pair", 1), kv_str("upscale.pair_sha256", pair_sha)]

    write(dst, kvs, tensors)
    params = sum(int(np.prod(a.shape)) for _, a, _ in tensors)
    print("%s: scale %d, num_feat %d, num_conv %d, %d tensors, %d parameters, kernels %s, source sha256 %s%s"
          % (dst, scale, num_feat, num_conv, len(tensors), params, "F16" if f16 else "F32", sha[:16],
             ", denoise pair with sha256 %s" % pair_sha[:16] if pair else ""))


def write(dst, kvs, tensors):
    infos, blobs, offset = b"", [], 0
    for name, arr, gtype in tensors:
        data = np.ascontiguousarray(arr).tobytes()
        dims = list(reversed(arr.shape))  # ggml order is the reverse of numpy's
        infos += gstr(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        infos += struct.pack("<IQ", gtype, offset)
        pad = (-len(data)) % ALIGN
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % ALIGN)
    with open(dst, "wb") as f:
        f.write(head)
        for blob in blobs:
            f.write(blob)


if __name__ == "__main__":
    main()
