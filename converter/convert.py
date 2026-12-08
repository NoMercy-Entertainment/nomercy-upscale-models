#!/usr/bin/env python3
"""Real-ESRGAN Compact (SRVGGNetCompact) weights, .pth -> GGUF.

    convert.py <in.pth> <out.gguf> [--pair <wdn.pth>] [--f16]

The network (realesrgan/archs/srvgg_arch.py):

    body.0             conv3x3(3 -> num_feat)
    body.1             PReLU(num_feat)
    body.2k, body.2k+1 conv3x3(num_feat -> num_feat), PReLU      k = 1 .. num_conv
    body.last          conv3x3(num_feat -> 3 * scale^2)
    PixelShuffle(scale), plus the input upsampled nearest-neighbour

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

    # --- write --------------------------------------------------------------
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
    params = sum(int(np.prod(a.shape)) for _, a, _ in tensors)
    print("%s: scale %d, num_feat %d, num_conv %d, %d tensors, %d parameters, kernels %s, source sha256 %s%s"
          % (dst, scale, num_feat, num_conv, len(tensors), params, "F16" if f16 else "F32", sha[:16],
             ", denoise pair with sha256 %s" % pair_sha[:16] if pair else ""))


if __name__ == "__main__":
    main()
