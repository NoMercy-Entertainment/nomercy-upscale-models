# Notice: the Real-ESRGAN models

The model files in this release were not trained by NoMercy Entertainment.
They are the official weights of
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and
others, in another file format. Nothing in the weights is changed: every
tensor is copied bit for bit, and the files hold the SHA-256 of the file they
come from.

| File here | Made from | SHA-256 of the source file |
|---|---|---|
| `realesr-animevideov3.gguf` | `realesr-animevideov3.pth` | `b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d` |
| `realesr-general-x4v3.gguf` | `realesr-general-x4v3.pth` | `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292` |
| | and `realesr-general-wdn-x4v3.pth` | `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca` |
| `RealESRGAN_x4plus.gguf` | `RealESRGAN_x4plus.pth` | `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` |
| `RealESRGAN_x2plus.gguf` | `RealESRGAN_x2plus.pth` | `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb` |

The source files are assets of Real-ESRGAN's own releases: the first three of
[v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0),
`RealESRGAN_x4plus.pth` of
[v0.1.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) and
`RealESRGAN_x2plus.pth` of
[v0.2.1](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1).

`realesr-general-x4v3.gguf` holds two sets of weights: the model and its
weak-denoise twin. The `upscale` filter blends them with its `denoise` option,
the way Real-ESRGAN's own `-dn` option does.

## Licence of the weights

Real-ESRGAN, the weights included, is under the BSD 3-Clause License:

```
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
