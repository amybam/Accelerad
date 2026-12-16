# Accelerad for OptiX 9

GPU-accelerated Radiance (rtrace, rpict, rcontrib, rfluxmtx and genBSDF) that
runs on current NVIDIA drivers.

[Accelerad](https://nljones.github.io/Accelerad/) by Nathaniel Jones runs
Radiance's ray tracing on NVIDIA GPUs. Accelerad 0.7 and 0.8 are built on
OptiX 6. NVIDIA's R590 drivers (December 2025) dropped OptiX 6, so on current
drivers they stop with "Error reading OptiX library". This branch ports
Accelerad's GPU code to the OptiX 7+ API (OptiX SDK 9.0), which current
drivers support. The CPU code is Radiance's, unchanged, and `-g-` still runs
it.

Full notes on the port, with the method and accuracy for each feature, are
in [OPTIX9_PORT.md](OPTIX9_PORT.md).

## What runs on the GPU

| Tool | GPU support |
|---|---|
| `accelerad_rtrace` | Direct lighting; ambient bounces, by brute-force sampling (`-aa 0`) or with an irradiance cache built on the GPU (`-aa` > 0); first-hit outputs (`-oL`, `-on`, `-om`, ...) |
| `accelerad_rpict` | Every view type, `-pj`, `-pd`, `-pm`, `-S` sequences, `-z` depths |
| `accelerad_rcontrib` | `-m`/`-M` modifiers, bin expressions (Reinhart, Tregenza, Klems and custom `.cal` bins), `-c`, `-V` |
| `accelerad_rfluxmtx`, `accelerad_genBSDF.pl` | Run `accelerad_rcontrib`; a genBSDF louvre run takes 8 s instead of 6 minutes |

The scene features handled on the GPU:

- **Geometry:** polygons, spheres, bubbles, cones, cups, cylinders, tubes and
  rings, meshes (`obj2mesh`) and instances nested to any depth.
- **Materials:** plastic, metal and trans, with their `2`, `func` and `data`
  forms; BRTDfunc, glass, dielectric, interface, mirror, light, illum, glow,
  spotlight, antimatter, mist, prism1, prism2 and ashik2. BSDF and aBSDF
  work with Klems matrices and tensor trees.
- **Patterns and textures:** `.cal` functions (`colorfunc`, `brightfunc`,
  `texfunc`, `mixfunc`), data files, pictures and text, and the `gensky` and
  `gendaylit` sky functions.
- **Ambient:** `-ab`, `-ad`, `-as`, `-aa`, `-av`, `-lr`, `-lw`, the
  `-ae`/`-ai` lists, and ambient files (`-af`) shared with CPU runs.
- **Participating media:** `-me`, `-ma`, `-mg`, `-ms` and mist source lists.
- **Photon maps (`-ap`, `-am`):** global, precomputed and caustic maps made
  by `mkpmap`.

Typical speed-ups on an RTX 5070 against one CPU core:

- rtrace, `-ab 2` sensor grid: about 64 times.
- rcontrib with Reinhart sky bins: about 33 times.
- rpict at `-ab 3` with an irradiance cache: about 29 times.

Without ambient bounces, results match the CPU: rtrace to about 1e-6
relative, rpict pixel for pixel. With ambient bounces they agree
statistically, because the GPU uses a different random number generator.

Not on the GPU:

- **Photon maps:** contribution, volume and direct maps. Use `-g-` for these.
- **rpict sampling:** `-ps` and `-pt` adaptive sampling. The GPU traces every
  pixel, like `-ps 1`.
- **Source thresholds:** `-dc` and `-dt`. Every shadow ray is traced, like
  `-dt 0`.
- **Multiple GPUs:** the tools use CUDA device 0. Set `CUDA_VISIBLE_DEVICES`
  to pick another.

## Requirements

To run a build, you need:

- An NVIDIA GPU of the Turing generation (RTX 20 series) or newer.
- A driver with OptiX 9 support (R570 or newer). The port is tested on an
  RTX 5070.
- The Visual C++ 2015-2022 runtime.
- A Radiance install, for oconv, gendaylit and the other programs.

The CUDA toolkit and OptiX SDK are needed only to build.

The first run after an install or a driver update compiles the GPU programs
for your card, in about 11 s. OptiX caches the result, and later runs start
in a fraction of a second.

## Building (Windows)

Building needs these tools:

- Visual Studio 2022
- CMake (tested with 3.31)
- CUDA Toolkit 12.x or newer (only nvcc and cudart are used)
- The OptiX SDK 9.0 headers

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_HEADLESS=ON
cmake --build build --config Release --target rtrace rpict rcontrib accelerad_rfluxmtx
cmake --install build --config Release --component accelerad --prefix C:\Accelerad-ox9
```

The install uses the Accelerad 0.7 layout: `bin\accelerad_*.exe` and
`lib\` (the GPU programs and Radiance's `.cal` files). Put its `bin` on
`PATH` and its `lib` first on `RAYPATH`, ahead of Radiance's own `lib`:

```powershell
$env:PATH = "C:\Accelerad-ox9\bin;$env:PATH"
$env:RAYPATH = ".;C:\Accelerad-ox9\lib;C:\Radiance\lib"
```

For [pyaccelerad](https://github.com/amybam/Pyaccelerad), set `ACCELERAD_DIR`
to the install folder; `python -m pyaccelerad doctor` checks the setup.

Main CMake options:

| Option | Default | Meaning |
|---|---|---|
| `ACCELERAD_GPU` | `OPTIX9` | `OPTIX9`, `OPTIX6` (the original code, for drivers up to R580) or `NONE` (CPU only) |
| `OptiX9_INSTALL_DIR` | `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0` | OptiX SDK location |
| `ACCELERAD_CUDA_ARCH` | `sm_75` | Lowest GPU architecture |

The port has been built and tested on Windows only.

## Usage

The tools take Radiance's options, plus these:

- `-g+` (the default) runs on the GPU, and `-g-` runs Radiance's CPU code.
- `-gv 1` prints OptiX messages and a timing summary.

```powershell
oconv sky.rad room.rad > room.oct
accelerad_rtrace -h -I -ab 2 -ad 1024 -aa .1 room.oct < sensors.pts > illuminance.dat
accelerad_rpict -vf view.vf -x 1920 -y 1280 -ab 3 -aa .1 -ad 1024 room.oct > room.hdr
accelerad_rcontrib -I -ab 2 -ad 1024 -e MF:1 -f reinhart.cal -b rbin -bn Nrbins -m sky_glow room.oct < sensors.pts > dc.mtx
```

## Credits and license

- [Radiance](https://www.radiance-online.org/) is by Greg Ward and Lawrence
  Berkeley National Laboratory.
- [Accelerad](https://nljones.github.io/Accelerad/) is by Nathaniel Jones.
- The OptiX 9 port builds on both.

This product includes Radiance software (http://radsite.lbl.gov/) developed
by the Lawrence Berkeley National Laboratory (http://www.lbl.gov/).

The code is distributed under the Radiance Software License; see
[License.txt](License.txt). The original Radiance README is
[README.txt](README.txt).
