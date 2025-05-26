# Accelerad on OptiX 9 (work in progress)

Accelerad 0.7/0.8 is built on OptiX 6, a legacy API that NVIDIA no longer
develops. This branch ports Accelerad's GPU code to the OptiX 7+ API
(developed against OptiX SDK 9.0), which current drivers support.

## Status

| Phase | Content | State |
|---|---|---|
| P1 | Build system, OptiX 9 host layer, rtrace launch scaffold | **done** |
| P2 | rtrace direct lighting: geometry, materials, sources, sky functions | next |
| P3 | Brute-force ambient (`-aa 0 -ab N`), `-I` | |
| P4 | rcontrib | |
| P5 | rpict | |
| P6 | Irradiance cache (k-means, adaptive seeding) | |
| P7 | Performance, packaging | |

Until P2 lands, `rtrace -g+` builds and launches the OptiX 9 pipeline but
**refuses to print results**, because the scene is not translated yet. Use
`-g-` for CPU results. rpict and rcontrib report that they are not ported yet.
For development only, `ACCELERAD_ALLOW_INCOMPLETE_GPU=1` lets rtrace print
the (scene-less) GPU values.

## Building (Windows)

Requirements: Visual Studio 2022 (MSVC 14.4x), CUDA Toolkit 12.x or newer (nvcc and
cudart are enough), OptiX SDK 9.0 headers, and an NVIDIA driver with OptiX 9
support (R570+; tested with an RTX 5070).

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_HEADLESS=ON
cmake --build build --config Release --target rtrace rpict rcontrib oconv
$env:RAYPATH = ".;$PWD\build\lib"
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `ACCELERAD_GPU` | `OPTIX9` | `OPTIX9`, `OPTIX6` (original code) or `NONE` (CPU only). `-DOptiX_USE=OFF` still means `NONE`. |
| `OptiX9_INSTALL_DIR` | `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0` | OptiX SDK location (headers only) |
| `ACCELERAD_CUDA_ARCH` | `sm_75` | lowest GPU architecture; the driver JIT-compiles OptiX-IR for the actual GPU |

Device programs are compiled to `build/lib/*.optixir`; keep that folder on
`RAYPATH` (it also holds Radiance's `.cal` files). `-gv 1` prints OptiX
device, compiler and cache messages.

## Layout

| Path | What |
|---|---|
| `src/rt/optix9/ox9.h`, `ox9_context.c` | host layer: context, device buffers, modules (OptiX-IR/PTX from `RAYPATH`), pipelines, shader binding tables, launches; all errors go through Radiance's `error()` |
| `src/rt/optix9/ox9_params.h` | launch parameters shared by host and device (replaces OptiX 6 scoped variables) |
| `src/rt/optix9/ox9_device.h`, `*.cu` | device programs |
| `src/rt/optix9/ox9_rtrace.c`, `ox9_rpict.c`, `ox9_rcontrib.c` | tool entry points (`computeOptix`, `renderOptix`, `contribOptix`) |
| `src/rt/optix_*.c`, `src/rt/*.cu` | original OptiX 6 code, kept as the reference for the port (built only with `ACCELERAD_GPU=OPTIX6`) |

## Design notes

- No scoped variables: everything device programs read comes from
  `Ox9LaunchParams` or SBT record data. This also removes a class of OptiX 6
  bugs such as the unresolved `seed_buffer` in `closest_hit_normal_point_cloud`
  (`rpict -ab 3+` without `-i`).
- Material programs that trace rays will be dispatched with an inline `switch`
  in one closest-hit program per ray type, rather than OptiX 6's bindless
  callables (which would have to become slower continuation callables).
- Trace depth follows `-lr` (0: device limit), clamped to the device maximum
  (31 on current GPUs) with a warning.
- `cudart` is linked statically, so no CUDA DLL needs to ship with the binaries.
