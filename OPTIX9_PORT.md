# Accelerad on OptiX 9 (work in progress)

NVIDIA removed OptiX 6 support from its drivers starting with the R590 branch
(December 2025): the driver's `nvoptix.dll` keeps the legacy `rtGetSymbolTable`
entry point only as a stub that returns an error. Accelerad 0.7/0.8, built on
OptiX 6, therefore fails on current drivers with "Error reading OptiX library".
This branch ports Accelerad's GPU code to the OptiX 7+ API (developed against
OptiX SDK 9.0 and CUDA 13.2), which current drivers support.

## Status

| Phase | Content | State |
|---|---|---|
| P1 | Build system, OptiX 9 host layer, rtrace launch scaffold | **done** |
| P2 | rtrace direct lighting: geometry, materials, sources, sky functions, `-I`/`-i` | **done** |
| P3 | Brute-force ambient (`-aa 0 -ab N`) | **done** |
| P4 | rcontrib | **done** |
| P5 | rpict | **done** |
| P6 | Irradiance cache (`-aa` > 0) | **done** |
| P7 | Performance, packaging | **done** |

`rtrace -g+` computes direct lighting (`-ab 0`) on the GPU and matches `-g-`
to about 1e-6 relative. With
`-aa 0` it also computes ambient bounces (`-ab N`) by brute-force hemisphere
sampling, as Radiance does without an irradiance cache; those results agree
with `-g-` statistically. With `-aa` above 0
(rtrace's default) it uses an irradiance cache built on the GPU (P6).
`rcontrib -g+` (P4) and `rpict -g+` (P5) run on the GPU too; see below.

What the GPU handles in P2:

- Geometry: polygons (triangulated, as in Radiance), spheres, bubbles, cones,
  cups, cylinders, tubes and rings. Curved surfaces are intersected in double
  precision in an intersection program.
- Materials: plastic, metal, trans (with W-G-M-D sampling of rough specular,
  `-ss`, `-st`), glass, mirror (including virtual sources), light, illum,
  glow, spotlight, and the `-i`/`-I` irradiance hack.
- Patterns: the sky functions `skybr` (skybright.cal, gensky) and `skybright`
  (perezlum.cal, gendaylit).
- Sources: Radiance's own source table (after `marksources()` and
  `markvirtuals()`), with `-ds` partitioning, `-dj` jitter, `-dr` virtual
  sources, proximity and spotlights. `-dc`/`-dt` thresholding is not
  implemented: the GPU tests every shadow ray, like `-dt 0`.

Ambient (P3), as `multambient()` and `doambient()` with `-aa 0`: `-ab`,
`-ad` (with Radiance's weight-based reduction of the division count), `-av`,
`-ae`/`-ai`/`-aE`/`-aI`, `-lw` and `-lr` (Russian roulette), `-I` and `-i`.
Differences from the CPU: no super-sampling (`-as`; rtrace warns and
computes as with `-as 0`, so use `-as 0` on the CPU for a like-for-like
comparison) and no sample-collision test (`ambcollision()`). On a small
room, 100,000 `-ab 2 -ad 1024 -I` points take 2.3 s on an RTX 5070, about 64
times one CPU core.

rcontrib (P4): rays are traced as by rtrace. Wherever a ray reaches a
surface or distant source with a tracked modifier (`-m`, `-M`), the device
evaluates the modifier's bin expression and adds the ray's coefficient (or,
with `-V`, the value of its whole ray tree) to that bin of the ray's output
row, as `trace_contrib()` does: shadow rays count only on their own source,
and rays that `m_light()` discards (ambient rays reaching a light, wrong
source, `-dv-`) add nothing. The host then passes each row to rcontrib's
own accumulation and output code (`-c`, `-o`, `-f` formats, `-x`/`-y`);
`-c` and zero-direction rays are tested against the CPU. Bin expressions (`-b` with `-f`,
`-e`, `-p`) are compiled per modifier, with its parameters, into a small
stack program (`ox9_calc.c`) that the device interprets: variables are
cached per evaluation and `if()`/`select()` evaluate only the branch they
take, as in Radiance's calc; recursion is fine to a depth of about 150
(reinhart.cal with `MF:6` needs 43). The standard sky subdivisions
(reinhart, reinhartb, tregenza, klems_*) give the same bins as the CPU.
Bin expressions run in float, so a ray almost on a bin boundary can land in
the next bin. Not supported (rcontrib stops with an error suggesting `-g-`):
functions passed as arguments, `arg()`, and the noise and prism functions.
An undefined name stops rcontrib only if it is evaluated, as on the CPU.
Ambient follows the P3 rules; rcontrib forces `-aa 0 -as 0` anyway. On the
lights room with sun and sky, 100,000 `-I -ab 2 -ad 1024` sensors with 146
Reinhart sky bins plus two light modifiers take 27 s on an RTX 5070, about
33 times one CPU core.

rpict (P5): each pixel's ray is made on the host exactly as `pixvalue()`
makes it (`viewray()` for every view type, `-vo`/`-va` clipping, `-pj`
jitter, `-pd` depth of field, `-pm` motion blur across a `-S` sequence) and
traced with the rtrace pipeline. The GPU traces every pixel, as `-ps 1`
does; `-ps` and `-pt` (adaptive sampling and interpolation) are ignored.
Sources smaller than a pixel are drawn in afterwards by Radiance's own
`drawsources()`, as rpict does with `-dv+`. At `-ab 0 -pj 0` pictures match
`rpict -g- -ps 1` pixel for pixel (to the RGBE step) in every view type.
`-z` depths are the effective distance `rxt`; Radiance switches to the
mirrored distance (`rmt`) where mirror reflection dominates a pixel, which
the GPU does not track yet (as with rtrace `-or`/`-ox`), so depths seen in
mirrors and through glass can differ. With `-u+` the GPU's random numbers
change from run to run, as on the CPU. A 1920 x 1280 picture of the lights
room takes 3.1 s at `-ab 0` (about 8 times one CPU core; start-up and the
host's share dominate) and 6.8 s at `-ab 2 -aa 0 -ad 256` (about 120 times).

Irradiance cache (P6), for `-aa` above 0 with rtrace and rpict. Radiance
makes an ambient record the first time a lookup finds none; a GPU launch
cannot stop for that, so `ox9_ambient.c` fills the cache before each
launch, in rounds. A collect launch traces the launch's rays without direct
light and, wherever a lookup finds no record, asks for one (one request per
grid cell and normal direction). Before records at level a are made, the
same is done for the hemisphere samples they will trace, down to `-ab`.
Sample launches then trace each new record's hemisphere, and a reduce
launch turns the samples into a record as `makeambient()` and `doambient()`
do: value, Hessian-based radii, translational and rotational gradients, and
the light-leak directions of `ambcorral()`. Records are custom primitives in
their own acceleration structure; a lookup is a short ray whose
intersection program applies `sumambient()`'s tests and weights, and
records with leak directions are then checked with `plugaleak()`'s ray. The
grid starts at `-aa` times the largest radius and halves each round down to
the smallest, so smooth areas get few records and detailed ones many.
Lookups that still find no record in the final launch sample the hemisphere
without storing a record (`-gv 1` reports the records per level and these
lookups, typically under 0.1%). rpict keeps the records for the following
frames of a sequence. Differences from the CPU: records sit at different
places (made per round, not per lookup); every covering record counts (no
octree "good enough" cutoff); `-af` ambient files are neither read nor
written (warning); no `-as` super-sampling; at most 64 x 64 divisions per
record; a record whose hemisphere is only partly sampled is kept with the
smallest radii instead of being dropped. Against a 4096-division
brute-force reference, the GPU cache's error is about the CPU cache's or
smaller (mean 0.1%, 1.2% and 1.0% on the materials scene, the indoor
room and a closed box at `-ab 3 -aa .1`). A 1920 x 1280 picture of the
lights room with sun and sky at `-ab 3 -aa .1 -ad 1024` takes 3.5 s (31,000
records) against 102 s for `rpict -g- -ps 1`, about 29 times.

Not yet handled (rtrace warns "no GPU support for ..." and the object or
modifier contributes nothing): meshes, instances, textures and any other
pattern or function file, `mixfunc`/`mixdata`, dielectric, BSDF and the
`*func`/`*data` materials, antimatter. `-or`/`-ox` (mirrored outputs) are
zero. Random sampling (rough specular, `-dj`) uses a different generator from
Radiance, so those values agree only statistically.

## Building (Windows)

Requirements: Visual Studio 2022 (MSVC 14.4x), CUDA Toolkit 12.x/13.x (nvcc and
cudart are enough), OptiX SDK 9.0 headers, and an NVIDIA driver with OptiX 9
support (R570+; tested on 610.88 with an RTX 5070).

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_HEADLESS=ON
cmake --build build --config Release --target rtrace rpict rcontrib oconv
$env:RAYPATH = ".;$PWD\build\lib"
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `ACCELERAD_GPU` | `OPTIX9` | `OPTIX9`, `OPTIX6` (original code; needs driver R580 or older) or `NONE` (CPU only). `-DOptiX_USE=OFF` still means `NONE`. |
| `OptiX9_INSTALL_DIR` | `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0` | OptiX SDK location (headers only) |
| `ACCELERAD_CUDA_ARCH` | `sm_75` | lowest GPU architecture; the driver JIT-compiles OptiX-IR for the actual GPU |

Device programs are compiled to `build/lib/*.optixir`; keep that folder on
`RAYPATH` (it also holds Radiance's `.cal` files). `-gv 1` prints OptiX
device, compiler and cache messages, and at the end a timing line:

```
rtrace: GPU time: 2.34 s = context 0.31 s + GPU programs 0.03 s + 334 launch(es) 1.69 s + scene, transfers and host 0.31 s
```

With the irradiance cache it also reports the records made per level, the
rounds, and the time spent in each kind of cache launch.

The first run after a new build or a driver update compiles the device
programs for the GPU, which takes about 30 s ("GPU programs" in the timing
line); OptiX keeps the result in its disk cache
(`%LOCALAPPDATA%\NVIDIA\OptixCache`), so later runs take 0.03 s. Benchmarks
should report this cold run separately.

## Packaging

`cmake --install` with the `accelerad` component writes an install in the
layout of Accelerad 0.7, which tools such as pyaccelerad look for:

```powershell
cmake --build build --config Release --target rtrace rpict rcontrib accelerad_rfluxmtx
cmake --install build --config Release --component accelerad --prefix C:\Accelerad-ox9
```

| Path | What |
|---|---|
| `bin/accelerad_rtrace.exe`, `accelerad_rpict.exe`, `accelerad_rcontrib.exe` | the GPU tools (`-g-` runs Radiance's CPU code) |
| `bin/accelerad_rfluxmtx.exe` | rfluxmtx that runs `accelerad_rcontrib` when that is on the `PATH`, else `rcontrib` |
| `bin/accelerad_genBSDF.pl` | genBSDF that runs `accelerad_rfluxmtx` (needs Perl with File::Which) |
| `lib/` | `ox9_rtrace.optixir` and Radiance's `.cal`, `.fmt` and data files |
| `License.txt`, `OPTIX9_PORT.md` | |

Every other Radiance program (oconv, gendaylit, ...) comes from a Radiance
install; put the package's `lib` first on `RAYPATH`, then Radiance's. The
executables link the CUDA runtime statically and load OptiX from the
graphics driver, so the target machine needs only an NVIDIA driver with
OptiX 9 support (R570 or newer) and the Visual C++ 2015-2022 runtime; no CUDA
toolkit or OptiX SDK. For pyaccelerad, set `ACCELERAD_DIR` to the install
folder (`python -m pyaccelerad doctor` checks it). A plain
`cmake --install` (all components) also installs the stock Radiance tools
under their usual names.

The version string (`-version`) names the user and computer that ran CMake,
as Radiance's does; set `ACCELERAD_BUILD_USER` and `ACCELERAD_BUILD_HOST`
before configuring to replace them in a build meant for others.

## Performance

Measured on an RTX 5070 (driver 610.88) with a room lit by sun, a Perez sky and five electric sources, warm OptiX cache,
total time from `-gv 1` before and after P7:

| Case | Before P7 | P7 |
|---|---|---|
| rtrace, 100,000 `-I` sensors, `-ab 2 -aa 0 -ad 1024` | 1.5 s | 1.6 s |
| rtrace, 100,000 `-I` sensors, `-ab 3 -aa .1 -ad 1024` (16,000 records) | 3.8 s | 2.5 s |
| rpict 1920 x 1280, `-ab 0` | 0.7 s | 0.9 s |
| rpict 1920 x 1280, `-ab 2 -aa 0 -ad 256` | 4.1 s | 4.3 s |
| rpict 1920 x 1280, `-ab 3 -aa .1 -ad 1024` (31,000 records) | 2.7 s | 2.0 s |
| rcontrib, 20,000 `-I` sensors, Reinhart MF:1 sky, `-ab 2 -ad 1024`, `-faf` | | 2.4 s |

Runs vary by about 0.2 s. The last-but-one case takes 102 s with
`rpict -g- -ps 1` on one CPU core.

About 0.3 s of every run is creating the CUDA context. For rcontrib most of
the rest is Radiance's own output code on the host: ASCII output (`-faa`)
takes 3 s for 20,000 rows of 146 bins, float output (`-faf`) 1.2 s, so use
binary output for large matrices.

What P7 changed and tried:

- The irradiance cache's reduce step (Hessian, gradients) ran one thread per
  record, in double precision as in Radiance; it now sums each row of the
  sample grid in its own thread first (`OX9_AMB_ROWS`), which cut it from
  0.94 s to 0.12 s on the 100,000-sensor case.
- Collect rounds of the cache skip samples and rays whose lookups all found
  records in an earlier round (records are only added, and a lookup ends its
  branch in a collect launch, so they would find them again): collect time
  fell from 1.4-1.7 s to 0.34 s (rtrace) and from 0.58 s to 0.18 s (rpict).
- An ambient hemisphere's stack entry is updated in place for each sample
  instead of being popped and pushed again (a few percent).
- Shader Execution Reordering (`optixTraverse`, `optixReorder`,
  `optixInvoke`, sorting by hit program or by material) made launches 5 to 6
  times slower: each thread carries its ray stack, so reordering moves far
  more state than it saves. Reading hits from the hit object without a
  closest-hit call was 35% slower. Register limits (64 to 255) and OptiX
  optimization levels gave nothing.
- Nsight Compute shows why: the tracing kernel is memory bound (DRAM at 83%
  of peak, SM issue at 4%), mostly reading and writing the per-thread ray
  stack (`Ox9Tracer`, 64 entries of 100 bytes) in local memory, and the
  direct-lighting source partitions. A faster design would keep less state
  per thread, for example a wavefront tracer with ray queues per bounce;
  that would be a rewrite of the device code, not a tuning step.

Multiple GPUs: not supported. OptiX 7+ has no multi-device context as OptiX 6
had; each GPU needs its own context, scene and launches, and the irradiance
cache would have to be shared or merged. Rays of rtrace and rcontrib are
independent, so splitting them across devices is the natural first step if
a multi-GPU machine needs it. The tools use CUDA device 0; set
`CUDA_VISIBLE_DEVICES` to pick another.

## Layout

| Path | What |
|---|---|
| `src/rt/optix9/ox9.h`, `ox9_context.c` | host layer: context, device buffers, modules (OptiX-IR/PTX from `RAYPATH`), pipelines, shader binding tables, launches; all errors go through Radiance's `error()` |
| `src/rt/optix9/ox9_params.h` | launch parameters shared by host and device (replaces OptiX 6 scoped variables) |
| `src/rt/optix9/ox9_scene.c` | scene translation: objects, materials, functions and the source table to device buffers; triangle and custom-primitive GAS under one IAS |
| `src/rt/optix9/ox9_radiance.cuh` | device port of Radiance's ray tree: `rayorigin`, `raytrans`, `m_normal`, `m_glass`, `m_mirror`, `m_light`, `direct`, source partitioning, sky functions |
| `src/rt/optix9/ox9_device.h`, `*.cu` | device programs |
| `src/rt/optix9/ox9_rtrace.c`, `ox9_rpict.c`, `ox9_rcontrib.c` | tool entry points (`computeOptix`, `renderOptix`, `contribOptix`) |
| `src/rt/optix9/ox9_calc.c` | rcontrib bin expressions compiled to device stack programs |
| `src/rt/optix9/ox9_ambient.c` | irradiance cache: collect, sample and reduce launches, record acceleration structure |
| `src/rt/optix_*.c`, `src/rt/*.cu` | original OptiX 6 code, kept as the reference for the port (built only with `ACCELERAD_GPU=OPTIX6`) |

## Design notes

- No scoped variables: everything device programs read comes from
  `Ox9LaunchParams` or SBT record data. This also removes a class of OptiX 6
  bugs such as the unresolved `seed_buffer` in `closest_hit_normal_point_cloud`
  (`rpict -ab 3+` without `-i`).
- OptiX forbids recursion in device code, so the ray tree is evaluated in
  the ray-generation program with an explicit stack (`Ox9Tracer`): each
  pending ray carries the product of the coefficients above it and adds its
  value straight to the primary ray's. Closest-hit programs only report the
  hit. An ambient hemisphere is one stack entry that hands out its `-ad`
  samples one at a time, each after the previous sample's tree is done, so
  the stack grows by about one entry per bounce. The pipeline trace depth is 1; `-lr` and `-lw` are applied when rays
  are spawned, as in `rayorigin()`. Shadow rays run in their own loop that
  never calls `direct()`, and alternate materials (illum, mirror) are
  resolved in a loop rather than by recursion.
- OptiX inlines every function on a path to `optixTrace()`, so the device
  code keeps one call site per path: one shading call in `ox9Evaluate()`
  (the `-I` root included), and source partitions come from an iterator
  rather than a callback. With several call sites the module took 217 s to
  compile on first use instead of 5 s. A trace reached from a function with
  several callers (an irradiance cache lookup inside `ox9Ambient()`, which
  every material calls) crashed large launches with "misaligned address",
  so lookups are pushed on the ray stack and run from the loop, like
  ambient hemispheres.
- The GPU builds of rtrace, rcontrib and rpict call `marksources()` (the
  OptiX 6 build skipped it and built its own light list) and uploads Radiance's `source[]` table as is.
- Polygon triangles are grown by about 2e-6 of the scene scale, because
  Radiance counts a ray through a polygon's boundary as a hit and in single
  precision such rays can slip between triangles.
