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
| P8 | Meshes, instances, `.cal` patterns and textures, `*func` and anisotropic materials, dielectric, antimatter, rtrace first-hit outputs | **done** |
| P9 | Data arrays, pictures and text (`*data`, `*pict`, `*text`), `plasdata`/`metdata`/`transdata`, ambient files (`-af`) | **done** |
| P10 | `BSDF` and `aBSDF` materials (Klems matrices and tensor trees) | **done** |
| P11 | Participating media (`-me`, `-ma`, `-mg`, `-ms`, `mist`), `prism1`/`prism2`, `ashik2`, `-as` for cache records | **done** |
| P12 | Photon maps (`-ap`, `-am`): global, precomputed and caustic | **done**; contribution, volume and direct maps stay on the CPU |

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
Differences from the CPU: no super-sampling with `-aa 0` (`-as`; rtrace
warns and computes as with `-as 0`, so use `-as 0` on the CPU for a
like-for-like comparison; irradiance cache records are super-sampled since
P11) and no sample-collision test (`ambcollision()`). On a small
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
library functions that take a variable number of arguments (`max`, `min`,
`select`) passed as arguments, and the prism functions (P8 added functions
passed as arguments, `arg()` and the noise functions).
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
the GPU does not track (see rtrace `-oR` below), so depths seen in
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
octree "good enough" cutoff); `-af` ambient files are read and written
since P9 (see below); `-as` super-sampling since P11 (see below); at most 64 x 64 divisions per
record; a record whose hemisphere is only partly sampled is kept with the
smallest radii instead of being dropped. Against a 4096-division
brute-force reference, the GPU cache's error is about the CPU cache's or
smaller (mean 0.1%, 1.2% and 1.0% on the materials scene, the indoor
room and a closed box at `-ab 3 -aa .1`). A 1920 x 1280 picture of the
lights room with sun and sky at `-ab 3 -aa .1 -ad 1024` takes 3.5 s (31,000
records) against 102 s for `rpict -g- -ps 1`, about 29 times.

Scene features (P8):

- Meshes (`obj2mesh`, with vertex normals and texture coordinates, `-oc`
  gives Lu, Lv) and instances, nested to any depth, with their transforms
  (scale, rotation, mirroring) and modifier overrides. Each octree or mesh
  file becomes one geometry set, built once however often it is placed.
- `.cal` functions: `colorfunc`, `brightfunc`, `texfunc` and `mixfunc` with
  their transforms, aliases (`alias` with and without a modifier), and the
  functions of the materials below. Expressions are compiled per object, as
  rcontrib's bin expressions are, and run in double on the device. Calc
  library functions (`noise3`, `fnoise3`, `rand`, `select`, `hermite`...)
  are supported; so are functions passed as arguments where they are known
  when the scene is translated. A pattern is evaluated once per ray hit,
  like Radiance's `raytexture()`; mixtures follow `mx_func()`.
- Materials: `plasfunc`, `metfunc`, `transfunc` and `BRTDfunc` (with their
  `.cal` BRDFs, called once per source sample as `dirbrdf()` does),
  `plastic2`, `metal2` and `trans2` (anisotropic, with orientation functions
  and `-ss` sampling), `dielectric` (Fresnel, transmission and its medium:
  the ray's own medium is applied over its length, as in
  `rayparticipate()`), `interface`, and `antimatter` (clip sets as in
  `m_clip()`, up to 32 clipped modifiers per scene; more warn).
- rtrace outputs of the first intersection: `-oL`, `-op`, `-oN`, `-on`
  (perturbed normal), `-oc` (texture coordinates), `-os`, `-om`, `-oM`
  (including `M-Tri` for mesh triangles with their own material, and the
  source for a distant source); `-or`/`-ox` split the value into the mirror
  part (`mcol`, the subtree of the ray that Radiance's materials make the
  mirror ray) and the rest, as on the CPU. `-oR` (mirrored distance) is
  approximated by the effective distance `-oX` (rtrace warns).

Data, pictures and text (P9):

- `brightdata`, `colordata`, `colorpict`, `texdata`, `mixdata` and
  `mixpict`: the host loads the files with Radiance's own `getdata()` and
  `getpict()` (so search paths, irregular point lists, picture orientation
  and aspect are the CPU's) and uploads the values once per file (pictures
  as 4-byte RGBE pixels). The device interpolates as `datavalue()` does, in
  up to five dimensions, including the extrapolation beyond the data. The
  coordinate expressions and the functions applied to the values (`noop`,
  `red`..., one or three arguments as `fundefined()` decides) are compiled
  like other `.cal` functions.
- `brighttext`, `colortext` and `mixtext`: the text (one line or a file),
  its spacing (`uniftext()`, `proptext()`, `squeeztext()`) and the font's
  glyphs are uploaded; the device runs `intext()` and `inglyph()`.
- `plasdata`, `metdata` and `transdata`, as `m_brdf2()` does with a data
  array.
- Ambient files (`-af`) with the irradiance cache: Radiance's `setambient()`
  still opens the file (header, settings, a corrupted end truncated); the
  GPU loads its records into the cache before its first launch and appends
  every record it makes in Radiance's format, so CPU and GPU runs can share
  a file. Records that other processes add during a run are not picked up.

BSDF materials (P10):

- `BSDF` and `aBSDF` (`m_bsdf()`): the host loads each XML file with
  Radiance's own `loadBSDF()` (libbsdf) and uploads it once, packed by
  `ox9_bsdf.c`; the device runs libbsdf's queries (`SDevalBSDF()`,
  `SDsizeBSDF()`, `SDdirectHemi()`, `SDsampComponent()`, the Hilbert curve
  and disk mappings) and `m_bsdf()` itself: the through component of
  `aBSDF`, thickness proxies (front/back pairs, primary and shadow rays
  passing through), the extra diffuse arguments, patterns, the up vector
  and thickness expressions (with their transforms and instances), the
  direct component (`dir_bsdf()`, `dir_brdf()`, `dir_btdf()` from beneath a
  proxy) and ambient on both sides.
- Klems matrices (any of the full, half and quarter bases or a custom one)
  keep every cumulative distribution libbsdf could make for them, forward
  and reversed, so their sampling is the CPU's.
- Tensor trees (isotropic and anisotropic) are looked up as on the CPU;
  their sampling distributions, which libbsdf makes on demand for each
  incident direction, are made by libbsdf at a grid of incident directions
  (16 x 16 per side for anisotropic trees, 32 incidence angles for
  isotropic ones). A sample drawn from the nearest grid direction's
  distribution is weighted by the ratio of the BSDF at the actual and the
  grid direction, which keeps the result unbiased; where the two directions
  fall in the same tree cell the weight is 1 and the sample is the CPU's.
- Colors (CIE Y, u', v' trees and Klems chromaticities) are mixed in XYZ
  and converted with `cie_rgb()` as libbsdf and `m_bsdf.c` do.
- The `-i` switch and the ambient light-leak test pass through thick
  proxies (`isBSDFproxy()`), as on the CPU.
- Specular samples use the GPU's random numbers where the CPU uses its
  `urand(ilhash(...))` sequence (the same distribution, not the same
  directions).

genBSDF with the GPU (checked after P10 on a louvre device, `-c 1000`,
both sides): Klems matrices agree with the CPU's to 0.03% per incident
patch (8 s for the whole run against 6 minutes on the CPU), and tensor trees
(`-t3`) to within the sampling noise. Two things had to be fixed for it:

- Rays that do not leave a surface (rtrace and rcontrib input, camera rays)
  now hit anything beyond FTINY, as on the CPU. They used to start
  1e-4 x max(1, |origin|) out like rays spawned from a surface, so
  rfluxmtx senders, which genBSDF puts 1e-5 above the device, missed the
  device's top faces (13% of its reflection).
- The build installed an old `disk2square.cal` without `scbin`, so
  rfluxmtx's Shirley-Chiu bins (`h=sc`, genBSDF `-t3`/`-t4`) failed on the
  CPU and the GPU; `src/cal` no longer installs it over `src/util`'s copy.

Participating media (P11): every ray carries its medium (extinction,
albedo, eccentricity and the mists with source lists it is in), starting
from `-me`, `-ma` and `-mg`. `rayparticipate()` is applied over each ray's
length, hit or miss: extinction (for shadow rays scaled by 1 - albedo),
ambient in-scattering (albedo x `-av`) and, in a mist that names sources,
`srcscatter()`: a stack entry that, when it is evaluated, sends shadow rays
to those sources from `-ms`-spaced points along the ray (Heyney-Greenstein
phase function), through the one `direct()` call site. `mist` changes the
medium as `m_mist()` does, including a ray that started inside it and only
learns so on leaving; up to 32 mists with source lists per scene (more
warn and scatter no source light). Dielectrics use `-me`/`-ma` for the
medium beyond them. rcontrib says, as on the CPU, that contributions do not
support participating media (the GPU's coefficients include the
extinction). Checked against the CPU: the global medium ray by ray (also
through a dielectric), `-ab 1` totals, and mist means within their errors.

Light-redirecting materials (P11): `prism1` and `prism2` as `m_direct()`:
their function (coefficient and direction per projection, with `DxA`,
`DyA`, `DzA` set towards the source aimed at next) sends rays on; the
virtual sources Radiance makes for them at start-up are sampled like a
mirror's. `ashik2` as `m_ashikhmin()` (Schlick Fresnel, `dirashik()`,
`ashiksamp()`, orientation function). Checked ray by ray against the CPU
(floor irradiance through both prism kinds, views of the panels and of
`ashik2` surfaces) and sampled `ashik2` highlights by their means.

Ambient super-sampling (P11, `-as`) for irradiance cache records, as
`ambsupersamp()`: after a record's hemisphere is sampled, one launch
estimates each division's variance from its neighbours (`getambdiffs()`)
and shares out `-as` x weight more samples, a second takes them and
averages them in (closest distance kept), before the record is reduced.
The CPU skips super-sampling for any hemisphere with two neighbouring
black samples: `getambdiffs()` divides 0 by 0 and the NaN makes every
division's share zero. Ambient rays that reach a light source are black,
so on the CPU `-as` does nothing for most records that see a source (88%
of them in a sunlit scene). The GPU treats such a pair as no
difference and super-samples as intended. Like-for-like comparisons need
a scene where no ambient sample is black,
where totals agree within 0.1%. With `-aa 0`, `-as` is still ignored.

Photon maps (P12, `-ap`, `-am`): global, precomputed and caustic maps
made by `mkpmap` are loaded as Radiance loads them, and their kd-trees are
copied to the GPU unchanged (balanced, in heap order). Lookups walk the
tree with a stack in `kdT_FindNearest()`'s order, with the same normal test,
and estimate density as `photonDensity()` (k nearest, radius between the two
furthest) or `photonPreCompDensity()` (the nearest photon within the scene
cube size). `ambPmap()`, `ambPmapCaustic()`, `rayorigin()`'s rules,
`ambRayInPmap()` (specular direct terms and refraction skipped on ambient
paths) and `srcRayInPmap()` follow the CPU. Lookups at `-ab -1` match the CPU
point by point; final gathering agrees in totals (within 0.3% on a sample scene), and `rtrace` is about 150 times as fast, `rpict` about 20 times.
Differences: without `-am`, Radiance shrinks the search radius by 10% every
1000 lookups and grows it again after short lookups; the GPU keeps the first
radius, so in sparse regions it may gather a few more photons. Bias
compensation (a bandwidth range such as `-ap g.gpm 50 200`) is not done:
the GPU uses the larger bandwidth (with a warning), at most 1024.
Contribution, volume and direct photon maps are not handled: with any of
them the GPU warns, and with a contribution map it ignores all photon maps;
use `-g-` for them.

Not handled otherwise: ambient
records are made in launches of their own, so their rays start in the
global medium and outside any clip set (only scenes with mists, dielectric
media or antimatter at ambient sample points are affected). Random sampling (rough
specular, `-dj`) uses a different generator from Radiance, so those values
agree only statistically.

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

Device programs are compiled to `build/lib/*.ptx`; keep that folder on
`RAYPATH` (it also holds Radiance's `.cal` files). `-gv 1` prints OptiX
device, compiler and cache messages, and at the end a timing line:

```
rtrace: GPU time: 2.34 s = context 0.31 s + GPU programs 0.03 s + 334 launch(es) 1.69 s + scene, transfers and host 0.31 s
```

With the irradiance cache it also reports the records made per level, the
rounds, and the time spent in each kind of cache launch.

The first run after a new build or a driver update compiles the device
programs for the GPU ("GPU programs" in the timing line); OptiX keeps the
result in its disk cache (`%LOCALAPPDATA%\NVIDIA\OptixCache`), so later
runs take 0.03 s. That cold compile had grown with the device code to
about 7 minutes after P12 (442 s on an RTX 5070, driver 610.88), because
OptiX inlined nearly everything into the ray generation program, twice for
the shading code (radiance and shadow rays). The material shaders, pattern
and texture evaluation, source functions, sampling routines and irradiance
cache reduction are now `__noinline__` functions: each is compiled once,
and OptiX compiles them in parallel (`optixModuleCreateWithTasks()`, one
thread per logical processor). The cold compile now takes about 11 s, and
rendering got faster as well (`-ab 2` rtrace 1.7 times, rcontrib 1.8 times,
rpict 1.8 times). If the compile takes more than 3 s, the programs say
so ("compiling GPU programs ... this happens once after an install or
driver update") and report its time.

Device code is PTX, not OptiX-IR: with these functions kept out of line,
OptiX 9.0 fails to link the OptiX-IR module (`OPTIX_ERROR_PIPELINE_LINK_ERROR`
without details, at any optimization level and also without parallel
compilation), while the same code as PTX links. Non-inlined functions may
not call `optixTrace()` or OptiX functions such as `optixGetLaunchIndex()`
(OptiX inlines them again, with a note in the `-gv` log); `.cal` failures
are therefore reported without the launch index.

Environment variables for tuning: `ACCELERAD_COMPILE_THREADS` (threads for
the compile), `ACCELERAD_COMPILE_TASKS=0` (compile in one call),
`ACCELERAD_OPTIX_OPT=0`..`3` (OptiX optimization level) and
`ACCELERAD_OPTIX_VALIDATE` (OptiX validation mode). `OPTIX_CACHE_MAXSIZE=0`
turns off OptiX's disk cache, to time a cold compile.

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
| `bin/accelerad_genBSDF.pl` | genBSDF that runs `accelerad_rfluxmtx` (needs Perl with File::Which; without it genBSDF calls plain `rfluxmtx`) |
| `lib/` | `ox9_rtrace.ptx` and Radiance's `.cal`, `.fmt` and data files |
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
| `src/rt/optix9/ox9_radiance.cuh` | device port of Radiance's ray tree: `rayorigin`, `raytrans`, `m_normal`, `m_glass`, `m_mirror`, `m_light`, `m_brdf`, `m_brdf2`, `m_aniso`, `m_dielectric`, `m_clip`, `direct`, source partitioning, patterns, sky functions |
| `src/rt/optix9/ox9_device.h`, `*.cu` | device programs |
| `src/rt/optix9/ox9_rtrace.c`, `ox9_rpict.c`, `ox9_rcontrib.c` | tool entry points (`computeOptix`, `renderOptix`, `contribOptix`) |
| `src/rt/optix9/ox9_calc.c` | `.cal` expressions (rcontrib bins, patterns, textures, material functions) compiled to device stack programs |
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
  compile on first use instead of 5 s. Likewise every material fills in an
  `Ox9DirDat` and `ox9Shade()` calls `direct()` once after the material
  (four call sites took the first compile from 64 s to 306 s). A trace reached from a function with
  several callers (an irradiance cache lookup inside `ox9Ambient()`, which
  every material calls) crashed large launches with "misaligned address",
  so lookups are pushed on the ray stack and run from the loop, like
  ambient hemispheres.
- The GPU builds of rtrace, rcontrib and rpict call `marksources()` (the
  OptiX 6 build skipped it and built its own light list) and uploads Radiance's `source[]` table as is.
- Polygon triangles are grown by about 2e-6 of the scene scale, because
  Radiance counts a ray through a polygon's boundary as a hit and in single
  precision such rays can slip between triangles.
