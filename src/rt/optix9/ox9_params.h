/*
 *  ox9_params.h - launch parameters shared by host (C) and device (CUDA)
 *  code of the OptiX 7+ (tested with OptiX 9) backend.
 *
 *  OptiX 7+ has no scoped variables. Everything the device programs read
 *  comes from this struct (in __constant__ memory) or from shader binding
 *  table records. Keep the layout plain C so both compilers agree on it.
 */

#pragma once

#include <optix_types.h>	/* OptixTraversableHandle, CUdeviceptr */
#include <vector_types.h>	/* float3, uint3 */

#ifdef __cplusplus
extern "C" {
#endif

/* Ray types. Their indices are the SBT offsets and miss indices. */
#define OX9_RAY_RADIANCE	0
#define OX9_RAY_TYPE_COUNT	1

/* Ray extent, as in the legacy backend (optix_shader_common.h). */
#define OX9_RAY_START	(1e-4f)	/* scaled by max(1, |origin|) to avoid self-hits */
#define OX9_RAY_END		(1e27f)	/* "unlimited"; reported as the distance of a miss */

/* Per-ray record exchanged with rtrace (same fields as the legacy RayData). */
typedef struct {
	float3 origin;			/* rorg */
	float3 dir;				/* rdir */
	float3 val;				/* rcol: ray value */
	float3 mirror;			/* mcol: mirrored contribution */
	float max;				/* rmax: maximum distance, 0 for none */
	float weight;			/* rweight */
	float length;			/* rxt: effective distance */
	float mirrored_length;	/* rmt: mirrored distance */
} Ox9RayData;

/* First device exception of a launch, reported to the host after it. */
typedef struct {
	int count;				/* number of exceptions raised */
	int code;				/* code of the first one (OptixExceptionCodes or user code) */
	unsigned int index[3];	/* launch index of the first one */
} Ox9ErrorRecord;

/* ---- Scene (port phase 2) ----
 *
 * The host translates Radiance's object list into these flat arrays. Type
 * codes are Radiance's own (OBJ_*, MAT_*, source flags S*), so device code
 * can follow the CPU code closely. */

/* A surface the GPU can hit. Faces become triangles (all pointing at their
 * Ox9Object); the other shapes are custom primitives. */
typedef struct {
	int otype;			/* Radiance OBJ_FACE, OBJ_SPHERE, ... */
	int material;		/* index into materials, -1 if none */
	int func;			/* pattern above the material (rare), -1 if none */
	int flags;			/* OX9_OF_* */
	float3 normal;		/* face, ring: unit normal; cone: unit axis */
	float3 p0, p1;		/* sphere and ring: center in p0; cone: base, top */
	float r0, r1;		/* sphere: radius in r0; cone and ring: radii */
	float length;		/* cone: axis length */
	float pad2;
} Ox9Object;

#define OX9_OF_AMBEXCL	1	/* excluded from the ambient calculation (-ae, -ai) */

/* Materials. arg layout follows the Radiance real arguments, except:
 * light, illum, glow and spot keep r g b (and glow radius or spot angle) in
 * arg[0..3]; spot also has its aim (unit) in arg[4..6], solid angle in
 * arg[7] and focal length in arg[8]. */
#define OX9_MF_TRANSP	1	/* istransp(): ignored by the -i irradiance hack */
#define OX9_MF_UNHANDLED	2	/* no GPU support: treated as black */

typedef struct {
	int type;			/* Radiance MAT_* */
	int func;			/* index into functions, -1 if none */
	int alt;			/* illum/mirror alternate material: index, -1 none, -2 void */
	int flags;			/* OX9_MF_* */
	float arg[10];
} Ox9Material;

/* Pattern functions (brightfunc/colorfunc) the GPU evaluates. */
#define OX9_F_SKYBRIGHT	1	/* skybr in skybright.cal (gensky) */
#define OX9_F_PEREZLUM	2	/* skybright in perezlum.cal (gendaylit) */

typedef struct {
	int type;			/* OX9_F_* */
	int pad[3];
	float arg[12];		/* real arguments of the pattern */
	float xform[9];		/* row-major 3x3 applied to directions (inverse transform) */
	float pad2[3];
} Ox9Function;

/* Light sources: a copy of Radiance's source[] after marksources() and
 * markvirtuals(). */
typedef struct {
	float3 sloc;		/* direction or position */
	float3 ss[3];		/* U, V, W dimension vectors */
	float srad;			/* maximum radius */
	float ss2;			/* solid angle or projected area */
	float prox;			/* glow proximity (SPROX) */
	int sflags;			/* Radiance S* flags */
	int obj;			/* object index of the source surface, -1 if distant */
	int material;		/* material of the source surface */
	int next;			/* virtual source: source aimed at next */
	int weak;			/* source material is illum or glow (weaksrcmat) */
	int otype;			/* Radiance type of the source surface (for partitioning) */
	int has_spot;
	float spot_siz, spot_flen;
	float3 spot_aim;
} Ox9Source;

/* Radiance ray type flags (ray.h) */
#define OX9_PRIMARY		01
#define OX9_SHADOW		02
#define OX9_REFLECTED	04
#define OX9_REFRACTED	010
#define OX9_TRANS		020
#define OX9_AMBIENT		040
#define OX9_SPECULAR	0100
#define OX9_RAYREFL		(OX9_SHADOW|OX9_REFLECTED|OX9_AMBIENT|OX9_SPECULAR)

typedef struct {
	OptixTraversableHandle top;	/* scene; 0 = empty scene (every ray misses) */

	/* rtrace */
	Ox9RayData *rays;
	unsigned int ray_count;
	int imm_irrad;				/* -I: compute irradiance at each ray origin */

	/* Scene */
	const Ox9Object *objects;
	const int *tri_obj;			/* triangle -> object */
	const int *custom_obj;		/* custom primitive -> object */
	const Ox9Material *materials;
	const Ox9Function *functions;
	const Ox9Source *sources;
	int source_count;
	int lamb;					/* index of the Lambertian material for -i and -I */

	/* Radiance settings */
	float minweight;			/* -lw */
	int maxdepth;				/* -lr */
	int backvis;				/* -bv */
	int directvis;				/* -dv */
	int do_irrad;				/* -i */
	float specthresh;			/* -st */
	float specjitter;			/* -ss */
	float dstrsrc;				/* -dj */
	float srcsizerat;			/* -ds */
	float3 ambval;				/* -av, adjusted as ambient.c does without an ambient calculation */
	int ambounce;				/* -ab */
	int ambdiv;					/* -ad */
	unsigned int seed;			/* random sequence for this launch */
	unsigned int max_rays;		/* rays traced per launch index before giving up */

	Ox9ErrorRecord *error;		/* device exception record, always set */
} Ox9LaunchParams;

/* User exception codes (raised with optixThrowException or recorded directly) */
#define OX9_EXC_STACK	1		/* ray tree deeper than the tracer's stack */
#define OX9_EXC_RAYS	2		/* ray tree larger than max_rays */

#ifdef __cplusplus
}
#endif
