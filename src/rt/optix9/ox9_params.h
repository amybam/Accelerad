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

/* Hit group records: 0 triangles, 1 custom primitives (both in the scene),
 * 2 irradiance cache records (traced on their own). */
#define OX9_SBT_AMBIENT	2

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
	int cmod;			/* rcontrib: index of the object's modifier in contrib_mods, -1 if not tracked */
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
	int robj;			/* Radiance object number of the source surface (source[].so) */
	int cmod;			/* rcontrib: tracked modifier of a distant source, -1 if none */
} Ox9Source;

/* ---- rcontrib ----
 *
 * Each tracked modifier (-m) owns nbins consecutive bins starting at
 * start_bin. Its bin number comes from its -b expression, compiled by the
 * host (ox9_calc.c) into a small stack program that ox9_radiance.cuh runs. */
typedef struct {
	int start_bin;
	int nbins;
	int entry;			/* first instruction of the bin program, -1 for bin 0 */
	int nvars;			/* variables the program caches during one evaluation */
} Ox9Modifier;

typedef struct {
	int op;				/* OX9_OP_* */
	int a, b;			/* operands (meaning depends on op) */
	float f;			/* constant */
} Ox9Op;

enum {
	OX9_OP_END,			/* return the top of the stack as the bin value */
	OX9_OP_NUM,			/* push f */
	OX9_OP_CHAN,		/* push ray channel a ($1 to $27, see func.c chanvalue()) */
	OX9_OP_ARG,			/* push argument a (1-based) of the current function */
	OX9_OP_NEG, OX9_OP_ADD, OX9_OP_SUB, OX9_OP_MUL, OX9_OP_DIV, OX9_OP_POW,
	OX9_OP_LIB,			/* replace the top a values with library function b of them */
	OX9_OP_JMP,			/* jump to a */
	OX9_OP_JLE0,		/* pop; jump to a if the value is not positive (if()) */
	OX9_OP_SELECT,		/* select() with a arguments: pop the index, then jump through the a OX9_OP_JTAB entries that follow (index 1 .. a-1, then the end) */
	OX9_OP_JTAB,		/* jump table entry: target a */
	OX9_OP_VAR,			/* push variable slot a, evaluating its code at b first if not yet cached */
	OX9_OP_CALL,		/* call the function at b with the top a values as arguments */
	OX9_OP_RET,			/* return from a function or variable evaluation */
	OX9_OP_UNDEF		/* an undefined variable or function: fatal, as on the CPU */
};

/* Library functions for OX9_OP_LIB */
enum {
	OX9_LIB_SQRT, OX9_LIB_SIN, OX9_LIB_COS, OX9_LIB_TAN, OX9_LIB_ASIN, OX9_LIB_ACOS,
	OX9_LIB_ATAN, OX9_LIB_ATAN2, OX9_LIB_EXP, OX9_LIB_LOG, OX9_LIB_LOG10, OX9_LIB_FLOOR,
	OX9_LIB_CEIL, OX9_LIB_RAND, OX9_LIB_ERF, OX9_LIB_ERFC, OX9_LIB_MIN, OX9_LIB_MAX
};

#define OX9_CALC_VARS	64	/* variables one bin program may cache */

/* Radiance ray type flags (ray.h) */
#define OX9_PRIMARY		01
#define OX9_SHADOW		02
#define OX9_REFLECTED	04
#define OX9_REFRACTED	010
#define OX9_TRANS		020
#define OX9_AMBIENT		040
#define OX9_SPECULAR	0100
#define OX9_RAYREFL		(OX9_SHADOW|OX9_REFLECTED|OX9_AMBIENT|OX9_SPECULAR)

/* ---- Irradiance cache (-aa > 0, port phase 6) ----
 *
 * The host (ox9_ambient.c) fills the cache before a launch: collect
 * launches find where lookups miss, sample launches trace the hemispheres
 * of new records and reduce launches turn those samples into records
 * (value, radii, gradients) as Radiance's makeambient() does. Records are
 * custom primitives in their own acceleration structure; a lookup is a
 * short ray whose intersection program sums the records that cover it. */

/* A cached ambient value (Radiance AMBVAL). */
typedef struct {
	float3 pos;			/* position */
	float3 ndir;		/* unit normal */
	float3 udir;		/* unit direction of rad[0] */
	float3 val;			/* value (mean radiance of the hemisphere) */
	float rad[2];		/* anisotropic radii (rad[0] <= rad[1]) */
	float gpos[2];		/* translational gradient */
	float gdir[2];		/* rotational gradient */
	float weight;		/* AVGREFL^lvl, or the heuristic override */
	int lvl;			/* ambient level (recursion depth); -1 for a failed record */
	unsigned int corral;	/* potential light leak directions (ambcorral()) */
	int pad;
} Ox9AmbRecord;

/* A place where a lookup found no record: a record to make. */
typedef struct {
	float3 pos;			/* r->rop */
	float3 nrm;			/* r->ron, flipped for the far side */
	float weight;		/* r->rweight */
	int rlvl;			/* r->rlvl */
	int crtype;			/* r->crtype */
	int level;			/* ambient level (r.adepth) */
} Ox9AmbRequest;

/* One hemisphere sample of a record being made (AMBSAMP). */
typedef struct {
	float3 v;			/* sample radiance */
	float d;			/* reciprocal distance */
	float3 p;			/* first intersection (clamped for misses) */
	int ok;				/* the sample ray was spawned */
} Ox9AmbSample;

#define OX9_AMB_RAYS	0	/* trace params.rays */
#define OX9_AMB_SAMPLE	1	/* trace hemisphere samples of params.amb_todo */
#define OX9_AMB_REDUCE	2	/* make records from the row sums and samples */
#define OX9_AMB_ROWS	3	/* sum each row of the samples (one thread per row) */

/* Sums over one row of a record's sample grid: ambHessian() and
 * ambdirgrad() split by row so that a record's work spreads over amb_ns
 * threads. doambient() weights samples by Y = bright(v) * d + K, with d and
 * K known only once the average is, so each sum is kept twice: weighted by
 * bright(v) (..b) and by 1 (..1). */
typedef struct {
	double hb[9], h1[9];	/* Hessian of the triangles of grid row i and i+1 */
	double gb[3], g1[3];	/* their gradient */
	double db[3], d1[3];	/* ambdirgrad(): sum of (p - pos) / (nrm . (p - pos)) */
	double acol[3];		/* sum of the row's sample values */
	int nok;			/* samples in the row that were spawned */
	int pad;
} Ox9AmbRow;

#define OX9_AMB_NS_MAX	64	/* hemisphere divisions per axis for one record */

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

	/* rcontrib (contrib_bins == 0 for rtrace) */
	float3 *contrib;			/* contrib_bins values per ray */
	unsigned int contrib_bins;
	int contrib_value;			/* -V: contributions rather than coefficients */
	const Ox9Modifier *contrib_mods;
	const Ox9Op *contrib_code;
	unsigned int *bad_bins;		/* count of bin numbers out of range (ignored, as on the CPU) */

	/* Irradiance cache (ambacc == 0 for none) */
	float ambacc;				/* -aa */
	float minarad, maxarad;		/* from -ar */
	float cusize;				/* scene cube size */
	int amb_mode;				/* OX9_AMB_* */
	int amb_collect;			/* find missing records: no direct light, no fallback sampling */
	OptixTraversableHandle amb_top;	/* records; 0 = none yet */
	const Ox9AmbRecord *amb_records;
	unsigned int *amb_misses;	/* lookups that found no record and sampled the hemisphere instead */
	float amb_cell;				/* collect: grid cell for one request per cell */
	unsigned long long *amb_keys;	/* collect: hash table of occupied cells */
	unsigned int amb_key_mask;	/* collect: table size - 1 */
	Ox9AmbRequest *amb_requests;	/* collect: requests found */
	unsigned int *amb_request_count;
	unsigned int amb_request_max;
	const Ox9AmbRequest *amb_todo;	/* sample, reduce: records to make */
	unsigned int amb_todo_count;
	int amb_ns;					/* sample, reduce: divisions per axis (the launch width is amb_ns^2) */
	Ox9AmbSample *amb_samples;	/* sample, reduce: amb_ns^2 per record */
	unsigned int *amb_done;		/* collect: one bit per launch index, set once every lookup of its
								 * tree found a record; later rounds skip it (NULL: none) */
	unsigned int amb_done_base;	/* collect: bit of the launch's first sample */
	Ox9AmbRow *amb_rows;		/* rows, reduce: amb_ns per record */
	Ox9AmbRecord *amb_out;		/* reduce: new records */
	OptixAabb *amb_aabbs;		/* reduce: their bounds */

	Ox9ErrorRecord *error;		/* device exception record, always set */
} Ox9LaunchParams;

/* User exception codes (raised with optixThrowException or recorded directly) */
#define OX9_EXC_STACK	1		/* ray tree deeper than the tracer's stack */
#define OX9_EXC_RAYS	2		/* ray tree larger than max_rays */
#define OX9_EXC_CALC	3		/* bin expression nested too deeply */
#define OX9_EXC_UNDEF	4		/* bin expression reached an undefined variable or function */

#ifdef __cplusplus
}
#endif
