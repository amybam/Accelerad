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
	/* First intersection, for the rtrace outputs L, p, N, n, c, s, m and M:
	 * the surface as shading left it (rflips gives the parity of its flips) */
	float3 hit_p;			/* rop */
	float3 hit_n;			/* ron */
	float3 hit_pert;		/* pert */
	float hit_t;			/* rot, FHUGE for none */
	float hit_rod;			/* rod */
	float hit_u, hit_v;		/* uv */
	int hit_obj;			/* Ox9Object hit, -2 - source for a distant source, -1 for none */
	int hit_flips;			/* rflips & 1 */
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
	unsigned int clip;	/* bit of the object's modifier among those antimatter clips, 0 if none */
} Ox9Object;

#define OX9_OF_AMBEXCL	1	/* excluded from the ambient calculation (-ae, -ai) */
#define OX9_OF_MESH		2	/* mesh triangles: normal from the vertices, vertex normals and (u,v) */

/* Where geometry is placed: one entry per OptiX instance (its instanceId).
 * Entry 0 is the scene itself. Octree instances and meshes add entries, one
 * per placement, nested instances flattened (Radiance's o_instance() and
 * o_mesh() rules: the outermost instance with a modifier shades every
 * surface below it with that modifier). */
typedef struct {
	int obj;			/* object that shades every hit (instance or mesh with a modifier), -1 for the hit's own */
	int has_xf;			/* functions see coordinates through xf (Radiance r->rox) */
	float bxf[12];		/* r->rox->b: world to local, rows 0-3 of Radiance's 4x4 (row vectors) */
	float bsca;
	float fxf[12];		/* r->rox->f: local to world */
	float fsca;
	int placed;			/* geometry is transformed (not the scene's identity placement) */
} Ox9Instance;

/* Per-vertex attributes of mesh triangles (Radiance MESHVERT). */
typedef struct {
	float3 n;			/* vertex normal (MT_N) */
	float u, v;			/* local coordinates (MT_UV) */
	int fl;				/* MT_* flags */
} Ox9VertAttr;

/* Materials. arg layout follows the Radiance real arguments, except:
 * light, illum, glow and spot keep r g b (and glow radius or spot angle) in
 * arg[0..3]; spot also has its aim (unit) in arg[4..6], solid angle in
 * arg[7] and focal length in arg[8]. */
#define OX9_MF_TRANSP	1	/* istransp() or isBSDFproxy(): ignored by the -i irradiance hack */
#define OX9_MF_UNHANDLED	2	/* no GPU support: treated as black */
#define OX9_MF_BRTDIR	4	/* BRTDfunc whose red BRTD is not "0": direct() always */

typedef struct {
	int type;			/* Radiance MAT_*, or OX9_MAT_MIX */
	int func;			/* mix: coefficient function; -1 if none */
	int alt;			/* illum/mirror alternate material, mix foreground: index, -1 none, -2 void */
	int flags;			/* OX9_MF_* */
	int mods;			/* first pattern or texture applied (raytexture()), -1 for none */
	int alt2;			/* mix background: index, -1 none */
	int func2, func3;	/* more functions: see getMaterial() in ox9_scene.c; antimatter: func2 holds
						 * the bits of the modifiers it clips (Ox9Object.clip) */
	int src;			/* mixture: how its coefficient is found (OX9_SRC_*) */
	int data;			/* OX9_SRC_DATA, OX9_SRC_PICT: first Ox9Data; OX9_SRC_TEXT: Ox9Text offset in
						 * params.words; plasdata, metdata, transdata: the Ox9Data */
	float arg[10];
} Ox9Material;

/* A mixfunc whose foreground or background is a material: shade with both,
 * weighted by its coefficient (raymixture()). Not a Radiance type number. */
#define OX9_MAT_MIX		1000
#define OX9_MAT_SCATTER	1001	/* srcscatter() of a ray (params.scatter_mat, no Radiance object) */

/* Patterns and textures applied before a material shades (raytexture()),
 * a linked list in params.mods. */
typedef struct {
	int kind;			/* OX9_MOD_* */
	int func;			/* index into functions */
	int next;			/* next modifier, -1 at the end */
	int fore, back;		/* mix: the two lists mixed (-1 for none) */
	int src;			/* OX9_SRC_*: where the values come from */
	int func2;			/* OX9_SRC_DATA, OX9_SRC_PICT: function applied to the data values */
	int data;			/* first Ox9Data, or the Ox9Text offset in params.words */
} Ox9Mod;

/* Where a pattern's, texture's or mixture's values come from:
 * OX9_SRC_FUNC: func's outputs (*func types).
 * OX9_SRC_DATA: func gives the coordinates, datavalue() of each Ox9Data
 *   (1 or 3, consecutive), then func2 (the sarg functions) of those values
 *   (brightdata, colordata, texdata, mixdata).
 * OX9_SRC_PICT: as DATA, with the coordinates swapped (colorpict, mixpict).
 * OX9_SRC_TEXT: the Ox9Text at data: foreground or background values
 *   (brighttext, colortext; mixtext: 1 or 0). */
#define OX9_SRC_FUNC	0
#define OX9_SRC_DATA	1
#define OX9_SRC_PICT	2
#define OX9_SRC_TEXT	3

/* A data array (getdata(), getpict()), interpolated by datavalue(). Values
 * and point lists live in params.words: floats, or COLRs for pictures. */
#define OX9_MAXDDIM		5
typedef struct {
	int nd;				/* dimensions */
	int type;			/* 0 float data, 1 2 3 the red, green or blue of a picture's COLRs */
	int arr;			/* first value in params.words */
	int pad;
	struct {
		float org, siz;	/* coordinate domain */
		int ne;			/* number of elements */
		int p;			/* irregular points: first in params.words; -1 for evenly spaced */
	} dim[OX9_MAXDDIM];
} Ox9Data;

/* A BSDF (libbsdf data, packed by ox9_bsdf.c) in params.words. Offsets in
 * it are relative to its first word; 0 means none.
 * Header: magic, rLambFront, rLambBack, tLamb (each XYZ then Y, floats),
 *   the offsets of the rf, rb, tf and tb distributions, and cie_rgb()'s
 *   XYZ to RGB matrix (9 floats).
 * Distribution: minProjSA, maxHemi (floats), ncomp, component offsets.
 * Component: type (OX9_COMP_*), its data, nch, then nch XYZ-per-Y triples.
 * Klems matrix: OX9_KLEMS_* fields; values [out][in][channel]; per input
 *   index a cumulative distribution of nout+1 unsigned and its total, and
 *   per output index the reversed ones (ninc+1 and a total).
 * Basis: nangles, nlat, then nlat+1 (tmin, nphis) pairs.
 * Tensor tree: OX9_TREE_* fields. A node: ndim | log2GR << 8 (log2GR 0xff
 *   for a branch), then 2^ndim child offsets or the grid of float values.
 *   A grid (front or back incident side): per cell, the offset of the
 *   distribution libbsdf makes for that incident direction, and the
 *   direction (3 floats). A distribution: OX9_TCD_* fields, then calen+1
 *   (Hilbert index, cumulative value) pairs. */
#define OX9_BSDF_MAGIC		0
#define OX9_BSDF_MAGICV		0x42534446u
#define OX9_BSDF_RLF		1
#define OX9_BSDF_RLB		5
#define OX9_BSDF_TL			9
#define OX9_BSDF_RF			13
#define OX9_BSDF_RB			14
#define OX9_BSDF_TF			15
#define OX9_BSDF_TB			16
#define OX9_BSDF_XYZ2RGB	17
#define OX9_BSDF_SIZE		26
#define OX9_COMP_TYPE		0
#define OX9_COMP_DATA		1
#define OX9_COMP_NCH		2
#define OX9_COMP_XYZ		3
#define OX9_COMP_SIZE		12
#define OX9_COMP_KLEMS		1
#define OX9_COMP_TREE		2
#define OX9_KLEMS_NINC		0
#define OX9_KLEMS_NOUT		1
#define OX9_KLEMS_IKIND		2
#define OX9_KLEMS_OKIND		3
#define OX9_KLEMS_IBASIS	4
#define OX9_KLEMS_OBASIS	5
#define OX9_KLEMS_VALUES	6
#define OX9_KLEMS_CDF		7
#define OX9_KLEMS_CTOT		8
#define OX9_KLEMS_RCDF		9
#define OX9_KLEMS_RCTOT		10
#define OX9_KLEMS_SIZE		11
#define OX9_KLEMS_FO		0	/* fo_getvec(), fo_getndx() */
#define OX9_KLEMS_FI		1
#define OX9_KLEMS_BO		2
#define OX9_KLEMS_BI		3
#define OX9_TREE_SIDEF		0
#define OX9_TREE_NDIM		1
#define OX9_TREE_Y			2
#define OX9_TREE_U			3
#define OX9_TREE_V			4
#define OX9_TREE_GRIDF		5
#define OX9_TREE_GRIDB		6
#define OX9_TREE_SIZE		7
#define OX9_TCD_TOTAL		0
#define OX9_TCD_CALEN		1
#define OX9_TCD_SIDEF		2
#define OX9_TCD_ISO			3
#define OX9_TCD_PSAMIN		4
#define OX9_TCD_PSAMAX		5
#define OX9_TCD_SIZE		6
#define OX9_BSDF_GRID3		32	/* incident grid of an isotropic (3D) tree */
#define OX9_BSDF_GRID4		16	/* per axis, of an anisotropic (4D) tree */

/* A text pattern (text.c) in params.words, all 32-bit words:
 *   float anchor[3], right[3], down[3], scale (the x scale of intext()),
 *   float fore[3], back[3] (brighttext: the brightness three times;
 *     mixtext: 1 and 0), int nlines, int font (offset of its Ox9Font),
 *   then per line: int width, int nchars, then nchars spacings and nchars
 *   characters.
 * A font: 256 glyph offsets (0 for none), each glyph: int nverts, left,
 *   right, top, bottom, then 2 * nverts coordinates. */
#define OX9_TEXT_NLINES	16
#define OX9_TEXT_FONT	17
#define OX9_TEXT_LINES	18

#define OX9_MOD_BRIGHT	1	/* brightfunc: pcol *= value */
#define OX9_MOD_COLOR	2	/* colorfunc: pcol *= (r, g, b) */
#define OX9_MOD_TEXTURE	3	/* texfunc: pert += (dx, dy, dz) in world coordinates */
#define OX9_MOD_MIX		4	/* mixfunc of two pattern lists */

/* Functions the GPU evaluates: the sky generators' (exact ports) and any
 * other .cal expression (compiled by ox9_calc.c). */
#define OX9_F_SKYBRIGHT	1	/* skybr in skybright.cal (gensky) */
#define OX9_F_PEREZLUM	2	/* skybright in perezlum.cal (gendaylit) */
#define OX9_F_CALC		3	/* compiled expressions */

typedef struct {
	int type;			/* OX9_F_* */
	int entry;			/* OX9_F_CALC: first instruction in params.func_code */
	int nout;			/* OX9_F_CALC: values the program returns */
	int pad;
	float arg[12];		/* real arguments of the pattern (sky functions) */
	float xform[9];		/* sky functions: row-major 3x3 applied to directions (inverse transform) */
	float bsca;			/* f->bxp->sca */
	float bxf[12];		/* f->bxp: rows 0-3 of Radiance's 4x4 (row vectors), world to function space */
	float fxf[12];		/* f->fxp (textures): function space to world */
	float fsca;			/* f->fxp->sca */
	int pad2[3];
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
	unsigned int mist;	/* bits of the mists whose source lists name it */
	int pn;				/* virtual source: projection number (sa.sv.pn, prism2) */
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
	int pad;
	double f;			/* constant */
} Ox9Op;

enum {
	OX9_OP_END,			/* done: the bin value is the top of the stack (rcontrib) */
	OX9_OP_NUM,			/* push f */
	OX9_OP_CHAN,		/* push ray channel a ($1 to $27, see func.c chanvalue(); OX9_CHAN_* beyond) */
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
	OX9_OP_UNDEF,		/* an undefined variable or function: fatal, as on the CPU */
	OX9_OP_OUT,			/* pop the value of output a */
	OX9_OP_IN,			/* push input a (arguments of a function called by name, as funvalue()) */
	OX9_OP_FADDR,		/* push the address b of a function (a function passed as an argument) */
	OX9_OP_CALLARG,		/* call the function whose address is argument b, with the top a values */
	OX9_OP_ARGTAB		/* arg(n) with a computed n: pop n; the a OX9_OP_NUM entries that follow hold the real arguments */
};

/* Library functions for OX9_OP_LIB */
enum {
	OX9_LIB_SQRT, OX9_LIB_SIN, OX9_LIB_COS, OX9_LIB_TAN, OX9_LIB_ASIN, OX9_LIB_ACOS,
	OX9_LIB_ATAN, OX9_LIB_ATAN2, OX9_LIB_EXP, OX9_LIB_LOG, OX9_LIB_LOG10, OX9_LIB_FLOOR,
	OX9_LIB_CEIL, OX9_LIB_RAND, OX9_LIB_ERF, OX9_LIB_ERFC, OX9_LIB_MIN, OX9_LIB_MAX,
	OX9_LIB_NOISE3, OX9_LIB_NOISE3X, OX9_LIB_NOISE3Y, OX9_LIB_NOISE3Z, OX9_LIB_FNOISE3
};

/* Channels beyond Radiance's $1 to $27: the variables m_brdf.c and
 * m_brdf2.c set for *func and *data materials (setbrdfunc()). */
#define OX9_CHAN_NXP	28
#define OX9_CHAN_NYP	29
#define OX9_CHAN_NZP	30
#define OX9_CHAN_RDOTP	31
#define OX9_CHAN_CRP	32
#define OX9_CHAN_CGP	33
#define OX9_CHAN_CBP	34
#define OX9_CHAN_DXA	35	/* m_direct(): DxA, DyA, DzA, the direction to the next source */
#define OX9_CHAN_DYA	36
#define OX9_CHAN_DZA	37

#define OX9_CALC_VARS	128	/* variables one program may cache */
#define OX9_CALC_OUT	9	/* values one program may return */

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

/* Photon maps (pmapkdt.c): the kd-tree as Radiance builds it, a balanced
 * tree in heap order (node n at index n - 1, children 2n and 2n + 1). */
typedef struct {
	float3 pos;
	float3 flux;		/* decoded from the stored RGBE */
	unsigned int bits;	/* normal x, y, z as signed bytes in bits 0-23 (x first), kd
						 * discriminator in bits 24-25, caustic flag in bit 26 */
} Ox9Photon;

#define OX9_PMAP_DENSITY	1	/* photonDensity(): global and caustic maps */
#define OX9_PMAP_PRECOMP	2	/* photonPreCompDensity() */
#define OX9_PMAP_QMAX		1025	/* largest search queue (bandwidth + 1) */

typedef struct {
	const Ox9Photon *photons;	/* NULL: none */
	unsigned int count;
	int type;			/* OX9_PMAP_* */
	int qlen;			/* search queue length: bandwidth + 1 */
	float maxdist2;		/* search radius squared (maxDist0 at the first lookup) */
} Ox9PhotonMap;

/* One hemisphere sample of a record being made (AMBSAMP). */
typedef struct {
	float3 v;			/* sample radiance */
	float d;			/* reciprocal distance */
	float3 p;			/* first intersection (clamped for misses) */
	int ok;				/* the sample ray was spawned */
	int nss;			/* -as: more samples to take in this division (ambsupersamp()) */
	float e;			/* -as: its estimated variance (getambdiffs()) */
} Ox9AmbSample;

#define OX9_AMB_RAYS	0	/* trace params.rays */
#define OX9_AMB_SAMPLE	1	/* trace hemisphere samples of params.amb_todo */
#define OX9_AMB_REDUCE	2	/* make records from the row sums and samples */
#define OX9_AMB_ROWS	3	/* sum each row of the samples (one thread per row) */
#define OX9_AMB_SSPLAN	4	/* -as: where to take more samples (one thread per record) */
#define OX9_AMB_SSAMPLE	5	/* -as: take them, averaged into the samples */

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
	const Ox9Instance *instances;	/* instanceId -> placement */
	const float3 *vertices;		/* triangle vertices (all geometry sets) */
	const uint3 *indices;		/* triangle -> vertices */
	const Ox9VertAttr *vattr;	/* mesh vertex attributes, parallel to vertices (NULL if no mesh) */
	const Ox9Material *materials;
	const Ox9Function *functions;
	const Ox9Mod *mods;			/* patterns and textures of materials */
	const Ox9Op *func_code;		/* compiled .cal expressions of functions */
	const Ox9Data *data;		/* data arrays and pictures */
	const unsigned int *words;	/* their values, texts and fonts */
	const Ox9Source *sources;
	int source_count;
	int lamb;					/* index of the Lambertian material for -i and -I */
	int scatter_mat;			/* index of the OX9_MAT_SCATTER material */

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
	float3 mist_amb;			/* -av as given: rayparticipate()'s ambient in-scattering */
	Ox9PhotonMap pmap_amb;		/* ambPmap(): the precomputed or else the global photon map */
	Ox9PhotonMap pmap_caustic;	/* ambPmapCaustic() */
	int pmap_on;				/* photonMapping: ambient paths are in the photon maps */
	int pmap_srcskip;			/* srcRayInPmap(): sources reached through glass are in them too */
	float pmap_cusize;			/* find1Photon()'s search radius "squared" (thescene.cusize) */
	float3 cext;				/* -me cextinction */
	float3 albedo;				/* -ma salbedo */
	float gecc;					/* -mg seccg */
	float ssampdist;			/* -ms */
	int ambounce;				/* -ab */
	int ambdiv;					/* -ad */
	int ambssamp;				/* -as */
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
#define OX9_EXC_CALC	3		/* .cal expression nested too deeply */
#define OX9_EXC_UNDEF	4		/* .cal expression reached an undefined variable or function */

#ifdef __cplusplus
}
#endif
