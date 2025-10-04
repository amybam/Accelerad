/*
 *  ox9_radiance.cuh - Radiance's ray evaluation on the GPU (OptiX 7+).
 *
 *  A port of the CPU code paths that rtrace uses without an irradiance
 *  cache (-ab 0, or -aa 0): raytrace.c (rayorigin, raytrans, rayshade),
 *  source.c (direct, sourcehit, m_light), srcsamp.c (nextssamp and source
 *  partitioning), normal.c (m_normal, dirnorm, gaussamp), glass.c,
 *  m_mirror.c, ambient.c and ambcomp.c (multambient, samp_hemi, ambsample
 *  without storage), and the sky functions of skybright.cal and perezlum.cal.
 *
 *  Radiance evaluates a ray tree recursively. Every value in that tree is a
 *  sum of child values times coefficients, so here the tree is walked with
 *  an explicit stack: each pending ray carries the product of coefficients
 *  from the root (its contribution weight), and light found anywhere is
 *  added to the root's value directly. Shadow rays are traced as soon as
 *  direct() makes them, in their own loop; an ambient hemisphere is one
 *  stack entry that spawns its samples one at a time. OptiX never recurses
 *  (trace depth 1).
 *
 *  Differences from the CPU, by design:
 *  - All shadow rays are tested (as with -dt 0); the CPU skips some below
 *    the -dt threshold and estimates them from hit statistics.
 *  - Random numbers (specular sampling, -dj jitter, Russian roulette) come
 *    from a per-ray PCG generator, not Radiance's urand() sequences.
 *  - Ambient hemispheres are not super-sampled (-as) and samples are not
 *    tested for collisions (ambcollision()).
 *  - Arithmetic is single precision except where noted.
 */

#pragma once

#include "ox9_device.h"

#define OX9_FTINY	1e-6f
#define OX9_FHUGE	1e10f
#define OX9_PI		3.14159265358979323846f
#define OX9_MAXSPART	64
#define OX9_STACK	64		/* pending rays per launch index */
#define OX9_MAXSAMP	8		/* specular samples taken from one surface (-ss > 1.5) */

/* Radiance object and material types (common/otypes.h) */
#define OX9_OBJ_FACE		0
#define OX9_OBJ_CONE		1
#define OX9_OBJ_SPHERE		2
#define OX9_OBJ_RING		4
#define OX9_OBJ_CYLINDER	5
#define OX9_OBJ_CUP			7
#define OX9_OBJ_BUBBLE		8
#define OX9_OBJ_TUBE		9
#define OX9_MAT_PLASTIC		12
#define OX9_MAT_METAL		13
#define OX9_MAT_GLASS		14
#define OX9_MAT_TRANS		15
#define OX9_MAT_GLOW		27
#define OX9_MAT_LIGHT		29
#define OX9_MAT_ILLUM		30
#define OX9_MAT_SPOT		31
#define OX9_MAT_MIRROR		33

/* Source flags (rt/source.h) */
#define OX9_SDISTANT	01
#define OX9_SSKIP		02
#define OX9_SPROX		04
#define OX9_SSPOT		010
#define OX9_SVIRTUAL	020
#define OX9_SFLAT		040
#define OX9_SCIR		0100
#define OX9_SCYL		0200
#define OX9_SFOLLOW		0400
#define OX9_STRANSILLUM	0x10000	/* added by the host: transillum() of the source material */

#define OX9_SU	0
#define OX9_SV	1
#define OX9_SW	2

/* ---- Small vector helpers ---- */

static __forceinline__ __device__ float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
static __forceinline__ __device__ float3 f3(float a) { return make_float3(a, a, a); }
static __forceinline__ __device__ float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __forceinline__ __device__ float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __forceinline__ __device__ float3 operator-(float3 a) { return f3(-a.x, -a.y, -a.z); }
static __forceinline__ __device__ float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
static __forceinline__ __device__ float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ float3 operator*(float s, float3 a) { return f3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ void operator+=(float3 &a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
static __forceinline__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __forceinline__ __device__ float3 cross(float3 a, float3 b)
{
	return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __forceinline__ __device__ float length(float3 a) { return sqrtf(dot(a, a)); }
/* normalize() returning the original length, like Radiance's */
static __forceinline__ __device__ float normalizeLen(float3 &a)
{
	const float len = length(a);
	if (len > 0.0f) a = a * (1.0f / len);
	return len;
}
static __forceinline__ __device__ float intens(float3 c) { return fmaxf(c.x, fmaxf(c.y, c.z)); }
static __forceinline__ __device__ float comp(float3 c, int i) { return i == 0 ? c.x : i == 1 ? c.y : c.z; }
static __forceinline__ __device__ float3 fromArray(const float *a) { return f3(a[0], a[1], a[2]); }

/* ---- Random numbers ---- */

struct Ox9Rng {
	unsigned long long state;
	__device__ void init(unsigned int seq, unsigned int seed)
	{
		state = 0ull;
		next();
		state += 0x853c49e6748fea9bull ^ ((unsigned long long)seed << 32) ^ seq;
		next();
	}
	__device__ unsigned int next()
	{
		const unsigned long long old = state;
		state = old * 6364136223846793005ull + 1442695040888963407ull;
		const unsigned int xorshifted = (unsigned int)(((old >> 18u) ^ old) >> 27u);
		const unsigned int rot = (unsigned int)(old >> 59u);
		return (xorshifted >> rot) | (xorshifted << ((-(int)rot) & 31));
	}
	__device__ float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }	/* [0,1) */
};

/* ---- Rays and hits ---- */

/* A pending ray: the parts of Radiance's RAY the evaluation needs. */
struct Ox9Ray {
	float3 org, dir;
	float3 coef;	/* product of coefficients from the root ray */
	float weight;	/* rweight */
	float rmax;		/* maximum distance, 0 for none */
	float dist;		/* summed rot of the ancestors (raydist(r, PRIMARY) minus rot) */
	int crtype;		/* cumulative ray type */
	int rlvl;		/* reflection level */
	int rsrc;		/* source aimed at, -1 for none */
	int lengthen;	/* add this ray's distance to the root's effective length */
	int adepth;		/* ambient hemispheres above this ray (rdepth in multambient()) */
	/* A stack entry is either a ray or an ambient hemisphere (kind OX9_HEMI)
	 * that hands out its samples one at a time, so a hemisphere of -ad
	 * samples takes one stack entry. A hemisphere keeps the surface point in
	 * org, the surface normal in dir and the sample coefficient in coef. */
	int kind;
	int ns, idx, nok;	/* hemisphere: divisions per axis, next sample, samples spawned;
					 * mark: ns is the contribution bin, -1 for none */
	float3 ux;		/* hemisphere: tangent axis */
	float sbase;	/* dist where the shadow-ray chain began (for Ts) */
};

#define OX9_RAY		0
#define OX9_HEMI	1
#define OX9_IRRAD	2	/* root of -I: evaluated without tracing */
#define OX9_MARK	3	/* rcontrib -V: end of a tracked ray's tree; coef holds the saved root value */

/* Closest hit filled in by the hit programs. */
struct Ox9Hit {
	float t;
	int obj;		/* index into params.objects, -1 for a miss */
	float3 n;		/* unit surface normal as Radiance orients it */
};

/* The surface being shaded (the hit fields of Radiance's RAY). */
struct Ox9Surf {
	float3 rop;		/* hit point */
	float3 ron;		/* normal, flipped to face the ray when a material asks */
	float rod;		/* -DOT(rdir, ron) */
	float rot;		/* distance */
	int obj;		/* object index, -1 for a distant source */
	int flat;		/* isflat(ro->otype) */
	int nocontrib;	/* m_light() zeroed the ray's rcoef: rcontrib adds nothing */
};

struct Ox9Tracer {
	Ox9Ray stack[OX9_STACK];
	int sp;
	float3 value;		/* root ray value (rcol) */
	float length;		/* root effective length (rxt) */
	unsigned int traced;
	unsigned int index;	/* launch index (row of the rcontrib output) */
	Ox9Rng rng;
	bool overflow;
};

/* ---- Tracing ---- */

static __forceinline__ __device__ bool ox9TraceClosest(const float3 &org, const float3 &dir, float tmax, Ox9Hit &hit)
{
	hit.obj = -1;
	hit.t = tmax;
	if (!params.top)
		return false;
	unsigned int p0, p1;
	ox9PackPointer(&hit, p0, p1);
	optixTrace(params.top, org, dir, ox9RayStart(org), tmax, 0.0f, OptixVisibilityMask(255),
		OPTIX_RAY_FLAG_DISABLE_ANYHIT, OX9_RAY_RADIANCE, OX9_RAY_TYPE_COUNT, OX9_RAY_RADIANCE, p0, p1);
	return hit.obj >= 0;
}

/* ---- Spawning rays (rayorigin) ---- */

/* Fill child c from parent p as rayorigin(c, rt, p, rc) does. rc may be NULL.
 * Returns false when Radiance would not spawn the ray. */
static __device__ bool ox9Spawn(Ox9Tracer &T, const Ox9Ray &p, const Ox9Surf &s, int rt, const float3 *rc, Ox9Ray &c)
{
	float rw = 1.0f;
	c.coef = p.coef;
	float3 rcoef = f3(1.0f);
	if (rc) {
		rw = fminf(intens(*rc), 1.0f);
		rcoef = *rc;
	}
	c.org = s.rop;
	c.rlvl = p.rlvl;
	if (rt & OX9_RAYREFL) {
		c.rlvl++;
		c.rsrc = -1;
		c.rmax = 0.0f;
	} else {
		c.rsrc = p.rsrc;
		c.rmax = p.rmax <= OX9_FTINY ? 0.0f : p.rmax - s.rot;
	}
	c.crtype = p.crtype | rt;
	c.weight = p.weight * rw;
	c.dist = p.dist + s.rot;
	c.lengthen = 0;
	c.adepth = p.adepth;
	c.kind = OX9_RAY;
	c.sbase = p.sbase;
	if (c.weight <= 0.0f)
		return false;
	if (!(c.crtype & OX9_SHADOW)) {
		if ((params.maxdepth <= 0) & (rc != NULL)) {	/* Russian roulette */
			if ((params.maxdepth < 0) & (c.rlvl > -params.maxdepth))
				return false;
			if (c.weight < params.minweight) {
				if (T.rng.uniform() > c.weight / params.minweight)
					return false;
				rcoef = rcoef * (params.minweight / c.weight);
				c.weight = params.minweight;
			}
		} else if (!((c.weight >= params.minweight) & (c.rlvl <= abs(params.maxdepth))))
			return false;
	}
	c.coef = c.coef * rcoef;
	return true;
}

static __forceinline__ __device__ void ox9Push(Ox9Tracer &T, const Ox9Ray &r)
{
	if (T.sp < OX9_STACK)
		T.stack[T.sp++] = r;
	else
		T.overflow = true;
}

/* raytrans(): continue the ray through the surface unchanged. */
static __device__ void ox9RayTrans(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s)
{
	Ox9Ray c;
	if (ox9Spawn(T, r, s, OX9_TRANS, NULL, c)) {
		c.dir = r.dir;
		c.lengthen = r.lengthen;
		ox9Push(T, c);
	}
}

static __forceinline__ __device__ void ox9Flip(Ox9Surf &s)
{
	s.rod = -s.rod;
	s.ron = -s.ron;
}

/* ---- Pattern functions ---- */

/* brightfunc patterns of the sky generators, evaluated at a ray direction. */
static __device__ float3 ox9Function(int index, const float3 &rdir)
{
	if (index < 0)
		return f3(1.0f);
	const Ox9Function &f = params.functions[index];
	const float *m = f.xform;
	float3 d = f3(m[0] * rdir.x + m[1] * rdir.y + m[2] * rdir.z,
		m[3] * rdir.x + m[4] * rdir.y + m[5] * rdir.z,
		m[6] * rdir.x + m[7] * rdir.y + m[8] * rdir.z);
	normalizeLen(d);
	float sky;
	float ground;
	if (f.type == OX9_F_SKYBRIGHT) {
		/* skybright.cal: A1 type, A2 zenith, A3 ground, A4 factor, A5-A7 sun */
		const float3 sun = f3(f.arg[4], f.arg[5], f.arg[6]);
		const float cosgamma = 0.999999f * dot(d, sun);
		const float gamma = acosf(cosgamma);
		const int type = (int)f.arg[0];
		sky = f.arg[1];
		if (type == 1) {	/* CIE clear */
			sky *= (0.91f + 10.0f * expf(-3.0f * gamma) + 0.45f * cosgamma * cosgamma) / f.arg[3];
			if (d.z > 0.01f)
				sky *= 1.0f - expf(-0.32f / d.z);
		} else if (type == 2) {	/* CIE overcast */
			sky *= (1.0f + 2.0f * d.z) / 3.0f;
		} else if (type == 4) {	/* CIE intermediate */
			const float zt = acosf(sun.z);
			const float eta = acosf(d.z);
			sky *= ((1.35f * sinf(5.631f - 3.59f * eta) + 3.12f) * sinf(4.396f - 2.6f * zt) + 6.37f - eta) / 2.326f *
				expf(gamma * -0.563f * ((2.629f - eta) * (1.562f - zt) + 0.812f)) / f.arg[3];
		}	/* 3: uniform */
		ground = f.arg[2];
	} else if (f.type == OX9_F_PEREZLUM) {
		/* perezlum.cal: A1 diffuse, A2 ground, A3-A7 coefficients, A8-A10 sun */
		const float3 sun = f3(f.arg[7], f.arg[8], f.arg[9]);
		const float cosgamma = 0.999999f * dot(d, sun);
		const float gamma = acosf(cosgamma);
		const float dz = fmaxf(d.z, 0.01f);
		sky = f.arg[0] * (1.0f + f.arg[2] * expf(f.arg[3] / dz)) *
			(1.0f + f.arg[4] * expf(f.arg[5] * gamma) + f.arg[6] * cosgamma * cosgamma);
		ground = f.arg[1];
	} else
		return f3(1.0f);
	/* wmean((Dz+1.01)^10, sky, (Dz+1.01)^-10, ground) */
	const float a = powf(d.z + 1.01f, 10.0f);
	const float b = powf(d.z + 1.01f, -10.0f);
	return f3((a * sky + b * ground) / (a + b));
}

/* ---- Light sources ---- */

/* spotout(): is the ray outside the spot's cone? */
static __device__ bool ox9SpotOut(const float3 &rorg, const float3 &rdir, const float3 &aim, float siz, float flen)
{
	if (flen < -OX9_FTINY) {	/* distant source */
		const float3 vd = aim - rorg;
		float d = dot(rdir, vd);
		d = dot(vd, vd) - d * d;
		return OX9_PI * d > siz;
	}
	return siz < 2.0f * OX9_PI * (1.0f + dot(aim, rdir));
}

/* sourcehit(): which distant source does an escaping ray see? -1 for none. */
static __device__ int ox9SourceHit(const Ox9Ray &r)
{
	int first, last;
	if (r.rsrc >= 0)
		first = last = r.rsrc;
	else {
		first = 0;
		last = params.source_count - 1;
	}
	int glowsrc = -1, transrc = -1;
	for (int i = first; i <= last; i++) {
		const Ox9Source &s = params.sources[i];
		if ((s.sflags & (OX9_SDISTANT | OX9_SVIRTUAL)) != OX9_SDISTANT)
			continue;
		/* within the source's solid angle? (double: 1 - cos is tiny for the sun) */
		const double c = (double)s.sloc.x * r.dir.x + (double)s.sloc.y * r.dir.y + (double)s.sloc.z * r.dir.z;
		if (2.0 * 3.14159265358979323846 * (1.0 - c) > (double)s.ss2)
			continue;
		if (first == last)
			return i;
		if (s.sflags & OX9_SSKIP) {
			if (glowsrc < 0)
				glowsrc = i;
			continue;
		}
		if (s.sflags & OX9_STRANSILLUM) {
			if (transrc < 0)
				transrc = i;
			continue;
		}
		return i;
	}
	if (transrc >= 0 && (r.crtype & (OX9_AMBIENT | OX9_SPECULAR)))
		return -1;	/* avoid overcounting */
	return glowsrc;
}

/* ---- Material shading ---- */

static __device__ void ox9RunShadow(Ox9Tracer &T, int base);

/* m_light(): light, illum, glow and spotlight. */
/* Returns the alternate material to shade with instead, or -1 when done. */
static __device__ int ox9ShadeLight(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	const bool shadow = r.crtype & OX9_SHADOW;
	const bool glowlimit = m.type == OX9_MAT_GLOW && m.arg[3] >= -OX9_FTINY;
						/* check for over-counting (badcomponent) */
	if ((r.crtype & (OX9_AMBIENT | OX9_SPECULAR)) &&
			!(shadow || s.rod < 0.0f || (glowlimit && s.rot > m.arg[3]))) {
		s.nocontrib = 1;
		return -1;
	}
	const Ox9Source *src = r.rsrc >= 0 ? &params.sources[r.rsrc] : NULL;
	const bool aimed_here = src && (s.obj < 0 || src->obj == s.obj);	/* misses only see the aimed source */
						/* wrongsource */
	if (src && !aimed_here) {
		const bool illumblock = !(src->sflags & OX9_SVIRTUAL) && s.rod > 0.0f && src->weak;
		if (m.type != OX9_MAT_ILLUM || illumblock) {
			s.nocontrib = 1;
			return -1;
		}
	}
						/* check for passed illum */
	if (m.type == OX9_MAT_ILLUM && (!src || !aimed_here || (src->sflags & OX9_SVIRTUAL))) {
		if (m.alt >= 0)
			return m.alt;
		ox9RayTrans(T, r, s);
		return -1;
	}
						/* check for invisibility (srcignore) */
	if (!(params.directvis || shadow || (glowlimit && r.dist + s.rot > m.arg[3]))) {
		s.nocontrib = 1;
		return -1;
	}
	if (s.rod < 0.0f)	/* behind */
		return -1;
	if (m.type == OX9_MAT_SPOT &&
			ox9SpotOut(r.org, r.dir, f3(m.arg[4], m.arg[5], m.arg[6]), m.arg[7], m.arg[8]))
		return -1;
	T.value += r.coef * f3(m.arg[0], m.arg[1], m.arg[2]) * ox9Function(m.func, r.dir);
	return -1;
}

/* Normal-material data (NORMDAT in normal.c) */
#define OX9_SP_REFL	01
#define OX9_SP_TRAN	02
#define OX9_SP_PURE	04
#define OX9_SP_FLAT	010
#define OX9_SP_RBLT	020
#define OX9_SP_TBLT	040

struct Ox9NormDat {
	int type;
	int specfl;
	float3 mcolor, scolor;
	float3 vrefl, prdir;
	float alpha2;
	float rdiff, rspec;
	float trans, tdiff, tspec;
	float3 pnorm;
	float pdot;
	float fest;		/* Fresnel estimate */
};

#define OX9_FRESNE(ci)	(expf(-5.85f * (ci)) - 0.00287989916f)
#define OX9_FRESTHRESH	0.017999f

/* dirnorm(): coefficient of a source sample (direction ldir, solid angle omega). */
static __device__ float3 ox9DirNorm(const Ox9NormDat &np, const float3 &rdir, const float3 &ldir, float omega)
{
	float3 cval = f3(0.0f);
	const float ldot = dot(np.pnorm, ldir);
	if (ldot < 0.0f ? np.trans <= OX9_FTINY : np.trans >= 1.0f - OX9_FTINY)
		return cval;	/* wrong side */
	float lrdiff = np.rdiff, ltdiff = np.tdiff;
	if ((np.specfl & OX9_SP_PURE) && np.rspec >= OX9_FRESTHRESH && ((lrdiff > OX9_FTINY) | (ltdiff > OX9_FTINY))) {
		const float dtmp = 1.0f - OX9_FRESNE(fabsf(ldot));
		lrdiff *= dtmp;
		ltdiff *= dtmp;
	}
	if (ldot > OX9_FTINY && lrdiff > OX9_FTINY)
		cval += np.mcolor * (ldot * omega * lrdiff * (1.0f / OX9_PI));
	if (ldot < -OX9_FTINY && ltdiff > OX9_FTINY)
		cval += np.mcolor * (-ldot * omega * ltdiff * (1.0f / OX9_PI));
	if (ldot > OX9_FTINY && (np.specfl & (OX9_SP_REFL | OX9_SP_PURE)) == OX9_SP_REFL) {
		float dtmp = np.alpha2;
		if (np.specfl & OX9_SP_FLAT)
			dtmp += omega * (0.25f / OX9_PI);
		const float3 vtmp = ldir - rdir;	/* half vector */
		float d2 = dot(vtmp, np.pnorm);
		d2 *= d2;
		const float d3 = dot(vtmp, vtmp);
		const float d4 = (d3 - d2) / d2;
		dtmp = expf(-d4 / dtmp) * d3 / (OX9_PI * d2 * d2 * dtmp);
		if (dtmp > OX9_FTINY)
			cval += np.scolor * (dtmp * ldot * omega);
	}
	if (ldot < -OX9_FTINY && (np.specfl & (OX9_SP_TRAN | OX9_SP_PURE)) == OX9_SP_TRAN) {
		float dtmp = np.alpha2 + omega * (1.0f / OX9_PI);
		dtmp = expf((2.0f * dot(np.prdir, ldir) - 2.0f) / dtmp) / (OX9_PI * dtmp);
		if (dtmp > OX9_FTINY)
			cval += np.mcolor * (dtmp * np.tspec * omega * sqrtf(-ldot / np.pdot));
	}
	return cval;
}

/* A source partition: center and size in units of 1/MAXSPART (skipparts()). */
struct Ox9Part {
	int ct[3], sz[3];
};

/* Partition a source as flatpart(), cylpart() or nopart() would. This is an
 * iterator rather than a callback so that the caller's per-leaf code, which
 * traces shadow rays, is compiled once: OptiX inlines everything that leads
 * to optixTrace(). */
struct Ox9PartNode { Ox9Part p; float3 cent, u, v; float du2, dv2; int mp; };
struct Ox9PartIter {
	Ox9PartNode stack[8];
	int sp;
	int mode;		/* 0 done, 1 single leaf (nopart), 2 cylinder, 3 flat */
	Ox9PartNode root;
};

static __device__ void ox9PartBegin(Ox9PartIter &it, int sn, const Ox9Ray &r, const float3 &rorg)
{
	const Ox9Source &src = params.sources[sn];
	int base = sn;
	for (int guard = 0; (params.sources[base].sflags & OX9_SVIRTUAL) && guard < 64; guard++)
		base = params.sources[base].next;
	const int otype = params.sources[base].otype;
	const Ox9Part whole = { { 0, 0, 0 }, { OX9_MAXSPART, OX9_MAXSPART, OX9_MAXSPART } };

	it.sp = 0;
	it.root.p = whole;
	it.mode = 1;
	if (params.srcsizerat <= OX9_FTINY ||
			!(otype == OX9_OBJ_FACE || otype == OX9_OBJ_RING || otype == OX9_OBJ_CYLINDER))
		return;	/* nopart() */

	if (otype == OX9_OBJ_CYLINDER) {	/* cylpart() */
		const float rad2 = 1.365f * dot(src.ss[OX9_SV], src.ss[OX9_SV]);
		const float3 v = rorg - src.sloc;
		float dist2 = dot(v, src.ss[OX9_SU]);
		float safedist2 = dot(src.ss[OX9_SU], src.ss[OX9_SU]);
		dist2 *= dist2 / safedist2;
		const float dist2cent = dot(v, v);
		dist2 = dist2cent - dist2;
		if (dist2 <= rad2) {
			it.mode = 0;	/* inside extended cylinder: np = 0 */
			return;
		}
		safedist2 *= 4.0f * r.weight * r.weight / (params.srcsizerat * params.srcsizerat);
		if (dist2 <= 4.0f * rad2 || dist2cent >= safedist2)
			return;
		it.root = { whole, src.sloc, src.ss[OX9_SU], f3(0.0f), safedist2, 0.0f, OX9_MAXSPART };
		it.mode = 2;
	} else {						/* flatpart() */
		const float3 v = rorg - src.sloc;
		if (dot(v, src.ss[OX9_SW]) <= 0.0f) {
			it.mode = 0;	/* behind source: np = 0 */
			return;
		}
		float dv2 = 2.0f * r.weight / params.srcsizerat;
		dv2 *= dv2;
		const float du2 = dv2 * dot(src.ss[OX9_SU], src.ss[OX9_SU]);
		dv2 *= dot(src.ss[OX9_SV], src.ss[OX9_SV]);
		it.root = { whole, src.sloc, src.ss[OX9_SU], src.ss[OX9_SV], du2, dv2, OX9_MAXSPART };
		it.mode = 3;
	}
	it.stack[it.sp++] = it.root;
}

/* Restart the iteration (after counting the leaves). */
static __forceinline__ __device__ void ox9PartRewind(Ox9PartIter &it)
{
	it.sp = 0;
	if (it.mode >= 2)
		it.stack[it.sp++] = it.root;
}

/* Next leaf partition, or false when there are no more. */
static __device__ bool ox9PartNext(Ox9PartIter &it, const float3 &rorg, Ox9Part &leaf)
{
	if (it.mode == 0)
		return false;
	if (it.mode == 1) {
		if (it.sp)
			return false;
		it.sp = 1;	/* mark the single leaf as visited */
		leaf = it.root.p;
		return true;
	}
	while (it.sp) {
		const Ox9PartNode n = it.stack[--it.sp];
		const float3 dv = rorg - n.cent;
		const float d2 = dot(dv, dv);
		if (n.mp < 2 || (it.mode == 2 ? d2 >= n.du2 : (d2 >= n.du2 && d2 >= n.dv2))) {
			leaf = n.p;
			return true;
		}
		Ox9PartNode lo = n, hi = n;
		lo.mp = hi.mp = n.mp / 2;
		float3 newax;
		int axis;
		if (it.mode == 2 || n.du2 > n.dv2) {	/* subdivide in U */
			axis = OX9_SU;
			newax = n.u * 0.5f;
			lo.u = hi.u = newax;
			lo.du2 = hi.du2 = n.du2 * 0.25f;
		} else {				/* subdivide in V */
			axis = OX9_SV;
			newax = n.v * 0.5f;
			lo.v = hi.v = newax;
			lo.dv2 = hi.dv2 = n.dv2 * 0.25f;
		}
		lo.p.sz[axis] = hi.p.sz[axis] = n.p.sz[axis] >> 1;
		lo.p.ct[axis] = n.p.ct[axis] - lo.p.sz[axis];
		hi.p.ct[axis] = n.p.ct[axis] + hi.p.sz[axis];
		lo.cent = n.cent - newax;
		hi.cent = n.cent + newax;
		it.stack[it.sp++] = hi;
		it.stack[it.sp++] = lo;
	}
	return false;
}

/* nextssamp() + srcray() for one partition: direction and solid angle of a
 * sample, or false to skip it. */
static __device__ bool ox9SourceSample(Ox9Tracer &T, int sn, const Ox9Part &part, int np,
	const float3 &rorg, float3 &dir, float &dom)
{
	const Ox9Source &srcp = params.sources[sn];
	float vpos[3];
	if (params.dstrsrc > OX9_FTINY) {	/* jitter sample */
		for (int i = 0; i < 3; i++)
			vpos[i] = T.rng.uniform();
		if (srcp.sflags & OX9_SFLAT)
			vpos[OX9_SW] = 0.5f;
		for (int i = 0; i < 3; i++)
			vpos[i] = params.dstrsrc * (1.0f - 2.0f * vpos[i]) * (float)part.sz[i] * (1.0f / OX9_MAXSPART);
	} else
		vpos[0] = vpos[1] = vpos[2] = 0.0f;
	for (int i = 0; i < 3; i++)
		vpos[i] += part.ct[i] * (1.0f / OX9_MAXSPART);
					/* avoid circular aiming failures */
	if ((srcp.sflags & OX9_SCIR) && ((np > 1) | (params.dstrsrc > 0.7f))) {
		float trim[3];
		if (srcp.sflags & (OX9_SFLAT | OX9_SDISTANT)) {
			const float d = 1.12837917f;
			trim[OX9_SU] = d * sqrtf(1.0f - 0.5f * vpos[OX9_SV] * vpos[OX9_SV]);
			trim[OX9_SV] = d * sqrtf(1.0f - 0.5f * vpos[OX9_SU] * vpos[OX9_SU]);
			trim[OX9_SW] = 0.0f;
		} else {
			trim[OX9_SW] = trim[OX9_SU] = vpos[OX9_SU] * vpos[OX9_SU];
			float d = vpos[OX9_SV] * vpos[OX9_SV];
			if (d > trim[OX9_SW]) trim[OX9_SW] = d;
			trim[OX9_SU] += d;
			d = vpos[OX9_SW] * vpos[OX9_SW];
			if (d > trim[OX9_SW]) trim[OX9_SW] = d;
			trim[OX9_SU] += d;
			if (trim[OX9_SU] > OX9_FTINY * OX9_FTINY) {
				d = 1.0f / 0.7236f;
				trim[OX9_SW] = trim[OX9_SV] = trim[OX9_SU] = d * sqrtf(trim[OX9_SW] / trim[OX9_SU]);
			} else
				trim[OX9_SW] = trim[OX9_SV] = trim[OX9_SU] = 0.0f;
		}
		for (int i = 0; i < 3; i++)
			vpos[i] *= trim[i];
	}
					/* compute direction */
	dir = srcp.sloc + srcp.ss[OX9_SU] * vpos[OX9_SU] + srcp.ss[OX9_SV] * vpos[OX9_SV] + srcp.ss[OX9_SW] * vpos[OX9_SW];
	if (!(srcp.sflags & OX9_SDISTANT))
		dir = dir - rorg;
	float d = normalizeLen(dir);
	if (d == 0.0f)
		return false;	/* at source */
					/* compute sample size */
	if (srcp.sflags & OX9_SFLAT) {
		dom = -dot(srcp.ss[OX9_SW], dir);
		dom *= part.sz[OX9_SU] * part.sz[OX9_SV] * (1.0f / OX9_MAXSPART / OX9_MAXSPART);
	} else if (srcp.sflags & OX9_SCYL) {
		const float3 dv = srcp.ss[OX9_SU];
		float c = dot(dir, dv);
		c *= c / dot(dv, dv);
		dom = sqrtf(1.0f - c);
		dom *= part.sz[OX9_SU] * (1.0f / OX9_MAXSPART);
	} else {
		dom = part.sz[OX9_SU] * part.sz[OX9_SV] * (float)part.sz[OX9_SW] *
			(1.0f / OX9_MAXSPART / OX9_MAXSPART / OX9_MAXSPART);
	}
	if (srcp.sflags & OX9_SDISTANT) {
		dom *= srcp.ss2;
		d = OX9_FHUGE;
	} else {
		if (dom <= 1e-4f)
			return false;	/* behind source? */
		dom *= srcp.ss2 / (d * d);
	}
					/* srcray() checks */
	if (srcp.sflags & OX9_SDISTANT) {
		if ((srcp.sflags & OX9_SSPOT) && srcp.has_spot &&
				ox9SpotOut(rorg, dir, srcp.spot_aim, srcp.spot_siz, srcp.spot_flen))
			return false;
		return true;
	}
	if ((srcp.sflags & OX9_SPROX) && d > srcp.prox)
		return false;
	if ((srcp.sflags & OX9_SSPOT) && srcp.has_spot) {
		if (ox9SpotOut(rorg, dir, srcp.spot_aim, srcp.spot_siz, srcp.spot_flen))
			return false;
		dom *= d * d;
		d += srcp.spot_flen;
		dom /= d * d;
	}
	return true;
}

/* direct(): queue a shadow ray for every source sample with a nonzero coefficient. */
static __device__ void ox9Direct(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9NormDat &nd)
{
	for (int sn = 0; sn < params.source_count; sn++) {
		const Ox9Source &src = params.sources[sn];
						/* srcskip() */
		if (src.sflags & OX9_SSKIP)
			continue;
		if ((src.sflags & (OX9_SPROX | OX9_SDISTANT)) == OX9_SPROX) {
			const float3 dv = s.rop - src.sloc;
			const float lim = src.prox + src.srad;
			if (dot(dv, dv) > lim * lim)
				continue;
		}
		Ox9PartIter it;
		Ox9Part part;
		ox9PartBegin(it, sn, r, s.rop);
		int np = 0;		/* leaf count (si->np) */
		while (ox9PartNext(it, s.rop, part))
			np++;
		ox9PartRewind(it);
		while (ox9PartNext(it, s.rop, part)) {
			float3 ldir;
			float dom;
			if (!ox9SourceSample(T, sn, part, np, s.rop, ldir, dom))
				continue;
			const float3 coef = ox9DirNorm(nd, r.dir, ldir, dom);
			if (intens(coef) <= 0.0f)
				continue;
			Ox9Ray sr;
			sr.org = s.rop;
			sr.dir = ldir;
			sr.coef = r.coef * coef;
			sr.weight = r.weight;
			sr.rmax = 0.0f;
			sr.dist = r.dist + s.rot;
			sr.crtype = r.crtype | OX9_SHADOW;
			sr.rlvl = r.rlvl + 1;
			sr.rsrc = sn;
			sr.lengthen = 0;
			sr.adepth = r.adepth;
			sr.kind = OX9_RAY;
			sr.sbase = sr.dist;
			/* Trace the shadow ray now. Shadow rays only continue through
			 * transmitting surfaces and mirrors, one ray at a time, so this
			 * uses at most one more stack entry however many sources there are. */
			const int base = T.sp;
			ox9Push(T, sr);
			ox9RunShadow(T, base);
		}
	}
}

/* Any vector perpendicular to unit vector n (getperpendicular()). */
static __device__ float3 ox9Perpendicular(const float3 &n)
{
	const float3 a = fabsf(n.x) < 0.6f ? f3(1.0f, 0.0f, 0.0f) : fabsf(n.y) < 0.6f ? f3(0.0f, 1.0f, 0.0f) : f3(0.0f, 0.0f, 1.0f);
	float3 u = cross(n, a);
	normalizeLen(u);
	return u;
}

/* getperpendicular(v, n, 1): a randomly oriented unit vector perpendicular to n. */
static __device__ float3 ox9PerpendicularRandom(Ox9Tracer &T, const float3 &n)
{
	float v1[3], nv[3] = { n.x, n.y, n.z };
	int ord[3];
	v1[0] = 0.5f - T.rng.uniform();
	v1[1] = 0.5f - T.rng.uniform();
	v1[2] = 0.5f - T.rng.uniform();
	switch ((int)(T.rng.uniform() * 6.0f)) {
	case 0: ord[0] = 0; ord[1] = 1; ord[2] = 2; break;
	case 1: ord[0] = 0; ord[1] = 2; ord[2] = 1; break;
	case 2: ord[0] = 1; ord[1] = 0; ord[2] = 2; break;
	case 3: ord[0] = 1; ord[1] = 2; ord[2] = 0; break;
	case 4: ord[0] = 2; ord[1] = 0; ord[2] = 1; break;
	default: ord[0] = 2; ord[1] = 1; ord[2] = 0; break;
	}
	int i;
	for (i = 3; i--; )
		if ((-0.6f < nv[ord[i]]) & (nv[ord[i]] < 0.6f))
			break;
	if (i < 0)
		return ox9Perpendicular(n);	/* cannot happen for a unit vector */
	v1[ord[i]] = 1.0f;
	float3 u = cross(f3(v1[0], v1[1], v1[2]), n);
	normalizeLen(u);
	return u;
}

static __forceinline__ __device__ float bright(float3 c)
{
	return 0.265074126f * c.x + 0.670114631f * c.y + 0.064811243f * c.z;
}

/* multambient() with -aa 0: add the ambient value times acol, from a sampled
 * hemisphere (doambient() without storage) or from -av (dumbamb). The
 * hemisphere is pushed as one stack entry; ox9AmbientSample() spawns its rays. */
static __device__ void ox9Ambient(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, float3 acol, float3 normal)
{
	if ((params.ambdiv > 0) & (r.adepth < params.ambounce) &&
			!(s.obj >= 0 && (params.objects[s.obj].flags & OX9_OF_AMBEXCL)) &&
			bright(acol) > OX9_FTINY) {
		float wt = r.weight;	/* samp_hemi(): number of divisions */
		const float d = 0.8f * intens(acol) * r.weight / ((float)params.ambdiv * params.minweight);
		if (wt > d)
			wt = d;		/* avoid ray termination */
		int n = (int)(sqrtf((float)params.ambdiv * wt) + 0.5f);
		if (n < 1)
			n = 1;
		const float3 acoef = acol * (1.0f / (float)(n * n));
		Ox9Ray h;
		h.kind = OX9_HEMI;
		h.org = s.rop;
		h.dir = normal;
		h.ux = ox9PerpendicularRandom(T, normal);
		h.coef = r.coef * acoef;
		h.weight = r.weight * fminf(intens(acoef), 1.0f);	/* rayorigin() weight of each sample */
		h.rmax = 0.0f;
		h.dist = r.dist + s.rot;
		h.crtype = r.crtype;
		h.rlvl = r.rlvl;
		h.rsrc = -1;
		h.lengthen = 0;
		h.adepth = r.adepth + 1;
		h.sbase = r.sbase;
		h.ns = n;
		h.idx = 0;
		h.nok = 0;
		ox9Push(T, h);
		return;
	}
	T.value += r.coef * acol * params.ambval;	/* dumbamb */
}

/* SDsquare2disk(): concentric map from the unit square to the unit disk. */
static __device__ void ox9Square2Disk(float &x, float &y, float seedx, float seedy)
{
	const float a = 2.0f * seedx - 1.0f, b = 2.0f * seedy - 1.0f;
	float phi, r;
	if (a > -b) {
		if (a > b) {
			r = a;
			phi = (OX9_PI / 4.0f) * (b / a);
		} else {
			r = b;
			phi = (OX9_PI / 4.0f) * (2.0f - (a / b));
		}
	} else if (a < b) {
		r = -a;
		phi = (OX9_PI / 4.0f) * (4.0f + (b / a));
	} else {
		r = -b;
		phi = b != 0.0f ? (OX9_PI / 4.0f) * (6.0f - (a / b)) : 0.0f;
	}
	r *= 0.9999999f;
	x = r * cosf(phi);
	y = r * sinf(phi);
}

/* ambsample() for the next division of hemisphere h (popped from the stack).
 * Radiance's sample-collision test and super-sampling (-as) are not done. */
static __device__ void ox9AmbientSample(Ox9Tracer &T, const Ox9Ray &h)
{
	const int i = h.idx / h.ns, j = h.idx - i * h.ns;
	Ox9Surf s;
	s.rop = h.org;
	s.ron = h.dir;
	s.rod = 1.0f;
	s.rot = 0.0f;
	s.obj = -1;
	s.flat = 0;
	const float3 one = f3(1.0f);
	Ox9Ray c;
	const bool ok = ox9Spawn(T, h, s, OX9_AMBIENT, &one, c);
	Ox9Ray next = h;
	next.idx++;
	next.nok += ok;
	if (next.idx < h.ns * h.ns)
		ox9Push(T, next);	/* below the sample, so it waits for the sample's tree */
	else if (!next.nok)		/* utter failure: dumbamb */
		T.value += h.coef * (float)(h.ns * h.ns) * params.ambval;
	if (!ok)
		return;
	float x, y;
	const float sx = T.rng.uniform(), sy = T.rng.uniform();
	ox9Square2Disk(x, y, (j + sy) / h.ns, (i + sx) / h.ns);
	const float zd = sqrtf(fmaxf(1.0f - x * x - y * y, 0.0f));
	const float3 uy = cross(h.dir, h.ux);
	c.dir = h.ux * x + uy * y + h.dir * zd;
	normalizeLen(c.dir);
	ox9Push(T, c);
}

/* gaussamp(): sample rough specular reflection and transmission. */
static __device__ void ox9GaussSamp(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9NormDat &np)
{
	if ((np.specfl & (OX9_SP_REFL | OX9_SP_RBLT)) != OX9_SP_REFL &&
			(np.specfl & (OX9_SP_TRAN | OX9_SP_TBLT)) != OX9_SP_TRAN)
		return;
	const float3 u = ox9Perpendicular(np.pnorm);
	const float3 v = cross(np.pnorm, u);
	Ox9Ray sr;
						/* reflection */
	if ((np.specfl & (OX9_SP_REFL | OX9_SP_RBLT)) == OX9_SP_REFL &&
			ox9Spawn(T, r, s, OX9_SPECULAR, &np.scolor, sr)) {
		int nstarget = 1;
		if (params.specjitter > 1.5f) {	/* multiple samples? */
			nstarget = (int)(params.specjitter * r.weight + 0.5f);
			if (sr.weight <= params.minweight * nstarget)
				nstarget = (int)(sr.weight / params.minweight);
			if (nstarget > OX9_MAXSAMP)
				nstarget = OX9_MAXSAMP;
			if (nstarget > 1) {
				const float d = 1.0f / nstarget;
				sr.coef = sr.coef * d;
				sr.weight *= d;
			} else
				nstarget = 1;
		}
		float3 dirs[OX9_MAXSAMP];
		float wts[OX9_MAXSAMP];
		const int maxiter = 10 * nstarget;
		int nstaken = 0, ntrials = 0;
		for (; nstaken < nstarget && ntrials < maxiter; ntrials++) {
			const float rv0 = T.rng.uniform();
			float rv1 = T.rng.uniform();
			float d = 2.0f * OX9_PI * rv0;
			const float cosp = cosf(d), sinp = sinf(d);
			if ((0.0f <= params.specjitter) & (params.specjitter < 1.0f))
				rv1 = 1.0f - params.specjitter * rv1;
			d = rv1 <= OX9_FTINY ? 1.0f : sqrtf(np.alpha2 * -logf(rv1));
			const float3 h = np.pnorm + (u * cosp + v * sinp) * d;
			d = -2.0f * dot(h, r.dir) / (1.0f + d * d);
			float3 dir = r.dir + h * d;
			if ((d = dot(dir, s.ron)) <= OX9_FTINY)
				continue;	/* sample rejection test */
			normalizeLen(dir);
			dirs[nstaken] = dir;
			wts[nstaken] = nstarget > 1 ? 2.0f / (1.0f + s.rod / d) : 1.0f;	/* W-G-M-D adjustment */
			nstaken++;
		}
		const float scale = nstarget > 1 ? (float)nstarget / ntrials : 1.0f;
		for (int i = 0; i < nstaken; i++) {
			Ox9Ray c = sr;
			c.dir = dirs[i];
			c.coef = sr.coef * (wts[i] * scale);
			ox9Push(T, c);
		}
	}
						/* transmission */
	const float3 tcoef = np.mcolor * np.tspec;
	if ((np.specfl & (OX9_SP_TRAN | OX9_SP_TBLT)) == OX9_SP_TRAN &&
			ox9Spawn(T, r, s, OX9_SPECULAR, &tcoef, sr)) {
		int nstarget = 1;
		if (params.specjitter > 1.5f) {
			nstarget = (int)(params.specjitter * r.weight + 0.5f);
			if (sr.weight <= params.minweight * nstarget)
				nstarget = (int)(sr.weight / params.minweight);
			if (nstarget > OX9_MAXSAMP)
				nstarget = OX9_MAXSAMP;
			if (nstarget > 1) {
				const float d = 1.0f / nstarget;
				sr.coef = sr.coef * d;
				sr.weight *= d;
			} else
				nstarget = 1;
		}
		const int maxiter = 10 * nstarget;
		for (int nstaken = 0, ntrials = 0; nstaken < nstarget && ntrials < maxiter; ntrials++) {
			const float rv0 = T.rng.uniform();
			float rv1 = T.rng.uniform();
			float d = 2.0f * OX9_PI * rv0;
			const float cosp = cosf(d), sinp = sinf(d);
			if ((0.0f <= params.specjitter) & (params.specjitter < 1.0f))
				rv1 = 1.0f - params.specjitter * rv1;
			d = rv1 <= OX9_FTINY ? 1.0f : sqrtf(np.alpha2 * -logf(rv1));
			float3 dir = np.prdir + (u * cosp + v * sinp) * d;
			if (dot(dir, s.ron) >= -OX9_FTINY)
				continue;
			normalizeLen(dir);
			Ox9Ray c = sr;
			c.dir = dir;
			ox9Push(T, c);
			nstaken++;
		}
	}
}

/* The part of m_normal() shared with shadow rays: material data and the
 * specular transmitted ray. Returns false when shading is complete. */
static __device__ bool ox9NormalBegin(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9NormDat &nd)
{
	const bool shadow = r.crtype & OX9_SHADOW;
	if (shadow && m.type != OX9_MAT_TRANS)
		return false;	/* easy shadow test */
	if (s.rod < 0.0f) {	/* back side */
		if (!params.backvis) {
			ox9RayTrans(T, r, s);
			return false;
		}
		ox9Flip(s);
	}
	nd.type = m.type;
	nd.mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * ox9Function(m.func, r.dir);
	nd.specfl = 0;
	nd.alpha2 = m.arg[4] * m.arg[4];
	if (nd.alpha2 <= OX9_FTINY)
		nd.specfl |= OX9_SP_PURE;
	nd.pnorm = s.ron;
	nd.pdot = s.rod;
	if (s.flat)
		nd.specfl |= OX9_SP_FLAT;
	if (nd.pdot < 0.001f)
		nd.pdot = 0.001f;
	nd.rspec = m.arg[3];
	nd.fest = 0.0f;
	if ((nd.specfl & OX9_SP_PURE) && nd.rspec >= OX9_FRESTHRESH) {
		nd.fest = OX9_FRESNE(nd.pdot);
		nd.rspec += nd.fest * (1.0f - nd.rspec);
	}
	if (m.type == OX9_MAT_TRANS) {
		nd.trans = m.arg[5] * (1.0f - nd.rspec);
		nd.tspec = nd.trans * m.arg[6];
		nd.tdiff = nd.trans - nd.tspec;
		if (nd.tspec > OX9_FTINY) {
			nd.specfl |= OX9_SP_TRAN;
			if (!(nd.specfl & OX9_SP_PURE) && params.specthresh >= nd.tspec - OX9_FTINY)
				nd.specfl |= OX9_SP_TBLT;
			nd.prdir = r.dir;
		}
	} else
		nd.tdiff = nd.tspec = nd.trans = 0.0f;
	nd.rdiff = 1.0f - nd.trans - nd.rspec;
						/* transmitted ray */
	if ((nd.specfl & (OX9_SP_TRAN | OX9_SP_PURE | OX9_SP_TBLT)) == (OX9_SP_TRAN | OX9_SP_PURE)) {
		const float3 rc = nd.mcolor * nd.tspec;
		Ox9Ray c;
		if (ox9Spawn(T, r, s, OX9_TRANS, &rc, c)) {
			c.dir = nd.prdir;
			c.lengthen = r.lengthen && nd.tspec >= 1.0f - OX9_FTINY;
			ox9Push(T, c);
		}
	}
	return !shadow;
}

/* m_normal(): plastic, metal and trans. */
static __device__ void ox9ShadeNormal(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	Ox9NormDat nd;
	if (!ox9NormalBegin(T, r, s, m, nd))
		return;
						/* specular reflection */
	if (nd.rspec > OX9_FTINY) {
		nd.specfl |= OX9_SP_REFL;
		if (m.type != OX9_MAT_METAL)
			nd.scolor = f3(nd.rspec);
		else if (nd.fest > OX9_FTINY) {
			const float d = m.arg[3] * (1.0f - nd.fest);
			nd.scolor = f3(nd.fest) + nd.mcolor * d;
		} else
			nd.scolor = nd.mcolor * nd.rspec;
		if (!(nd.specfl & OX9_SP_PURE) && params.specthresh >= nd.rspec - OX9_FTINY)
			nd.specfl |= OX9_SP_RBLT;
		nd.vrefl = r.dir + nd.pnorm * (2.0f * nd.pdot);
		normalizeLen(nd.vrefl);
	} else
		nd.scolor = f3(0.0f);
	if ((nd.specfl & (OX9_SP_REFL | OX9_SP_PURE | OX9_SP_RBLT)) == (OX9_SP_REFL | OX9_SP_PURE)) {
		Ox9Ray c;
		if (ox9Spawn(T, r, s, OX9_REFLECTED, &nd.scolor, c)) {
			c.dir = nd.vrefl;
			ox9Push(T, c);
		}
	}
	if ((nd.specfl & OX9_SP_PURE) && nd.rdiff <= OX9_FTINY && nd.tdiff <= OX9_FTINY)
		return;	/* 100% pure specular */
	if (!(nd.specfl & OX9_SP_PURE))
		ox9GaussSamp(T, r, s, nd);
	if (nd.rdiff > OX9_FTINY) {		/* ambient from this side */
		float3 ctmp = nd.mcolor * nd.rdiff;
		if (nd.specfl & OX9_SP_RBLT)
			ctmp += nd.scolor;
		ox9Ambient(T, r, s, ctmp, s.ron);
	}
	if (nd.tdiff > OX9_FTINY)		/* ambient from other side */
		ox9Ambient(T, r, s, nd.mcolor * ((nd.specfl & OX9_SP_TBLT) ? nd.trans : nd.tdiff), -s.ron);
	ox9Direct(T, r, s, nd);
}

/* m_glass(): thin glass. arg[3] holds the refractive index. */
static __device__ void ox9ShadeGlass(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	const bool shadow = r.crtype & OX9_SHADOW;
	const float rindex = m.arg[3];
	if (!params.backvis && s.rod <= 0.0f) {
		ox9RayTrans(T, r, s);
		return;
	}
	float mc[3] = { m.arg[0], m.arg[1], m.arg[2] };
	const bool hastrans = fmaxf(mc[0], fmaxf(mc[1], mc[2])) > 1e-15f;
	if (hastrans) {
		for (int i = 0; i < 3; i++)
			if (mc[i] < 1e-15f)
				mc[i] = 1e-15f;
	} else if (shadow)
		return;
	const float3 pcol = ox9Function(m.func, r.dir);
	if (s.rod < 0.0f)
		ox9Flip(s);
	const float3 pnorm = s.ron;
	const float pdot = s.rod;
	const float cos2 = sqrtf((1.0f - 1.0f / (rindex * rindex)) + pdot * pdot / (rindex * rindex));
	if (hastrans)
		for (int i = 0; i < 3; i++)
			mc[i] = powf(mc[i], 1.0f / cos2);
	float r1e = (pdot - rindex * cos2) / (pdot + rindex * cos2);
	r1e *= r1e;
	float r1m = (1.0f / pdot - rindex / cos2) / (1.0f / pdot + rindex / cos2);
	r1m *= r1m;
	if (hastrans) {
		float t[3];
		for (int i = 0; i < 3; i++) {
			const float d = mc[i];
			t[i] = 0.5f * (1.0f - r1e) * (1.0f - r1e) * d / (1.0f - r1e * r1e * d * d);
			t[i] += 0.5f * (1.0f - r1m) * (1.0f - r1m) * d / (1.0f - r1m * r1m * d * d);
		}
		const float3 trans = f3(t[0], t[1], t[2]) * pcol;
		Ox9Ray c;
		if (ox9Spawn(T, r, s, OX9_TRANS, &trans, c)) {
			c.dir = r.dir;
			c.lengthen = r.lengthen;
			ox9Push(T, c);
		}
	}
	if (shadow)
		return;
	float rf[3];
	for (int i = 0; i < 3; i++) {
		const float d = mc[i] * mc[i];
		rf[i] = 0.5f * r1e * (1.0f + (1.0f - 2.0f * r1e) * d) / (1.0f - r1e * r1e * d);
		rf[i] += 0.5f * r1m * (1.0f + (1.0f - 2.0f * r1m) * d) / (1.0f - r1m * r1m * d);
	}
	const float3 refl = f3(rf[0], rf[1], rf[2]);
	Ox9Ray c;
	if (ox9Spawn(T, r, s, OX9_REFLECTED, &refl, c)) {
		c.dir = r.dir + pnorm * (2.0f * pdot);
		normalizeLen(c.dir);
		ox9Push(T, c);
	}
}

/* m_mirror(): mirror, including relays to virtual sources. */
/* Returns the alternate material to shade with instead, or -1 when done. */
static __device__ int ox9ShadeMirror(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	const Ox9Source *src = r.rsrc >= 0 ? &params.sources[r.rsrc] : NULL;
	const bool aimed_here = src && src->obj == s.obj;
	if (m.alt != -1 && !aimed_here && !((r.crtype & (OX9_AMBIENT | OX9_SPECULAR)) && s.rod > 0.0f)) {
		if (m.alt >= 0)
			return m.alt;
		ox9RayTrans(T, r, s);	/* void */
		return -1;
	}
	if (src && !aimed_here)
		return -1;	/* bad source ray */
	if (s.rod < 0.0f) {	/* back is black */
		if (!params.backvis)
			ox9RayTrans(T, r, s);
		return -1;
	}
	const float3 mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * ox9Function(m.func, r.dir);
	Ox9Ray c;
	const bool ok = ox9Spawn(T, r, s, OX9_REFLECTED, &mcolor, c);
	if (src) {
		if (!ok)	/* only an expired weight stops a shadow ray */
			return -1;
		c.rsrc = src->next;	/* source we're aiming for next */
	} else if (!ok)
		return -1;
	c.dir = r.dir + s.ron * (2.0f * s.rod);
	normalizeLen(c.dir);
	ox9Push(T, c);
	return -1;
}

/* rayshade() for one material, with the -i irradiance hack (raytirrad()). */
template <bool SHADOW>
static __device__ void ox9Shade(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, int material)
{
	/* OptiX forbids recursion, so alternate materials (illum, mirror) loop here
	 * and shadow rays get their own instantiation that never calls direct(). */
	for (int depth = 0; depth < 4; depth++) {
		if (material < 0) {	/* no material */
			ox9RayTrans(T, r, s);
			return;
		}
		const Ox9Material *m = &params.materials[material];
		const bool islight = m->type == OX9_MAT_LIGHT || m->type == OX9_MAT_ILLUM ||
			m->type == OX9_MAT_GLOW || m->type == OX9_MAT_SPOT;
		if (params.do_irrad && !(r.crtype & ~(OX9_PRIMARY | OX9_TRANS))) {
			if (m->flags & OX9_MF_TRANSP) {
				ox9RayTrans(T, r, s);
				return;
			}
			if (!islight)
				m = &params.materials[params.lamb];
		}
		if (m->flags & OX9_MF_UNHANDLED)
			return;	/* the host warned about it */
		switch (m->type) {
		case OX9_MAT_PLASTIC:
		case OX9_MAT_METAL:
		case OX9_MAT_TRANS:
			if constexpr (SHADOW) {
				Ox9NormDat nd;
				ox9NormalBegin(T, r, s, *m, nd);
			} else
				ox9ShadeNormal(T, r, s, *m);
			return;
		case OX9_MAT_GLASS:
			ox9ShadeGlass(T, r, s, *m);
			return;
		case OX9_MAT_MIRROR:
			material = ox9ShadeMirror(T, r, s, *m);
			break;
		case OX9_MAT_LIGHT:
		case OX9_MAT_ILLUM:
		case OX9_MAT_GLOW:
		case OX9_MAT_SPOT:
			material = ox9ShadeLight(T, r, s, *m);
			break;
		default:
			return;
		}
		if (material < 0)
			return;
	}
}

/* ---- rcontrib: bin expressions and contributions ---- */

/* What a bin expression can ask about the ray (func.c chanvalue(), world coordinates). */
struct Ox9CalcRay {
	float3 dir, ron, rop;
	float t, rod, ts;
	bool distant;
};

static __device__ float ox9Chan(const Ox9CalcRay &c, int n)
{
	switch (n) {
	case 1: return c.dir.x;
	case 2: return c.dir.y;
	case 3: return c.dir.z;
	case 4: return c.ron.x;
	case 5: return c.ron.y;
	case 6: return c.ron.z;
	case 7: return c.distant ? 0.0f : c.rop.x;
	case 8: return c.distant ? 0.0f : c.rop.y;
	case 9: return c.distant ? 0.0f : c.rop.z;
	case 10: return c.t;
	case 11: return fminf(fmaxf(c.rod, -1.0f), 1.0f);
	case 12: return 1.0f;						/* scale */
	case 16: case 20: case 24: return 1.0f;		/* i, j, k unit vectors */
	case 25: return c.ts;
	default: return 0.0f;						/* origin, other axis components, (u,v) */
	}
}

static __device__ float ox9Lib(int id, const float *a, int n)
{
	switch (id) {
	case OX9_LIB_SQRT: return sqrtf(a[0]);
	case OX9_LIB_SIN: return sinf(a[0]);
	case OX9_LIB_COS: return cosf(a[0]);
	case OX9_LIB_TAN: return tanf(a[0]);
	case OX9_LIB_ASIN: return asinf(a[0]);
	case OX9_LIB_ACOS: return acosf(a[0]);
	case OX9_LIB_ATAN: return atanf(a[0]);
	case OX9_LIB_ATAN2: return atan2f(a[0], a[1]);
	case OX9_LIB_EXP: return expf(a[0]);
	case OX9_LIB_LOG: return logf(a[0]);
	case OX9_LIB_LOG10: return log10f(a[0]);
	case OX9_LIB_FLOOR: return floorf(a[0]);
	case OX9_LIB_CEIL: return ceilf(a[0]);
	case OX9_LIB_RAND: {	/* calfunc.c l_rand(), in double as there */
		double x = a[0];
		x *= 1.0 / (1.0 + x * x) + 2.71828182845904;
		x += .785398163397447 - floor(x);
		x = 1e5 / x;
		return (float)(x - floor(x));
	}
	case OX9_LIB_ERF: return erff(a[0]);
	case OX9_LIB_ERFC: return erfcf(a[0]);
	case OX9_LIB_MIN: case OX9_LIB_MAX: {
		float v = a[0];
		for (int i = 1; i < n; i++)
			v = id == OX9_LIB_MIN ? fminf(v, a[i]) : fmaxf(v, a[i]);
		return v;
	}
	default: return 0.0f;
	}
}

/* Run a compiled bin expression (ox9_calc.c). Returns -1 (no bin) if it
 * nests too deeply. */
static __device__ float ox9CalcRun(int pc, const Ox9CalcRay &c)
{
	enum { NSTACK = 192, NFRAME = 160, NARGS = 256 };	/* reinhart.cal recurses once per row: 7*MF+1 */
	struct Frame { int ret, argbase, nargs, slot; };
	float st[NSTACK];
	Frame fr[NFRAME];
	float args[NARGS];
	float vcache[OX9_CALC_VARS];
	unsigned long long vset = 0ull;
	int sp = 0, fp = 0, ap = 0;
	const Ox9Op *code = params.contrib_code;

	for (unsigned int steps = 0; steps < 1000000u; steps++) {
		const Ox9Op op = code[pc++];
		if (sp >= NSTACK - 1)
			break;
		switch (op.op) {
		case OX9_OP_END:
			return sp ? st[sp - 1] : -1.0f;
		case OX9_OP_NUM:
			st[sp++] = op.f;
			break;
		case OX9_OP_CHAN:
			st[sp++] = ox9Chan(c, op.a);
			break;
		case OX9_OP_ARG:
			st[sp++] = fp && op.a <= fr[fp - 1].nargs ? args[fr[fp - 1].argbase + op.a - 1] : 0.0f;
			break;
		case OX9_OP_NEG:
			st[sp - 1] = -st[sp - 1];
			break;
		case OX9_OP_ADD: sp--; st[sp - 1] += st[sp]; break;
		case OX9_OP_SUB: sp--; st[sp - 1] -= st[sp]; break;
		case OX9_OP_MUL: sp--; st[sp - 1] *= st[sp]; break;
		case OX9_OP_DIV:
			sp--;
			st[sp - 1] = st[sp] == 0.0f ? 0.0f : st[sp - 1] / st[sp];
			break;
		case OX9_OP_POW: {
			sp--;
			const float v = powf(st[sp - 1], st[sp]);
			st[sp - 1] = isfinite(v) ? v : 0.0f;
			break;
		}
		case OX9_OP_LIB: {
			const float v = ox9Lib(op.b, &st[sp - op.a], op.a);
			sp -= op.a;
			st[sp++] = isfinite(v) ? v : 0.0f;	/* domain and range errors give 0 */
			break;
		}
		case OX9_OP_JMP:
			pc = op.a;
			break;
		case OX9_OP_JLE0:
			if (!(st[--sp] > 0.0f))
				pc = op.a;
			break;
		case OX9_OP_SELECT: {
			const float v = st[--sp];
			const int n = (int)(v + 0.5f), narg = op.a;
			const int end = code[pc + narg - 1].a;
			if (v < -0.5f || n >= narg) {
				st[sp++] = 0.0f;
				pc = end;
			} else if (n == 0) {
				st[sp++] = (float)(narg - 1);
				pc = end;
			} else
				pc = code[pc + n - 1].a;
			break;
		}
		case OX9_OP_VAR:
			if ((vset >> op.a) & 1ull)
				st[sp++] = vcache[op.a];
			else {
				if (fp >= NFRAME)
					goto overflow;
				fr[fp++] = { pc, ap, 0, op.a };
				pc = op.b;
			}
			break;
		case OX9_OP_CALL:
			if (fp >= NFRAME || ap + op.a > NARGS)
				goto overflow;
			for (int i = 0; i < op.a; i++)
				args[ap + i] = st[sp - op.a + i];
			sp -= op.a;
			fr[fp++] = { pc, ap, op.a, -1 };
			ap += op.a;
			pc = op.b;
			break;
		case OX9_OP_RET: {
			const Frame f = fr[--fp];
			if (f.slot >= 0) {
				vcache[f.slot] = st[sp - 1];
				vset |= 1ull << f.slot;
			}
			ap = f.argbase;
			pc = f.ret;
			break;
		}
		case OX9_OP_UNDEF:
			ox9RecordException(OX9_EXC_UNDEF);
			return -1.0f;
		default:
			return -1.0f;
		}
	}
overflow:
	ox9RecordException(OX9_EXC_CALC);
	return -1.0f;
}

/* Tracked modifier (cmod) of the surface or distant source a ray reached, as
 * trace_contrib() in rcontrib.c selects it; -1 if none. */
static __device__ int ox9TrackedHit(const Ox9Ray &r, const Ox9Surf &s, int sn)
{
	int cm;
	if (s.obj >= 0)
		cm = params.objects[s.obj].cmod;
	else if (sn >= 0)
		cm = params.sources[sn].cmod;
	else
		return -1;
	if (cm >= 0 && r.rsrc >= 0) {		/* shadow ray not on its source? */
		const Ox9Source &src = params.sources[r.rsrc];
		if (s.obj >= 0 ? src.obj != s.obj : src.robj != params.sources[sn].robj)
			return -1;
	}
	return cm;
}

/* Output bin for modifier cm, or -1 if the expression rejects the ray. */
static __device__ int ox9ContribBin(int cm, const Ox9Ray &r, const Ox9Surf &s)
{
	const Ox9Modifier &m = params.contrib_mods[cm];
	float b = 0.0f;
	if (m.entry >= 0) {
		Ox9CalcRay c;
		c.dir = r.dir;
		c.ron = s.ron;
		c.rop = s.rop;
		c.t = r.dist + s.rot;
		c.rod = s.rod;
		c.ts = (r.crtype & OX9_SHADOW) ? r.dist - r.sbase + s.rot : s.rot;
		c.distant = s.rot >= OX9_FHUGE * 0.99f;
		b = ox9CalcRun(m.entry, c);
	}
	if (!(b > -0.5f))
		return -1;	/* silently ignore negatives */
	const int bn = (int)(b + 0.5f);
	if (bn >= m.nbins) {
		atomicAdd(params.bad_bins, 1u);
		return -1;
	}
	return m.start_bin + bn;
}

static __forceinline__ __device__ void ox9AddContrib(const Ox9Tracer &T, int bin, float3 v)
{
	float3 &out = params.contrib[(size_t)T.index * params.contrib_bins + bin];
	out.x += v.x;
	out.y += v.y;
	out.z += v.z;
}

/* ---- Evaluating a ray tree ---- */

/* Trace one pending ray and shade what it finds. */
template <bool SHADOW>
static __device__ void ox9Evaluate(Ox9Tracer &T, const Ox9Ray &r)
{
	Ox9Surf s;
	int material, sn = -1;
	if (!SHADOW && r.kind == OX9_IRRAD) {	/* rayirrad(): pretend we hit a Lambertian surface */
		s.rot = 1e-5f;
		s.rop = r.org + r.dir * s.rot;
		s.ron = -r.dir;
		s.rod = 1.0f;
		s.obj = -1;
		s.flat = 0;
		T.length = s.rot;
		material = params.lamb;
	} else {
		Ox9Hit hit;
		const bool limited = r.rmax > OX9_FTINY;
		if (ox9TraceClosest(r.org, r.dir, limited ? r.rmax : OX9_RAY_END, hit)) {
			s.rot = hit.t;
			s.rop = r.org + r.dir * hit.t;
			s.ron = hit.n;
			s.rod = -dot(r.dir, hit.n);
			s.obj = hit.obj;
			const Ox9Object &o = params.objects[hit.obj];
			s.flat = o.otype == OX9_OBJ_FACE || o.otype == OX9_OBJ_RING;
			if (r.lengthen)
				T.length += s.rot;
			material = o.material;
		} else {
			if (r.lengthen)
				T.length += OX9_FHUGE;
			if (limited)
				return;	/* hit the aft clipping plane */
			sn = ox9SourceHit(r);
			if (sn < 0)
				return;
			s.rot = OX9_FHUGE;
			s.rop = r.org + r.dir * OX9_FHUGE;
			s.ron = -r.dir;
			s.rod = 1.0f;
			s.obj = -1;
			s.flat = 0;
			material = params.sources[sn].material;
		}
	}
	/* rcontrib: trace_contrib() runs after the ray is evaluated. With -V the
	 * contribution is the value of the ray's whole tree, so a mark below the
	 * children collects it when they are done. */
	const int cm = params.contrib_bins && r.kind != OX9_IRRAD ? ox9TrackedHit(r, s, sn) : -1;
	int mark = -1;
	if (cm >= 0 && params.contrib_value && T.sp < OX9_STACK) {
		Ox9Ray m;
		m.kind = OX9_MARK;
		m.coef = T.value;
		m.ns = -1;
		mark = T.sp;
		ox9Push(T, m);
		T.value = f3(0.0f);
	}
	s.nocontrib = 0;
	ox9Shade<SHADOW>(T, r, s, material);	/* one call site: it is inlined */
	if (cm >= 0 && s.nocontrib) {
		if (mark >= 0)
			T.stack[mark].ns = -1;	/* nothing to add */
	} else if (cm >= 0) {
		const int bin = ox9ContribBin(cm, r, s);	/* after shading, which may flip the surface */
		if (mark >= 0)
			T.stack[mark].ns = bin;
		else if (bin >= 0)
			ox9AddContrib(T, bin, r.coef);
	}
}

/* Evaluate pending rays until the stack is back down to base entries. */
template <bool SHADOW>
static __device__ void ox9RunLoop(Ox9Tracer &T, int base)
{
	while (T.sp > base) {
		if (++T.traced > params.max_rays) {
			T.sp = base;
			T.overflow = true;
			return;
		}
		const Ox9Ray next = T.stack[--T.sp];
		if (next.kind == OX9_MARK) {	/* a tracked ray's tree is done (-V) */
			T.traced--;
			if (next.ns >= 0)
				ox9AddContrib(T, next.ns, T.value);
			T.value = next.coef + T.value;
			continue;
		}
		if constexpr (!SHADOW) {
			if (next.kind == OX9_HEMI) {
				ox9AmbientSample(T, next);
				continue;
			}
		}
		ox9Evaluate<SHADOW>(T, next);
	}
}

/* Shadow rays queued by direct(): never shaded with direct() themselves. */
static __device__ void ox9RunShadow(Ox9Tracer &T, int base)
{
	ox9RunLoop<true>(T, base);
}

/* Value of a primary ray (rtrace), or of the irradiance at its origin for -I. */
static __device__ void ox9TraceTree(Ox9Tracer &T, float3 org, float3 dir, float rmax, bool irrad)
{
	T.sp = 0;
	T.value = f3(0.0f);
	T.length = 0.0f;
	T.traced = 0u;
	T.overflow = false;

	Ox9Ray r;
	r.org = org;
	r.dir = dir;
	r.coef = f3(1.0f);
	r.weight = 1.0f;
	r.rmax = rmax;
	r.dist = 0.0f;
	r.crtype = OX9_PRIMARY;
	r.rlvl = 0;
	r.rsrc = -1;
	r.lengthen = 1;
	r.adepth = 0;
	r.kind = OX9_RAY;
	r.sbase = 0.0f;

	if (irrad) {
		r.kind = OX9_IRRAD;
		r.lengthen = 0;
	}
	ox9Push(T, r);

	ox9RunLoop<false>(T, 0);
	if (T.overflow)
		ox9RecordException(T.traced > params.max_rays ? OX9_EXC_RAYS : OX9_EXC_STACK);
}
