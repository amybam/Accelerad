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
#define OX9_LOOKUP	4	/* irradiance cache lookup: org is the point, dir the normal, coef the
					 * ambient coefficient (ray coef times acol), dist includes the hit */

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
	bool missed;		/* collect: a lookup found no record */
};

/* ---- Tracing ---- */

static __forceinline__ __device__ bool ox9TraceClosest(const float3 &org, const float3 &dir, float tmax, Ox9Hit &hit)
{
	hit.obj = -1;
	hit.t = tmax;
	if (!params.top)
		return false;
	const float tmin = ox9RayStart(org);
	if (!(tmax > tmin) | !(fabsf(dir.x) + fabsf(dir.y) + fabsf(dir.z) > 0.0f))
		return false;	/* empty interval or no direction: OptiX needs neither */
	unsigned int p0, p1;
	ox9PackPointer(&hit, p0, p1);
	optixTrace(params.top, org, dir, tmin, tmax, 0.0f, OptixVisibilityMask(255),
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
	if (params.amb_collect)
		return;		/* only finding where records are missing */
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
static __device__ float3 ox9PerpendicularRandom(Ox9Rng &rng, const float3 &n)
{
	float v1[3], nv[3] = { n.x, n.y, n.z };
	int ord[3];
	v1[0] = 0.5f - rng.uniform();
	v1[1] = 0.5f - rng.uniform();
	v1[2] = 0.5f - rng.uniform();
	switch ((int)(rng.uniform() * 6.0f)) {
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

/* ---- Irradiance cache lookups (ambient.c sumambient(), plugaleak()) ---- */

#define OX9_AVGREFL	0.5f	/* assumed average reflectance (ambient.h) */
#define OX9_AMB_LEAKS	16	/* records with leak directions one lookup can check */

/* A lookup: the query goes to the record intersection program, which adds
 * up the records that cover the point (or defers those that need a light
 * leak test, which traces a ray). */
struct Ox9AmbLookup {
	float3 pos, nrm;
	float rweight, maxangle;
	int level;
	float wsum;
	float3 sum;
	int nleak;
	int leak[OX9_AMB_LEAKS];
	float leakw[OX9_AMB_LEAKS];
	float3 leakv[OX9_AMB_LEAKS];
};

/* Radiance quadratic(): real roots in ascending order; returns their number. */
static __device__ int ox9Quadratic(double *r, double a, double b, double c)
{
	const double tiny = 1e-6;
	int first;
	if (a < -tiny)
		first = 1;
	else if (a > tiny)
		first = 0;
	else if (fabs(b) > tiny) {
		r[0] = -c / b;
		return 1;
	} else
		return 0;
	b *= 0.5;
	double disc = b * b - a * c;
	if (disc < -tiny * tiny)
		return 0;
	if (disc <= tiny * tiny) {
		r[0] = -b / a;
		return 1;
	}
	disc = sqrt(disc);
	r[first] = (-b - disc) / a;
	r[1 - first] = (-b + disc) / a;
	return 2;
}

/* Body of the record intersection program: sumambient() for one record. */
static __device__ void ox9AmbIntersect()
{
	const unsigned int idx = optixGetPrimitiveIndex();
	const Ox9AmbRecord &av = params.amb_records[idx];
	Ox9AmbLookup &q = *ox9GetPrd<Ox9AmbLookup>();
					/* ambient level test */
	if ((av.lvl < 0) | (av.lvl > q.level) || ((av.lvl == q.level) & (av.weight < 0.9f * q.rweight)))
		return;
					/* direction test using unperturbed normal */
	float d = dot(av.ndir, q.nrm);
	if (d <= 0.0f)
		return;
	const float delta_r2 = 2.0f - 2.0f * d;
	if (delta_r2 >= q.maxangle * q.maxangle)
		return;
					/* modified ray behind test */
	const float3 ck0 = q.pos - av.pos;
	d = dot(ck0, av.ndir);
	if (d < -params.minarad * params.ambacc - 0.001f)
		return;
	d /= av.rad[0];
	float delta_t2 = d * d;
	const float aa2 = params.ambacc * params.ambacc;
	if (delta_t2 >= aa2)
		return;
					/* elliptical radii test based on Hessian */
	const float3 vdir = cross(av.ndir, av.udir);
	const float u = dot(ck0, av.udir), v = dot(ck0, vdir);
	d = u / av.rad[0];
	delta_t2 += d * d;
	d = v / av.rad[1];
	delta_t2 += d * d;
	if (delta_t2 >= aa2)
		return;
					/* extambient(): extrapolate value */
	float e = 1.0f + dot(ck0, av.udir * av.gpos[0] + vdir * av.gpos[1]);
	e += dot(cross(av.ndir, q.nrm), av.udir * av.gdir[0] + vdir * av.gdir[1]);
	if (!(e > 0.05f))
		return;
					/* final weight (hat function) */
	const float w = (1.0f - sqrtf(delta_r2) / q.maxangle) * (1.0f - sqrtf(delta_t2) / params.ambacc);
	const float3 c = av.val * (e * w);
	if (av.corral) {		/* potential light leak: test after the trace */
		float ang = atan2f(v, u);
		if (ang < 0.0f)
			ang += 2.0f * OX9_PI;
		const int bit = min((int)(ang * (16.0f / OX9_PI)), 31);
		if ((av.corral >> bit) & 1u) {
			if (q.nleak < OX9_AMB_LEAKS) {
				q.leak[q.nleak] = (int)idx;
				q.leakw[q.nleak] = w;
				q.leakv[q.nleak] = c;
				q.nleak++;
			}
			return;		/* too many to check: treat as a leak */
		}
	}
	q.sum += c;
	q.wsum += w;
}

/* plugaleak(): is there an occluder between the point and the record? */
static __device__ bool ox9AmbLeak(const Ox9AmbRecord &av, const float3 &pos, const float3 &nrm)
{
	const double cost70sq = 0.1169778;	/* cos(70deg)^2 */
	const float3 vdif = av.pos - pos;
	const double normdot = dot(av.ndir, nrm), ndotd = dot(vdif, nrm), nadotd = dot(vdif, av.ndir);
	double t[2];
	if (ox9Quadratic(t, normdot * normdot - cost70sq, 2.0 * (normdot * ndotd - nadotd * cost70sq),
			ndotd * ndotd - (double)dot(vdif, vdif) * cost70sq) != 2)
		return true;		/* should rarely happen */
	if (t[1] <= 1e-6)
		return false;		/* should fail behind test */
	float3 dir = vdif + av.ndir * (float)t[1];	/* further dist. > plane */
	float rmax = normalizeLen(dir);
	float3 org = pos;
	for (int k = 0; k < 8 && rmax > OX9_FTINY; k++) {	/* short ray test */
		Ox9Hit hit;
		if (!ox9TraceClosest(org, dir, rmax, hit))
			return false;
		const int m = params.objects[hit.obj].material;
		if (m >= 0 && !(params.materials[m].flags & OX9_MF_TRANSP))
			return true;	/* plug light leak */
		org = org + dir * hit.t;	/* skip invisible surface */
		rmax -= hit.t;
	}
	return false;			/* seems we're OK */
}

/* sumambient() over all records: returns the weight sum and the weighted value sum. */
static __device__ float ox9AmbLookupValue(const float3 &pos, const float3 &nrm, float rweight, int level, float3 &val)
{
	val = f3(0.0f);
	if (!params.amb_top)
		return 0.0f;
	Ox9AmbLookup q;
	q.pos = pos;
	q.nrm = nrm;
	q.rweight = rweight;
	q.level = level;
	q.maxangle = 10.0f * OX9_PI / 180.0f + params.ambacc;	/* 10 degrees plus ambacc radians */
	if (rweight < 0.6f)
		q.maxangle = (q.maxangle - 0.5f * OX9_PI) * powf(rweight, 0.13f) + 0.5f * OX9_PI;
	q.wsum = 0.0f;
	q.sum = f3(0.0f);
	q.nleak = 0;
	unsigned int p0, p1;
	ox9PackPointer(&q, p0, p1);
	/* a short ray from the point finds every record whose bounds hold it */
	optixTrace(params.amb_top, pos, nrm, 0.0f, 1e-6f, 0.0f, OptixVisibilityMask(255),
		OPTIX_RAY_FLAG_DISABLE_ANYHIT, OX9_SBT_AMBIENT, 1, OX9_RAY_RADIANCE, p0, p1);
	for (int k = 0; k < q.nleak; k++)
		if (!ox9AmbLeak(params.amb_records[q.leak[k]], pos, nrm)) {
			q.sum += q.leakv[k];
			q.wsum += q.leakw[k];
		}
	val = q.sum;
	return q.wsum;
}

/* Collect: ask for a record here, one per grid cell and normal direction. */
static __device__ void ox9AmbRequest(const Ox9Ray &r, const float3 &pos, const float3 &nrm)
{
	const double h = params.amb_cell;
	const long long ix = (long long)floor(pos.x / h), iy = (long long)floor(pos.y / h), iz = (long long)floor(pos.z / h);
	const float ax = fabsf(nrm.x), ay = fabsf(nrm.y), az = fabsf(nrm.z);
	const int nb = ax >= ay && ax >= az ? (nrm.x < 0.0f) : ay >= az ? 2 + (nrm.y < 0.0f) : 4 + (nrm.z < 0.0f);
	unsigned long long key = (unsigned long long)ix * 0x9E3779B97F4A7C15ull ^ (unsigned long long)iy * 0xC2B2AE3D27D4EB4Full ^
		(unsigned long long)iz * 0x165667B19E3779F9ull ^ (unsigned long long)nb * 0x27D4EB2F165667C5ull;
	key ^= key >> 31;	/* splitmix64 finalizer */
	key *= 0xBF58476D1CE4E5B9ull;
	key ^= key >> 27;
	key *= 0x94D049BB133111EBull;
	key ^= key >> 31;
	if (!key)
		key = 1ull;
	unsigned int slot = (unsigned int)(key ^ (key >> 32)) & params.amb_key_mask;
	for (int k = 0; k < 64; k++) {
		const unsigned long long old = atomicCAS(&params.amb_keys[slot], 0ull, key);
		if (old == 0ull) {
			const unsigned int i = atomicAdd(params.amb_request_count, 1u);
			if (i < params.amb_request_max) {
				Ox9AmbRequest &q = params.amb_requests[i];
				q.pos = pos;
				q.nrm = nrm;
				q.weight = r.weight;
				q.rlvl = r.rlvl;
				q.crtype = r.crtype;
				q.level = r.adepth;
			}
			return;
		}
		if (old == key)
			return;
		slot = (slot + 1u) & params.amb_key_mask;
	}
}

/* Divisions per axis of a record's hemisphere and its weight (makeambient(), samp_hemi()). */
static __device__ int ox9AmbDivisions(float rweight, int level, float &wt)
{
	wt = 1.0f;
	for (int i = level; i-- > 0; )
		wt *= OX9_AVGREFL;
	if (rweight < 0.1f * wt)	/* heuristic override */
		wt = 1.25f * rweight;
	int n = (int)(sqrtf((float)params.ambdiv * wt) + 0.5f);
	if (n < 6)
		n = 6;			/* minimum number of samples with -aa > 0 */
	return min(n, params.amb_ns > 0 ? params.amb_ns : OX9_AMB_NS_MAX);
}

/* Would rayorigin() spawn an ambient sample ray from r? */
static __forceinline__ __device__ bool ox9AmbSpawnable(const Ox9Ray &r)
{
	if (params.maxdepth > 0)
		return (r.weight * OX9_AVGREFL >= params.minweight) & (r.rlvl + 1 <= params.maxdepth);
	return !((params.maxdepth < 0) & (r.rlvl + 1 > -params.maxdepth));
}

/* Push a hemisphere of n*n samples; ox9AmbientSample() spawns them. */
static __device__ void ox9PushHemi(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, float3 normal, float3 coef, int n, float weight)
{
	Ox9Ray h;
	h.kind = OX9_HEMI;
	h.org = s.rop;
	h.dir = normal;
	h.ux = ox9PerpendicularRandom(T.rng, normal);
	h.coef = coef;
	h.weight = weight;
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
}

/* multambient() with -aa > 0 for lookup entry e (popped from the stack):
 * interpolate cached values. Where no record covers the point, a collect
 * launch asks for one; otherwise (rare once the cache is filled) the
 * hemisphere is sampled without storing a record. Lookups trace rays, so
 * they run from the loop in ox9RunLoop(), not from the shading code: every
 * optixTrace() must stay on one inlined path. */
static __device__ void ox9AmbientCached(Ox9Tracer &T, const Ox9Ray &e)
{
	float3 v;
	const float wsum = ox9AmbLookupValue(e.org, e.dir, e.weight, e.adepth, v);
	if (wsum > OX9_FTINY) {
		T.value += e.coef * (v * (1.0f / wsum));
		return;
	}
	if (!ox9AmbSpawnable(e)) {	/* hemisphere sampling would fail: dumbamb */
		T.value += e.coef * params.ambval;
		return;
	}
	if (params.amb_collect) {
		T.missed = true;
		ox9AmbRequest(e, e.org, e.dir);
		return;
	}
	if (params.amb_misses)
		atomicAdd(params.amb_misses, 1u);
	float wt;
	const int n = ox9AmbDivisions(e.weight, e.adepth, wt);
	Ox9Surf s;
	s.rop = e.org;
	s.ron = e.dir;
	s.rod = 1.0f;
	s.rot = 0.0f;		/* already in e.dist */
	s.obj = -1;
	s.flat = 0;
	ox9PushHemi(T, e, s, e.dir, e.coef * (1.0f / (float)(n * n)), n, e.weight * OX9_AVGREFL);
}

/* multambient(): add the ambient value times acol, from the irradiance
 * cache (-aa > 0), from a sampled hemisphere (doambient() without storage,
 * -aa 0) or from -av (dumbamb). A hemisphere is pushed as one stack entry;
 * ox9AmbientSample() spawns its rays. */
static __device__ void ox9Ambient(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, float3 acol, float3 normal)
{
	if ((params.ambdiv > 0) & (r.adepth < params.ambounce) &&
			!(s.obj >= 0 && (params.objects[s.obj].flags & OX9_OF_AMBEXCL)) &&
			bright(acol) > OX9_FTINY) {
		if (params.ambacc > OX9_FTINY) {	/* look up the cache later, from the loop */
			Ox9Ray e = r;
			e.kind = OX9_LOOKUP;
			e.org = s.rop;
			e.dir = normal;
			e.coef = r.coef * acol;
			e.dist = r.dist + s.rot;
			ox9Push(T, e);
			return;
		}
		float wt = r.weight;	/* samp_hemi(): number of divisions */
		const float d = 0.8f * intens(acol) * r.weight / ((float)params.ambdiv * params.minweight);
		if (wt > d)
			wt = d;		/* avoid ray termination */
		int n = (int)(sqrtf((float)params.ambdiv * wt) + 0.5f);
		if (n < 1)
			n = 1;
		const float3 acoef = acol * (1.0f / (float)(n * n));
		ox9PushHemi(T, r, s, normal, r.coef * acoef, n, r.weight * fminf(intens(acoef), 1.0f));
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

/* ambsample() for the next division of hemisphere h, a copy of stack[at].
 * Radiance's sample-collision test and super-sampling (-as) are not done. */
static __device__ void ox9AmbientSample(Ox9Tracer &T, const Ox9Ray &h, int at)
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
	/* The hemisphere stays at stack[at], below the sample, so it waits for
	 * the sample's tree; only its counters change (a pop and push would copy
	 * the whole entry through local memory for every sample). */
	if (h.idx + 1 < h.ns * h.ns) {
		T.stack[at].idx = h.idx + 1;
		T.stack[at].nok = h.nok + ok;
		T.sp = at + 1;
	} else {
		T.sp = at;		/* done */
		if (!(h.nok + ok))	/* utter failure: dumbamb */
			T.value += h.coef * (float)(h.ns * h.ns) * params.ambval;
	}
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
		if constexpr (!SHADOW) {
			if (T.stack[T.sp - 1].kind == OX9_HEMI) {	/* next sample; the entry stays */
				const Ox9Ray h = T.stack[T.sp - 1];
				ox9AmbientSample(T, h, T.sp - 1);
				continue;
			}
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
			if (next.kind == OX9_LOOKUP) {
				T.traced--;		/* not a ray of Radiance's */
				ox9AmbientCached(T, next);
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

/* Evaluate the tree of a root ray. */
static __device__ void ox9TraceRoot(Ox9Tracer &T, const Ox9Ray &root)
{
	T.sp = 0;
	T.value = f3(0.0f);
	T.length = 0.0f;
	T.traced = 0u;
	T.overflow = false;
	T.missed = false;
	ox9Push(T, root);
	ox9RunLoop<false>(T, 0);
	if (T.overflow)
		ox9RecordException(T.traced > params.max_rays ? OX9_EXC_RAYS : OX9_EXC_STACK);
}

/* A primary ray (rtrace), or the irradiance at its origin for -I. */
static __device__ Ox9Ray ox9PrimaryRay(float3 org, float3 dir, float rmax, bool irrad)
{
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
	return r;
}

/* ---- Making records (ambcomp.c) ---- */

/* Tangent axis of record rec's hemisphere: the same in the sample and reduce launches. */
static __device__ float3 ox9AmbAxis(unsigned int rec, const float3 &nrm)
{
	Ox9Rng g;
	g.init(rec, params.seed ^ 0x2545F491u);
	return ox9PerpendicularRandom(g, nrm);
}

/* ambsample(): sample k (row i = k / ns, column j) of record rec's
 * hemisphere. Returns false for launch indices past the record's samples. */
static __device__ bool ox9AmbSampleRay(Ox9Tracer &T, unsigned int rec, unsigned int k, Ox9Ray &c, bool &ok)
{
	const Ox9AmbRequest &q = params.amb_todo[rec];
	float wt;
	const int ns = ox9AmbDivisions(q.weight, q.level, wt);
	if (k >= (unsigned int)(ns * ns))
		return false;
	const int i = (int)k / ns, j = (int)k - i * ns;
	Ox9Ray p;
	p.coef = f3(1.0f);
	p.weight = q.weight;
	p.rmax = 0.0f;
	p.dist = 0.0f;
	p.crtype = q.crtype;
	p.rlvl = q.rlvl;
	p.rsrc = -1;
	p.adepth = q.level + 1;	/* rdepth++ before makeambient() */
	p.sbase = 0.0f;
	Ox9Surf s;
	s.rop = q.pos;
	s.ron = q.nrm;
	s.rod = 1.0f;
	s.rot = 0.0f;
	s.obj = -1;
	s.flat = 0;
	const float3 rc = f3(OX9_AVGREFL);
	ok = ox9Spawn(T, p, s, OX9_AMBIENT, &rc, c);
	if (!ok)
		return true;
	c.coef = c.coef * (1.0f / OX9_AVGREFL);	/* the record keeps the incident value */
	c.lengthen = 1;		/* T.length is the sample distance */
	const float3 ux = ox9AmbAxis(rec, q.nrm), uy = cross(q.nrm, ux);
	float x, y;
	const float sx = T.rng.uniform(), sy = T.rng.uniform();
	ox9Square2Disk(x, y, (j + sy) / ns, (i + sx) / ns);
	const float zd = sqrtf(fmaxf(1.0f - x * x - y * y, 0.0f));
	c.dir = ux * x + uy * y + q.nrm * zd;
	normalizeLen(c.dir);
	return true;
}

#define OX9_PI_D	3.14159265358979323846

struct Ox9D3 { double x, y, z; };
static __forceinline__ __device__ Ox9D3 dv(float3 a) { return { a.x, a.y, a.z }; }
static __forceinline__ __device__ Ox9D3 dsub(Ox9D3 a, Ox9D3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static __forceinline__ __device__ double ddot3(Ox9D3 a, Ox9D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __forceinline__ __device__ Ox9D3 dcross(Ox9D3 a, Ox9D3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
static __forceinline__ __device__ double dget(const Ox9D3 &a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }

/* Hessian and gradient of one edge (comp_fftri(), comp_hessian(), comp_gradient()). */
struct Ox9Edge { double h[3][3]; double g[3]; };

static __device__ void ox9AmbEdge(Ox9Edge &E, const Ox9AmbSample &s0, const Ox9AmbSample &s1, Ox9D3 rop, Ox9D3 nrm, bool hess, bool grad)
{
	const Ox9D3 r_i = dsub(dv(s0.p), rop), r_i1 = dsub(dv(s1.p), rop), e_i = dsub(dv(s1.p), dv(s0.p));
	const Ox9D3 rcp = dcross(r_i, r_i1);
	const double cc = ddot3(rcp, rcp), dot_e = ddot3(e_i, e_i);
	if (!(cc > 1e-300) | !(dot_e > 1e-300)) {	/* coincident samples */
		for (int i = 0; i < 3; i++) {
			E.g[i] = 0.0;
			E.h[i][0] = E.h[i][1] = E.h[i][2] = 0.0;
		}
		return;
	}
	const double rdot_cp = 1.0 / cc;
	const double dot_er = ddot3(e_i, r_i);
	const double rdot_r = 1.0 / ddot3(r_i, r_i), rdot_r1 = 1.0 / ddot3(r_i1, r_i1);
	const double I1 = acos(fmin(fmax(ddot3(r_i, r_i1) * sqrt(rdot_r * rdot_r1), -1.0), 1.0)) * sqrt(rdot_cp);
	const double I2 = (ddot3(e_i, r_i1) * rdot_r1 - dot_er * rdot_r + dot_e * I1) * 0.5 * rdot_cp;
	const double J2 = (0.5 * (rdot_r - rdot_r1) - dot_er * I2) / dot_e;
	const Ox9D3 rI2_eJ2 = { I2 * r_i.x + J2 * e_i.x, I2 * r_i.y + J2 * e_i.y, I2 * r_i.z + J2 * e_i.z };
	const Ox9D3 ncp = dcross(nrm, e_i);
	if (grad) {
		const double f1 = 2.0 * ddot3(nrm, rcp);
		for (int i = 0; i < 3; i++)
			E.g[i] = (0.5 / OX9_PI_D) * (I1 * dget(ncp, i) + f1 * dget(rI2_eJ2, i));
	}
	if (hess) {
		const double d1 = rdot_r, d2 = rdot_r1, d3 = 1.0 / dot_e, d4 = dot_er;
		const double I3 = (ddot3(e_i, r_i1) * d2 * d2 - d4 * d1 * d1 + 3.0 / d3 * I2) / (4.0 * cc);
		const double J3 = 0.25 * d3 * (d1 * d1 - d2 * d2) - d4 * d3 * I3;
		const double K3 = d3 * (I2 - I3 / d1 - 2.0 * d4 * J3);
		double n1 = ddot3(nrm, rcp);
		const double c2 = -n1 * I2;
		n1 *= 2.0;
		for (int i = 0; i < 3; i++)
			for (int j = i; j < 3; j++) {	/* compose_matrix() terms */
				const double m1 = dget(ncp, i) * dget(rI2_eJ2, j) + dget(ncp, j) * dget(rI2_eJ2, i);
				const double m2 = 2.0 * dget(r_i, i) * dget(r_i, j);
				const double m3 = 2.0 * dget(e_i, i) * dget(e_i, j);
				const double m4 = dget(r_i, i) * dget(e_i, j) + dget(r_i, j) * dget(e_i, i);
				double v = m1 + n1 * (I3 * m2 + K3 * m3 + 2.0 * J3 * m4);
				v += c2 * (i == j);
				E.h[i][j] = E.h[j][i] = v * (-1.0 / OX9_PI_D);
			}
	}
}

/* Add s0*a + s1*b + s2*c, times v, to the Hessian and gradient sums. */
static __forceinline__ __device__ void ox9AmbAddTri(double hess[3][3], double grad[3], const Ox9Edge &a, double sa,
	const Ox9Edge &b, double sb, const Ox9Edge &c, double sc, double v)
{
	for (int i = 0; i < 3; i++) {
		grad[i] += v * (sa * a.g[i] + sb * b.g[i] + sc * c.g[i]);
		for (int j = 0; j < 3; j++)
			hess[i][j] += v * (sa * a.h[i][j] + sb * b.h[i][j] + sc * c.h[i][j]);
	}
}

/* eigenvectors(): anisotropic radii and their directions from the Hessian. */
static __device__ void ox9AmbEigen(Ox9D3 uv[2], double ra[2], double hessian[3][3])
{
	double hess2[2][2], evalue[2], slope1, xmag1;
	Ox9D3 a, b;
	a.x = hessian[0][0] * uv[0].x + hessian[0][1] * uv[0].y + hessian[0][2] * uv[0].z;
	a.y = hessian[1][0] * uv[0].x + hessian[1][1] * uv[0].y + hessian[1][2] * uv[0].z;
	a.z = hessian[2][0] * uv[0].x + hessian[2][1] * uv[0].y + hessian[2][2] * uv[0].z;
	b.x = hessian[0][0] * uv[1].x + hessian[0][1] * uv[1].y + hessian[0][2] * uv[1].z;
	b.y = hessian[1][0] * uv[1].x + hessian[1][1] * uv[1].y + hessian[1][2] * uv[1].z;
	b.z = hessian[2][0] * uv[1].x + hessian[2][1] * uv[1].y + hessian[2][2] * uv[1].z;
	hess2[0][0] = ddot3(uv[0], a);
	hess2[0][1] = ddot3(uv[0], b);
	hess2[1][0] = ddot3(uv[1], a);
	hess2[1][1] = ddot3(uv[1], b);
	int i = ox9Quadratic(evalue, 1.0, -hess2[0][0] - hess2[1][1], hess2[0][0] * hess2[1][1] - hess2[0][1] * hess2[1][0]);
	if (i == 1)
		evalue[1] = evalue[0];
	const double tiny2 = 1e-12;
	if (!i || ((evalue[0] = fabs(evalue[0])) <= tiny2) | ((evalue[1] = fabs(evalue[1])) <= tiny2)) {
		ra[0] = ra[1] = params.maxarad;
		return;
	}
	if (evalue[0] > evalue[1]) {
		ra[0] = sqrt(sqrt(4.0 / evalue[0]));
		ra[1] = sqrt(sqrt(4.0 / evalue[1]));
		slope1 = evalue[1];
	} else {
		ra[0] = sqrt(sqrt(4.0 / evalue[1]));
		ra[1] = sqrt(sqrt(4.0 / evalue[0]));
		slope1 = evalue[0];
	}
	if (fabs(hess2[0][1]) <= 1e-6)
		return;			/* uv OK as is */
	slope1 = (slope1 - hess2[0][0]) / hess2[0][1];
	xmag1 = sqrt(1.0 / (1.0 + slope1 * slope1));
	b = { xmag1 * uv[0].x + slope1 * xmag1 * uv[1].x, xmag1 * uv[0].y + slope1 * xmag1 * uv[1].y, xmag1 * uv[0].z + slope1 * xmag1 * uv[1].z };
	a = { slope1 * xmag1 * uv[0].x - xmag1 * uv[1].x, slope1 * xmag1 * uv[0].y - xmag1 * uv[1].y, slope1 * xmag1 * uv[0].z - xmag1 * uv[1].z };
	uv[0] = a;
	uv[1] = b;
}

/* ambcorral(): potential light leak directions. */
static __device__ unsigned int ox9AmbCorral(const Ox9AmbSample *sa, int ns, Ox9D3 rop, const Ox9D3 uv[2], double r0, double r1)
{
	const double max_d = 1.0 / (params.minarad * params.ambacc + 0.001);
	const double ang_res = 0.5 * OX9_PI_D / ns;
	const double ang_step = ang_res / ((int)(16 / OX9_PI_D * ang_res) + 1.01);
	double avg_d = 0.0;
	unsigned int flgs = 0u;
	if (ns < 8)
		return 0u;
	for (int i = ns * 3 / 4; i-- > ns >> 2; )	/* check distances overhead */
		for (int j = ns * 3 / 4; j-- > ns >> 2; )
			avg_d += sa[i * ns + j].d;
	avg_d *= 4.0 / (ns * ns);
	if (avg_d * r0 >= 1.0)		/* ceiling too low for corral? */
		return 0u;
	if (avg_d >= max_d)			/* insurance */
		return 0u;
	for (int i = 0; i < ns; i++)	/* else circle around perimeter */
		for (int j = 0; j < ns; j += !i | (i == ns - 1) ? 1 : ns - 1) {
			const Ox9AmbSample &ap = sa[i * ns + j];
			if ((ap.d <= 1e-6f) | (ap.d >= max_d))
				continue;	/* too far or too near */
			const Ox9D3 vec = dsub(dv(ap.p), rop);
			const double u = ddot3(vec, uv[0]), v = ddot3(vec, uv[1]);
			if ((r0 * r0 * u * u + r1 * r1 * v * v) * ap.d * ap.d <= u * u + v * v)
				continue;	/* occluder outside ellipse */
			const double ang = (u == 0.0 && v == 0.0) ? 0.0 : atan2(v, u);
			for (double a1 = ang - ang_res; a1 <= ang + ang_res; a1 += ang_step)
				flgs |= 1u << ((int)(16 / OX9_PI_D * (a1 + 2. * OX9_PI_D * (a1 < 0))) & 31);
		}
	return flgs;
}

/* Row i of record rec's sample grid: the row's sample sums and, for
 * i < ns - 1, the Hessian and gradient of the triangles between rows i and
 * i + 1 (ambHessian()). Each pair of triangles in cell (i, j) is
 * A = (i,j) (i,j+1) (i+1,j), B = (i+1,j+1) (i+1,j) (i,j+1), with edges
 * oriented as in ambHessian(); a triangle's weight is the value of its
 * nearest vertex (back_ambval()). */
static __device__ void ox9AmbRowSums(unsigned int i, unsigned int rec)
{
	const Ox9AmbRequest &q = params.amb_todo[rec];
	float wt;
	const int ns = ox9AmbDivisions(q.weight, q.level, wt);
	Ox9AmbRow &row = params.amb_rows[(size_t)rec * params.amb_ns + i];
	const Ox9AmbSample *sa = params.amb_samples + (size_t)rec * params.amb_ns * params.amb_ns;
	double hb[3][3] = {}, h1[3][3] = {}, gb[3] = {}, g1[3] = {}, db[3] = {}, d1[3] = {}, acol[3] = {};
	int nok = 0;
	if ((int)i < ns) {
		const Ox9D3 rop = dv(q.pos), nrm = dv(q.nrm);
		for (int j = 0; j < ns; j++) {
			const Ox9AmbSample &a = sa[i * ns + j];
			if (!a.ok)
				continue;
			nok++;
			acol[0] += a.v.x;
			acol[1] += a.v.y;
			acol[2] += a.v.z;
			const Ox9D3 vd = dsub(dv(a.p), rop);
			const double nd = ddot3(nrm, vd);
			if (nd != 0.0) {	/* ambdirgrad() */
				const double b = (double)bright(a.v) / nd, u = 1.0 / nd;
				db[0] += vd.x * b; db[1] += vd.y * b; db[2] += vd.z * b;
				d1[0] += vd.x * u; d1[1] += vd.y * u; d1[2] += vd.z * u;
			}
		}
		if ((int)i < ns - 1) {
#define OX9_NEAR(a, b, c)	(sa[a].d <= sa[b].d ? (sa[a].d <= sa[c].d ? (a) : (c)) : (sa[b].d <= sa[c].d ? (b) : (c)))
			Ox9Edge col, rowa, dia, rowb, coln;
			ox9AmbEdge(col, sa[i * ns], sa[(i + 1) * ns], rop, nrm, true, true);
			for (int j = 0; j < ns - 1; j++) {
				const int n00 = i * ns + j, n01 = n00 + 1, n10 = n00 + ns, n11 = n10 + 1;
				ox9AmbEdge(rowa, sa[n00], sa[n01], rop, nrm, true, true);
				ox9AmbEdge(dia, sa[n01], sa[n10], rop, nrm, true, true);
				ox9AmbEdge(rowb, sa[n10], sa[n11], rop, nrm, true, true);
				ox9AmbEdge(coln, sa[n01], sa[n11], rop, nrm, true, true);
				const double ba = bright(sa[OX9_NEAR(n00, n01, n10)].v), bb = bright(sa[OX9_NEAR(n11, n10, n01)].v);
				ox9AmbAddTri(hb, gb, rowa, 1.0, dia, 1.0, col, -1.0, ba);
				ox9AmbAddTri(h1, g1, rowa, 1.0, dia, 1.0, col, -1.0, 1.0);
				ox9AmbAddTri(hb, gb, rowb, -1.0, dia, -1.0, coln, 1.0, bb);
				ox9AmbAddTri(h1, g1, rowb, -1.0, dia, -1.0, coln, 1.0, 1.0);
				col = coln;
			}
#undef OX9_NEAR
		}
	}
	for (int k = 0; k < 9; k++) {
		row.hb[k] = hb[k / 3][k % 3];
		row.h1[k] = h1[k / 3][k % 3];
	}
	for (int k = 0; k < 3; k++) {
		row.gb[k] = gb[k];
		row.g1[k] = g1[k];
		row.db[k] = db[k];
		row.d1[k] = d1[k];
		row.acol[k] = acol[k];
	}
	row.nok = nok;
}

/* makeambient() and doambient() after sampling: one record from its row
 * sums (ox9AmbRowSums()) and samples. */
static __device__ void ox9AmbReduce(unsigned int rec)
{
	const Ox9AmbRequest &q = params.amb_todo[rec];
	Ox9AmbRecord &out = params.amb_out[rec];
	OptixAabb &box = params.amb_aabbs[rec];
	float wt;
	const int ns = ox9AmbDivisions(q.weight, q.level, wt);
	const int nn = ns * ns;
	const Ox9AmbSample *sa = params.amb_samples + (size_t)rec * params.amb_ns * params.amb_ns;
	const Ox9AmbRow *rows = params.amb_rows + (size_t)rec * params.amb_ns;
	out.pos = q.pos;
	out.ndir = q.nrm;
	out.lvl = -1;
	out.corral = 0u;
	box.minX = box.maxX = q.pos.x;
	box.minY = box.maxY = q.pos.y;
	box.minZ = box.maxZ = q.pos.z;

	double acol[3] = { 0.0, 0.0, 0.0 }, bsum = 0.0;
	int nok = 0;
	for (int i = 0; i < ns; i++) {
		nok += rows[i].nok;
		acol[0] += rows[i].acol[0];
		acol[1] += rows[i].acol[1];
		acol[2] += rows[i].acol[2];
	}
	if (!nok)
		return;			/* utter failure */
	const float3 val = make_float3((float)(acol[0] / nn), (float)(acol[1] / nn), (float)(acol[2] / nn));
	bsum = bright(val);
	const Ox9D3 rop = dv(q.pos);
	Ox9D3 uv[2];
	const float3 ux = ox9AmbAxis(rec, q.nrm);
	uv[0] = dv(ux);
	uv[1] = dv(cross(q.nrm, ux));
	double ra[2] = { 0.0, 0.0 }, pg[2] = { 0.0, 0.0 }, dg[2] = { 0.0, 0.0 };
	bool usegrad = false;
	if (nok == nn) {
		/* relative brightness from here on (doambient()): Y = bright * d + K */
		double d, K;
		if (bsum * OX9_AVGREFL > 1e-6) {
			d = 0.99 / bsum;
			K = 0.01;
			usegrad = true;
		} else {
			d = 0.0;
			K = 1.0;
		}
		double hessian[3][3] = { { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 } };
		double gradient[3] = { 0.0, 0.0, 0.0 }, dsum[3] = { 0.0, 0.0, 0.0 };
		for (int i = 0; i < ns; i++) {
			const Ox9AmbRow &r = rows[i];
			for (int k = 0; k < 9; k++)
				hessian[k / 3][k % 3] += d * r.hb[k] + K * r.h1[k];
			for (int k = 0; k < 3; k++) {
				gradient[k] += d * r.gb[k] + K * r.g1[k];
				dsum[k] += d * r.db[k] + K * r.d1[k];
			}
		}
		ox9AmbEigen(uv, ra, hessian);
		if (usegrad) {
			pg[0] = gradient[0] * uv[0].x + gradient[1] * uv[0].y + gradient[2] * uv[0].z;
			pg[1] = gradient[0] * uv[1].x + gradient[1] * uv[1].y + gradient[2] * uv[1].z;
			dg[0] = -ddot3(uv[1], { dsum[0], dsum[1], dsum[2] }) / nn;	/* ambdirgrad() */
			dg[1] = ddot3(uv[0], { dsum[0], dsum[1], dsum[2] }) / nn;
		}
		/* scale/clamp radii */
		double d2;
		if (usegrad) {
			if (ra[0] * (d2 = fabs(pg[0])) > 1.0)
				ra[0] = 1.0 / d2;
			if (ra[1] * (d2 = fabs(pg[1])) > 1.0)
				ra[1] = 1.0 / d2;
			if (ra[0] > ra[1])
				ra[0] = ra[1];
		}
	}
	/* (a partial sample set gets the smallest radii and no gradients) */
	if (ra[0] < params.minarad) {
		ra[0] = params.minarad;
		if (ra[1] < params.minarad)
			ra[1] = params.minarad;
	}
	double d2 = 1.0 / sqrt((double)wt);
	ra[0] *= d2;
	if ((ra[1] *= d2) > 2.0 * ra[0])
		ra[1] = 2.0 * ra[0];
	if (ra[1] > params.maxarad) {
		ra[1] = params.maxarad;
		if (ra[0] > params.maxarad)
			ra[0] = params.maxarad;
	}
	if (usegrad) {
		out.corral = ox9AmbCorral(sa, ns, rop, uv, ra[0] * params.ambacc, ra[1] * params.ambacc);
		d2 = pg[0] * pg[0] * ra[0] * ra[0] + pg[1] * pg[1] * ra[1] * ra[1];
		if (d2 > 1.0) {		/* cap gradient if necessary */
			d2 = 1.0 / sqrt(d2);
			pg[0] *= d2;
			pg[1] *= d2;
		}
	}
	if (ra[0] <= 1e-6)
		return;			/* zero radius: no record */
	out.udir = make_float3((float)uv[0].x, (float)uv[0].y, (float)uv[0].z);
	normalizeLen(out.udir);
	out.val = val;
	out.rad[0] = (float)ra[0];
	out.rad[1] = (float)ra[1];
	out.gpos[0] = (float)pg[0];
	out.gpos[1] = (float)pg[1];
	out.gdir[0] = (float)dg[0];
	out.gdir[1] = (float)dg[1];
	out.weight = wt;
	out.lvl = q.level;
	const float ext = params.ambacc * out.rad[1] * 1.001f + 1e-6f;	/* covers every point the record can */
	box.minX = q.pos.x - ext; box.maxX = q.pos.x + ext;
	box.minY = q.pos.y - ext; box.maxY = q.pos.y + ext;
	box.minZ = q.pos.z - ext; box.maxZ = q.pos.z + ext;
}
