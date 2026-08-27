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
#define OX9_PI_D	3.14159265358979323846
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
#define OX9_MAT_PLASTIC2	17
#define OX9_MAT_METAL2		18
#define OX9_MAT_TRANS2		19
#define OX9_MAT_PFUNC		21
#define OX9_MAT_MFUNC		22
#define OX9_MAT_TFUNC		34
#define OX9_MAT_BRTDF		35
#define OX9_MAT_PDATA		38
#define OX9_MAT_MDATA		39
#define OX9_MAT_TDATA		40
#define OX9_MAT_BSDF		36
#define OX9_MAT_ABSDF		37
#define OX9_MAT_DIELECTRIC	16
#define OX9_MAT_INTERFACE	20
#define OX9_MAT_CLIP		42
#define OX9_MAT_MIST		32
#define OX9_MAT_ASHIKHMIN	52
#define OX9_MAT_DIRECT1		50
#define OX9_MAT_DIRECT2		51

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
	int rtype;		/* this ray's own type (srcRayInPmap()) */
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
	float3 cext;	/* extinction of the medium the ray travels in (-me, mist, dielectric, interface) */
	float3 albedo;	/* scattering albedo of that medium (-ma, mist) */
	float gecc;		/* its Heyney-Greenstein eccentricity (-mg, mist) */
	unsigned int mist;	/* bits of the mists with source lists the ray is in (r->slights) */
	unsigned int clip;	/* clipset: bits of the modifiers antimatter has clipped (Ox9Object.clip) */
	int mstate;		/* -or: OX9_M_NONE, or OX9_M_CHAIN for a ray whose mcol is the root's,
					 * or OX9_M_MIRROR in the subtree that makes it */
};

#define OX9_M_NONE		0
#define OX9_M_CHAIN		1
#define OX9_M_MIRROR	2

#define OX9_RAY		0
#define OX9_HEMI	1
#define OX9_IRRAD	2	/* root of -I: evaluated without tracing */
#define OX9_MARK	3	/* rcontrib -V: end of a tracked ray's tree; coef holds the saved root value */
#define OX9_SCATTER	5	/* srcscatter() of a ray in a scattering medium: org and dir are the
					 * ray's, rmax its length (stack entry made by ox9Participate()) */
#define OX9_LOOKUP	4	/* irradiance cache lookup: org is the point, dir the normal, coef the
					 * ambient coefficient (ray coef times acol), dist includes the hit */

/* Closest hit filled in by the hit programs. */
struct Ox9Hit {
	float t;
	int obj;		/* index into params.objects, -1 for a miss (the shading object, r->ro) */
	float3 n;		/* unit surface normal as Radiance orients it (world) */
	float3 pert;	/* normal perturbation (mesh vertex normals), world */
	float u, v;		/* local coordinates (meshes) */
	int inst;		/* placement (params.instances) */
};

/* The surface being shaded (the hit fields of Radiance's RAY). */
struct Ox9Surf {
	float3 rop;		/* hit point */
	float3 ron;		/* normal, flipped to face the ray when a material asks */
	float3 pert;	/* r->pert: added to ron for the shading normal (raynormal()) */
	float rod;		/* -DOT(rdir, ron) */
	float rot;		/* distance */
	float3 pcol;	/* r->pcol: product of the patterns applied */
	float u, v;		/* r->uv */
	int obj;		/* object index, -1 for a distant source */
	int inst;		/* placement, for the coordinates functions see (r->rox) */
	int flat;		/* isflat(ro->otype) */
	int nocontrib;	/* m_light() zeroed the ray's rcoef: rcontrib adds nothing */
};

/* Surface fields of an empty hit (sources, ambient hemispheres). */
static __forceinline__ __device__ void ox9SurfClear(Ox9Surf &s)
{
	s.pert = make_float3(0.0f, 0.0f, 0.0f);
	s.pcol = make_float3(1.0f, 1.0f, 1.0f);
	s.u = s.v = 0.0f;
	s.inst = 0;
	s.flat = 0;
	s.obj = -1;
}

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
	float3 mirror;		/* root mcol: the value of the root's mirror subtree */
	/* rtrace first-hit outputs (Ox9RayData.hit_*) */
	bool hit_done;
	float3 hit_p, hit_n, hit_pert;
	float hit_t, hit_rod, hit_u, hit_v;
	int hit_obj, hit_flips;
};

/* Add value v of ray r to the root value (and its mirrored part). */
static __forceinline__ __device__ void ox9AddValue(Ox9Tracer &T, int mstate, const float3 &v)
{
	T.value += v;
	if (mstate == OX9_M_MIRROR)
		T.mirror += v;
}

/* r->mcol bookkeeping: a child whose value is its parent's mcol (the mirror
 * ray of m_normal(), m_mirror(), m_glass(), m_dielectric(), m_brdf()), or
 * whose mcol is (raytrans(), completely transparent trans). */
static __forceinline__ __device__ int ox9MirrorChild(int parent) { return parent == OX9_M_NONE ? OX9_M_NONE : OX9_M_MIRROR; }
static __forceinline__ __device__ int ox9ChainChild(int parent) { return parent; }

/* ---- Tracing ---- */

/* root: a ray that does not leave a surface (rtrace and rcontrib input, a
 * camera ray), which hits anything beyond FTINY as on the CPU; rays that
 * leave a surface start a little way out to avoid hitting it again. */
static __forceinline__ __device__ bool ox9TraceClosest(const float3 &org, const float3 &dir, float tmax, Ox9Hit &hit,
	bool root = false)
{
	hit.obj = -1;
	hit.t = tmax;
	if (!params.top)
		return false;
	const float tmin = root ? OX9_FTINY : ox9RayStart(org);
	if (!(tmax > tmin) | !(fabsf(dir.x) + fabsf(dir.y) + fabsf(dir.z) > 0.0f))
		return false;	/* empty interval or no direction: OptiX needs neither */
	unsigned int p0, p1;
	ox9PackPointer(&hit, p0, p1);
	optixTrace(params.top, org, dir, tmin, tmax, 0.0f, OptixVisibilityMask(255),
		OPTIX_RAY_FLAG_DISABLE_ANYHIT, OX9_RAY_RADIANCE, OX9_RAY_TYPE_COUNT, OX9_RAY_RADIANCE, p0, p1);
	return hit.obj >= 0;
}

/* ---- Spawning rays (rayorigin) ---- */

/* rayorigin()'s estimate of the extinction over the parent's path. */
static __forceinline__ __device__ float ox9ExtinctEstimate(const float3 &cext, float rot)
{
	const float re = fminf(cext.x, fminf(cext.y, cext.z)) * rot;
	return re > 0.1f ? (re > 92.0f ? 0.0f : expf(-re)) : 1.0f;
}

/* rayparticipate() without scattering: extinction over distance rot. */
static __forceinline__ __device__ float3 ox9Extinction(const float3 &cext, float rot)
{
	if (fmaxf(cext.x, fmaxf(cext.y, cext.z)) <= 1.0f / OX9_FHUGE)
		return f3(1.0f);	/* no medium */
	float e[3] = { cext.x * rot, cext.y * rot, cext.z * rot };
	for (int i = 0; i < 3; i++)
		e[i] = e[i] <= OX9_FTINY ? 1.0f : e[i] > 92.0f ? 0.0f : expf(-e[i]);
	return f3(e[0], e[1], e[2]);
}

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
	c.rtype = rt;
	c.weight = p.weight * rw;
	c.dist = p.dist + s.rot;
	c.lengthen = 0;
	c.adepth = p.adepth;
	c.kind = OX9_RAY;
	c.sbase = p.sbase;
	c.cext = p.cext;
	c.albedo = p.albedo;
	c.gecc = p.gecc;
	c.mist = p.mist;
	c.clip = p.clip;
	c.mstate = p.mstate == OX9_M_MIRROR ? OX9_M_MIRROR : OX9_M_NONE;	/* RAYREFL rays get clipset, the others newcset: the same but after antimatter */
	c.weight *= ox9ExtinctEstimate(p.cext, s.rot);
	if (c.weight <= 0.0f)
		return false;
	if (params.pmap_on && (p.crtype & OX9_AMBIENT) && !(c.crtype & OX9_SHADOW) &&
			(params.pmap_caustic.photons || rt != OX9_TRANS))
		return false;	/* ambient in photon map */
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

/* rayparticipate() for ray r over distance rot: returns the extinction
 * (which the caller applies to r's coefficient). A non-shadow ray in a
 * scattering medium also gets the ambient in-scattering added here and, if
 * it is in a mist with sources, an OX9_SCATTER entry for srcscatter(). */
static __device__ __noinline__ float3 ox9Participate(Ox9Tracer &T, const Ox9Ray &r, float rot)
{
	if ((r.kind != OX9_RAY) | (fmaxf(r.cext.x, fmaxf(r.cext.y, r.cext.z)) <= 1.0f / OX9_FHUGE))
		return f3(1.0f);	/* no medium (rayirrad() has none either) */
	const bool shadow = (r.crtype & OX9_SHADOW) != 0;
	float3 e = r.cext * rot;
	if (shadow)		/* no scattering for sources */
		e = e * (f3(1.0f) - r.albedo);
	const float3 ce = f3(e.x <= OX9_FTINY ? 1.0f : e.x > 92.0f ? 0.0f : expf(-e.x),
		e.y <= OX9_FTINY ? 1.0f : e.y > 92.0f ? 0.0f : expf(-e.y),
		e.z <= OX9_FTINY ? 1.0f : e.z > 92.0f ? 0.0f : expf(-e.z));
	if (shadow | (fmaxf(r.albedo.x, fmaxf(r.albedo.y, r.albedo.z)) <= OX9_FTINY))
		return ce;
	ox9AddValue(T, r.mstate, r.coef * r.albedo * params.mist_amb * (f3(1.0f) - ce));	/* ambient in-scattering */
	if (r.mist && (rot < OX9_FHUGE * 0.99f) & (r.gecc < 1.0f - OX9_FTINY) & !params.amb_collect) {
		Ox9Ray q = r;	/* source in-scattering, done by ox9Shade() when it comes off the stack */
		q.kind = OX9_SCATTER;
		q.rmax = rot;
		q.lengthen = 0;
		ox9Push(T, q);
	}
	return ce;
}

/* ambRayInPmap(): an ambient path the photon maps already account for */
static __forceinline__ __device__ bool ox9AmbRayInPmap(const Ox9Ray &r)
{
	return params.pmap_on && (r.crtype & OX9_AMBIENT) && ((params.ambounce < 0) | (r.rlvl > 1));
}

/* raytrans(): continue the ray through the surface unchanged. */
static __device__ void ox9RayTrans(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s)
{
	Ox9Ray c;
	if (ox9Spawn(T, r, s, OX9_TRANS, NULL, c)) {
		c.dir = r.dir;
		c.lengthen = r.lengthen;
		c.mstate = ox9ChainChild(r.mstate);
		ox9Push(T, c);
	}
}

/* flipsurface() */
static __forceinline__ __device__ void ox9Flip(Ox9Surf &s)
{
	s.rod = -s.rod;
	s.ron = -s.ron;
	s.pert = -s.pert;
}

static __forceinline__ __device__ bool ox9HasTexture(const Ox9Surf &s)
{
	return dot(s.pert, s.pert) > OX9_FTINY * OX9_FTINY;
}

/* raynormal(): the perturbed normal; returns its dot product with -rdir. */
static __device__ float ox9RayNormal(float3 &norm, const Ox9Surf &s, const float3 &rdir)
{
	norm = s.ron + s.pert;
	if (normalizeLen(norm) == 0.0f) {
		norm = s.ron;
		return s.rod;
	}
	float newdot = -dot(norm, rdir);
	if ((newdot > 0.0f) != (s.rod > 0.0f)) {	/* fix orientation */
		norm = norm + rdir * (2.0f * newdot);
		newdot = -newdot;
	}
	return newdot;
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

/* ---- Calc expressions (ox9_calc.c), in double as on the CPU ---- */

/* What an expression can ask about the ray: func.c chanvalue() in the
 * function's coordinates (funcxf), and the variables setbrdfunc() sets. */
struct Ox9CalcRay {
	float3 dir, ron, rop;
	float t, rod, ts, u, v;
	bool distant;
	double xf[12];		/* funcxf: rows 0-3 of Radiance's 4x4, columns 0-2 */
	double sca;
	float3 np;			/* NxP, NyP, NzP */
	float rdotp;		/* RdotP */
	float3 c;			/* CrP, CgP, CbP */
	float3 da;			/* DxA, DyA, DzA */
};

/* World coordinates (rcontrib's bin expressions). */
static __device__ void ox9CalcXfWorld(Ox9CalcRay &c)
{
	for (int i = 0; i < 12; i++)
		c.xf[i] = (i == 0) | (i == 4) | (i == 8) ? 1.0 : 0.0;
	c.sca = 1.0;
}

/* setfunc(): funcxf = rox->b times f->bxp. */
static __device__ void ox9CalcXf(Ox9CalcRay &c, const Ox9Function &f, int inst)
{
	const Ox9Instance &x = params.instances[inst];
	if (!x.has_xf) {
		for (int i = 0; i < 12; i++)
			c.xf[i] = f.bxf[i];
		c.sca = f.bsca;
		return;
	}
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 3; j++) {
			double v = i == 3 ? (double)f.bxf[9 + j] : 0.0;
			for (int k = 0; k < 3; k++)
				v += (double)x.bxf[3 * i + k] * f.bxf[3 * k + j];
			c.xf[3 * i + j] = v;
		}
	c.sca = (double)x.bsca * f.bsca;
}

/* chanvalue() */
static __device__ double ox9Chan(const Ox9CalcRay &c, int n)
{
	const double *m = c.xf;
	if (n <= 3) {
		const int j = n - 1;
		return (c.dir.x * m[j] + c.dir.y * m[3 + j] + c.dir.z * m[6 + j]) / c.sca;
	}
	if (n <= 6) {
		const int j = n - 4;
		return (c.ron.x * m[j] + c.ron.y * m[3 + j] + c.ron.z * m[6 + j]) / c.sca;
	}
	if (n <= 9) {
		const int j = n - 7;
		if (c.distant)
			return 0.0;
		return c.rop.x * m[j] + c.rop.y * m[3 + j] + c.rop.z * m[6 + j] + m[9 + j];
	}
	switch (n) {
	case 10: return c.t * c.sca;
	case 11: return c.rod <= -1.0f ? -1.0 : c.rod >= 1.0f ? 1.0 : (double)c.rod;
	case 12: return c.sca;
	case 13: case 14: case 15: return m[9 + n - 13];		/* origin */
	case 16: case 17: case 18: return m[n - 16] / c.sca;	/* i, j, k unit vectors */
	case 19: case 20: case 21: return m[3 + n - 19] / c.sca;
	case 22: case 23: case 24: return m[6 + n - 22] / c.sca;
	case 25: return c.ts * c.sca;
	case 26: return c.u;
	case 27: return c.v;
	case OX9_CHAN_NXP: return c.np.x;
	case OX9_CHAN_NYP: return c.np.y;
	case OX9_CHAN_NZP: return c.np.z;
	case OX9_CHAN_RDOTP: return c.rdotp;
	case OX9_CHAN_CRP: return c.c.x;
	case OX9_CHAN_CGP: return c.c.y;
	case OX9_CHAN_CBP: return c.c.z;
	case OX9_CHAN_DXA: return c.da.x;
	case OX9_CHAN_DYA: return c.da.y;
	case OX9_CHAN_DZA: return c.da.z;
	default: return 0.0;
	}
}

/* noise3.c, with the CPU's long arithmetic (32 bits on Windows, as there). */
#define OX9_NOISE_EPS	.0005
#define OX9_1_PI_D		0.318309886183790671537767526745

static __device__ double ox9Frand(unsigned long s)
{
	s = s << 13 ^ s;
	return 1.0 - (double)((s * (s * s * 15731ul + 789221ul) + 1376312589ul) & 0x7ffffffful) / 1073741824.0;
}

static __device__ double ox9Frand3(long x, long y, long z)
{
	return ox9Frand(17ul * (unsigned long)x + 23ul * (unsigned long)y + 29ul * (unsigned long)z);
}

static __device__ __noinline__ double ox9Fnoise3(const double x[3])
{
	long t[3], v[3], beg[3];
	double fval[8], fc;
	int branch, i, j;
	long s = (long)(1.0 / OX9_NOISE_EPS);
	for (i = 0; i < 3; i++) {
		t[i] = (long)(s * x[i]);
		beg[i] = (long)(s * floor(x[i]));
	}
	for (j = 0; j < 8; j++) {
		for (i = 0; i < 3; i++) {
			v[i] = beg[i];
			if (j & 1 << i)
				v[i] += s;
		}
		fval[j] = ox9Frand3(v[0], v[1], v[2]);
	}
	for (;;) {
		fc = 0.0;
		for (j = 0; j < 8; j++)
			fc += fval[j];
		fc *= 0.125;
		if ((s >>= 1) == 0)
			return fc;
		branch = 0;
		for (i = 0; i < 3; i++) {	/* do center */
			v[i] = beg[i] + s;
			if (t[i] > v[i])
				branch |= 1 << i;
		}
		fc += s * OX9_NOISE_EPS * ox9Frand3(v[0], v[1], v[2]);
		fval[~branch & 7] = fc;
		for (i = 0; i < 3; i++) {	/* do faces */
			if (branch & 1 << i)
				v[i] += s;
			else
				v[i] -= s;
			fc = 0.0;
			for (j = 0; j < 8; j++)
				if (~(j ^ branch) & 1 << i)
					fc += fval[j];
			fc = 0.25 * fc + s * OX9_NOISE_EPS * ox9Frand3(v[0], v[1], v[2]);
			fval[~(branch ^ 1 << i) & 7] = fc;
			v[i] = beg[i] + s;
		}
		for (i = 0; i < 3; i++) {	/* do edges */
			if ((j = i + 1) == 3) j = 0;
			if (branch & 1 << j)
				v[j] += s;
			else
				v[j] -= s;
			if (++j == 3) j = 0;
			if (branch & 1 << j)
				v[j] += s;
			else
				v[j] -= s;
			fc = fval[branch & ~(1 << i)];
			fc += fval[branch | 1 << i];
			fc = 0.5 * fc + s * OX9_NOISE_EPS * ox9Frand3(v[0], v[1], v[2]);
			fval[branch ^ 1 << i] = fc;
			if ((j = i + 1) == 3) j = 0;
			v[j] = beg[j] + s;
			if (++j == 3) j = 0;
			v[j] = beg[j] + s;
		}
		for (i = 0; i < 3; i++)		/* new cube */
			if (branch & 1 << i)
				beg[i] += s;
	}
}

static __device__ const unsigned char ox9Perm[256] = { 151,160,137,91,90,15,
	131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,
	190,6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
	88,237,149,56,87,174,20,125,136,171,168,68,175,74,165,71,134,139,48,27,166,
	77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
	102,143,54,65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,200,196,
	135,130,116,188,159,86,164,100,109,198,173,186,3,64,52,217,226,250,124,123,
	5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
	223,183,170,213,119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
	129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,218,246,97,228,
	251,34,242,193,238,210,144,12,191,179,162,241,81,51,145,235,249,14,239,107,
	49,192,214,31,181,199,106,157,184,84,204,176,115,121,50,45,127,4,150,254,
	138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
};

static __device__ double ox9Grad(int hash, double x, double y, double z)
{
	const int h = hash & 15;
	const double u = h < 8 ? x : y, v = h < 4 ? y : (h == 12) | (h == 14) ? x : z;
	return (!(h & 1) ? u : -u) + (!(h & 2) ? v : -v);
}

static __device__ double ox9Lerp(double t, double a, double b) { return a + t * (b - a); }
static __device__ double ox9Fade(double t) { return t * t * t * (t * (t * 6. - 15.) + 10.); }

static __device__ double ox9Perlin(double x, double y, double z)
{
#define P(i)	((int)ox9Perm[(i) & 0xff])
	int X = (int)x - (x < 0), Y = (int)y - (y < 0), Z = (int)z - (z < 0);
	x -= (double)X;
	y -= (double)Y;
	z -= (double)Z;
	X &= 0xff; Y &= 0xff; Z &= 0xff;
	const double u = ox9Fade(x), v = ox9Fade(y), w = ox9Fade(z);
	const int A = P(X) + Y, AA = P(A) + Z, AB = P(A + 1) + Z;
	const int B = P(X + 1) + Y, BA = P(B) + Z, BB = P(B + 1) + Z;
	return ox9Lerp(w, ox9Lerp(v, ox9Lerp(u, ox9Grad(P(AA), x, y, z), ox9Grad(P(BA), x - 1, y, z)),
			ox9Lerp(u, ox9Grad(P(AB), x, y - 1, z), ox9Grad(P(BB), x - 1, y - 1, z))),
		ox9Lerp(v, ox9Lerp(u, ox9Grad(P(AA + 1), x, y, z - 1), ox9Grad(P(BA + 1), x - 1, y, z - 1)),
			ox9Lerp(u, ox9Grad(P(AB + 1), x, y - 1, z - 1), ox9Grad(P(BB + 1), x - 1, y - 1, z - 1))));
#undef P
}

/* A library function; sets err where calfunc.c's libfunc() reports a
 * domain or range error (the value is then 0). */
static __device__ __noinline__ double ox9Lib(int id, const double *a, int n, bool &err)
{
	double v;
	switch (id) {
	case OX9_LIB_SQRT: v = sqrt(a[0]); break;
	/* Double sin(), cos() and tan() crash the OptiX 9 compiler (driver
	 * 610), which chokes on their argument reduction; sinpi() and cospi()
	 * reduce exactly, so only x/pi rounds (an error near 1e-16 |x|). */
	case OX9_LIB_SIN: v = sinpi(a[0] * OX9_1_PI_D); break;
	case OX9_LIB_COS: v = cospi(a[0] * OX9_1_PI_D); break;
	case OX9_LIB_TAN: {
		const double t = a[0] * OX9_1_PI_D;
		v = sinpi(t) / cospi(t);
		break;
	}
	case OX9_LIB_ASIN: v = asin(a[0]); break;
	case OX9_LIB_ACOS: v = acos(a[0]); break;
	case OX9_LIB_ATAN: v = atan(a[0]); break;
	case OX9_LIB_ATAN2: v = atan2(a[0], a[1]); break;
	case OX9_LIB_EXP:
		v = exp(a[0]);
		if (v == 0.0)
			v = NAN;	/* underflow: the C library's ERANGE */
		break;
	case OX9_LIB_LOG: v = log(a[0]); break;
	case OX9_LIB_LOG10: v = log10(a[0]); break;
	case OX9_LIB_FLOOR: v = floor(a[0]); break;
	case OX9_LIB_CEIL: v = ceil(a[0]); break;
	case OX9_LIB_RAND: {	/* l_rand() */
		double x = a[0];
		x *= 1.0 / (1.0 + x * x) + 2.71828182845904;
		x += .785398163397447 - floor(x);
		x = 1e5 / x;
		v = x - floor(x);
		break;
	}
	case OX9_LIB_ERF: v = erf(a[0]); break;
	case OX9_LIB_ERFC: v = erfc(a[0]); break;
	case OX9_LIB_MIN: case OX9_LIB_MAX:
		v = a[0];
		for (int i = 1; i < n; i++)
			v = id == OX9_LIB_MIN ? fmin(v, a[i]) : fmax(v, a[i]);
		break;
	case OX9_LIB_NOISE3:
		v = ox9Perlin(a[0], a[1], a[2]);
		break;
	case OX9_LIB_NOISE3X: case OX9_LIB_NOISE3Y: case OX9_LIB_NOISE3Z: {	/* noise3partial() */
		const int i = id - OX9_LIB_NOISE3X;
		const double f3 = ox9Perlin(a[0], a[1], a[2]);
		const double fc = ox9Perlin(a[0] - (i == 0) * OX9_NOISE_EPS, a[1] - (i == 1) * OX9_NOISE_EPS,
			a[2] - (i == 2) * OX9_NOISE_EPS);
		v = (f3 - fc) / OX9_NOISE_EPS;
		break;
	}
	case OX9_LIB_FNOISE3:
		v = ox9Fnoise3(a);
		break;
	default:
		v = 0.0;
	}
	if (!isfinite(v)) {
		err = true;
		return 0.0;
	}
	return v;
}

#define OX9_CALC_OK		0
#define OX9_CALC_ERROR	1	/* a domain or range error (errno) */
#define OX9_CALC_FAIL	2	/* the value is unusable: OX9_CALC_FAIL + OX9_EXC_* */

/* Run the program at pc: out[] gets the OX9_OP_OUT values, *top the value
 * on the stack at OX9_OP_END. in[] holds the inputs of a function called by
 * name. Not inlined: every caller shares one copy, so it must not call the
 * OptiX API (which would force inlining); ox9CalcStatus() records failures. */
static __device__ __noinline__ int ox9CalcRun(const Ox9Op *code, int pc, const Ox9CalcRay &c,
	const double *in, double *out, double *top)
{
	enum { NSTACK = 192, NFRAME = 160, NARGS = 256 };	/* reinhart.cal recurses once per row: 7*MF+1 */
	struct Frame { int ret, argbase, nargs, slot; };
	double st[NSTACK];
	Frame fr[NFRAME];
	double args[NARGS];
	double vcache[OX9_CALC_VARS];
	unsigned int vset[OX9_CALC_VARS / 32] = {};
	int sp = 0, fp = 0, ap = 0;
	bool err = false;

	for (unsigned int steps = 0; steps < 4000000u; steps++) {
		const Ox9Op op = code[pc++];
		if (sp >= NSTACK - 1)
			break;
		switch (op.op) {
		case OX9_OP_END:
			if (top)
				*top = sp ? st[sp - 1] : 0.0;
			return err ? OX9_CALC_ERROR : OX9_CALC_OK;
		case OX9_OP_NUM:
			st[sp++] = op.f;
			break;
		case OX9_OP_CHAN:
			st[sp++] = ox9Chan(c, op.a);
			break;
		case OX9_OP_ARG:
			st[sp++] = fp && op.a <= fr[fp - 1].nargs ? args[fr[fp - 1].argbase + op.a - 1] : 0.0;
			break;
		case OX9_OP_IN:
			st[sp++] = in ? in[op.a] : 0.0;
			break;
		case OX9_OP_OUT:
			out[op.a] = st[--sp];
			break;
		case OX9_OP_NEG:
			st[sp - 1] = -st[sp - 1];
			break;
		case OX9_OP_ADD: sp--; st[sp - 1] += st[sp]; break;
		case OX9_OP_SUB: sp--; st[sp - 1] -= st[sp]; break;
		case OX9_OP_MUL: sp--; st[sp - 1] *= st[sp]; break;
		case OX9_OP_DIV:	/* ediv() */
			sp--;
			if (st[sp] == 0.0) {
				err = true;
				st[sp - 1] = 0.0;
			} else
				st[sp - 1] /= st[sp];
			break;
		case OX9_OP_POW: {	/* epow() */
			sp--;
			const double v = pow(st[sp - 1], st[sp]);
			if (!isfinite(v) || (v == 0.0 && st[sp - 1] != 0.0)) {	/* error, or underflow */
				err = true;
				st[sp - 1] = 0.0;
			} else
				st[sp - 1] = v;
			break;
		}
		case OX9_OP_LIB: {
			const double v = ox9Lib(op.b, &st[sp - op.a], op.a, err);
			sp -= op.a;
			st[sp++] = v;
			break;
		}
		case OX9_OP_JMP:
			pc = op.a;
			break;
		case OX9_OP_JLE0:
			if (!(st[--sp] > 0.0))
				pc = op.a;
			break;
		case OX9_OP_SELECT: {	/* l_select() */
			const double v = st[--sp];
			const int n = (int)(v + .5), narg = op.a;
			const int end = code[pc + narg - 1].a;
			if (v < -.5 || n >= narg) {
				err = true;
				st[sp++] = 0.0;
				pc = end;
			} else if (n == 0) {
				st[sp++] = (double)(narg - 1);
				pc = end;
			} else
				pc = code[pc + n - 1].a;
			break;
		}
		case OX9_OP_ARGTAB: {	/* l_arg() */
			const int n = (int)(st[--sp] + .5);
			if (n <= 0)
				st[sp++] = (double)op.a;
			else if (n > op.a)
				goto undefined;	/* "missing real argument" */
			else
				st[sp++] = code[pc + n - 1].f;
			pc += op.a;
			break;
		}
		case OX9_OP_VAR:
			if (vset[op.a >> 5] & (1u << (op.a & 31)))
				st[sp++] = vcache[op.a];
			else {
				if (fp >= NFRAME)
					goto overflow;
				fr[fp++] = { pc, ap, 0, op.a };
				pc = op.b;
			}
			break;
		case OX9_OP_FADDR:
			st[sp++] = (double)op.b;
			break;
		case OX9_OP_CALL:
		case OX9_OP_CALLARG: {
			int target = op.b;
			if (op.op == OX9_OP_CALLARG) {
				if (!fp || op.b > fr[fp - 1].nargs)
					goto undefined;
				target = (int)args[fr[fp - 1].argbase + op.b - 1];
			}
			if (fp >= NFRAME || ap + op.a > NARGS)
				goto overflow;
			for (int i = 0; i < op.a; i++)
				args[ap + i] = st[sp - op.a + i];
			sp -= op.a;
			fr[fp++] = { pc, ap, op.a, -1 };
			ap += op.a;
			pc = target;
			break;
		}
		case OX9_OP_RET: {
			const Frame f = fr[--fp];
			if (f.slot >= 0) {
				vcache[f.slot] = st[sp - 1];
				vset[f.slot >> 5] |= 1u << (f.slot & 31);
			}
			ap = f.argbase;
			pc = f.ret;
			break;
		}
		case OX9_OP_UNDEF:
			goto undefined;
		default:
			goto undefined;
		}
	}
overflow:
	return OX9_CALC_FAIL + OX9_EXC_CALC;
undefined:
	return OX9_CALC_FAIL + OX9_EXC_UNDEF;
}

/* Record why a program failed; returns OX9_CALC_OK, OX9_CALC_ERROR or OX9_CALC_FAIL. */
static __forceinline__ __device__ int ox9CalcStatus(int status)
{
	if (status < OX9_CALC_FAIL)
		return status;
	ox9RecordExceptionAnywhere(status - OX9_CALC_FAIL);
	return OX9_CALC_FAIL;
}

/* ---- Patterns, textures and mixtures (raytexture(), raymixture()) ---- */

/* The ray and surface a function sees (setfunc()). */
static __device__ void ox9CalcSurf(Ox9CalcRay &c, const Ox9Ray &r, const Ox9Surf &s)
{
	c.dir = r.dir;
	c.ron = s.ron;
	c.rop = s.rop;
	c.t = r.dist + s.rot;
	c.rod = s.rod;
	c.ts = (r.crtype & OX9_SHADOW) ? r.dist - r.sbase + s.rot : s.rot;
	c.u = s.u;
	c.v = s.v;
	c.distant = s.rot >= OX9_FHUGE * 0.99f;
	c.np = f3(0.0f);
	c.rdotp = 0.0f;
	c.c = f3(0.0f);
	c.da = f3(0.0f);
}

/* Evaluate function fi at the surface into out[]; OX9_CALC_OK if usable. */
static __device__ int ox9EvalFunc(int fi, const Ox9Ray &r, const Ox9Surf &s, double *out)
{
	const Ox9Function &f = params.functions[fi];
	if (f.type != OX9_F_CALC) {		/* a sky function */
		out[0] = ox9Function(fi, r.dir).x;
		return OX9_CALC_OK;
	}
	Ox9CalcRay c;
	ox9CalcSurf(c, r, s);
	ox9CalcXf(c, f, s.inst);
	return ox9CalcStatus(ox9CalcRun(params.func_code, f.entry, c, NULL, out, NULL));
}

/* datavalue(): data array di interpolated at pt[]. Each dimension weighs
 * its two neighbouring elements linearly (extrapolating one division, then
 * tapering off harmonically), so the recursion of data.c is a sum over the
 * corners of the cell. */
static __device__ __noinline__ double ox9DataValue(int di, const double *pt)
{
	const Ox9Data &d = params.data[di];
	int idx[OX9_MAXDDIM];
	double w[OX9_MAXDDIM][2];
	for (int k = 0; k < d.nd; k++) {
		const int ne = d.dim[k].ne;
		double x;
		int i;
		if (d.dim[k].p < 0) {		/* evenly spaced points */
			x = (pt[k] - (double)d.dim[k].org) / (double)d.dim[k].siz;
			x *= (double)(ne - 1);
			i = (int)x;
			if (i < 0)
				i = 0;
			else if (i > ne - 2)
				i = ne - 2;
		} else {					/* unevenly spaced points */
			const float *p = (const float *)(params.words + d.dim[k].p);
			int lower, upper;
			if (d.dim[k].siz > 0.0f) {
				lower = 0;
				upper = ne;
			} else {
				lower = ne;
				upper = 0;
			}
			do {
				i = (lower + upper) >> 1;
				if (pt[k] >= (double)p[i])
					lower = i;
				else
					upper = i;
			} while (i != (lower + upper) >> 1);
			if (i > ne - 2)
				i = ne - 2;
			x = i + (pt[k] - (double)p[i]) / ((double)p[i + 1] - (double)p[i]);
		}
		if (x > i + 2) {			/* (2*y1-y0)/(x-(i-1)) */
			const double q = 1.0 / (x - (i - 1));
			w[k][0] = -q;
			w[k][1] = 2.0 * q;
		} else if (x < i - 1) {		/* (2*y0-y1)/(i-x) */
			const double q = 1.0 / (i - x);
			w[k][0] = 2.0 * q;
			w[k][1] = -q;
		} else {
			w[k][0] = (i + 1) - x;
			w[k][1] = x - i;
		}
		idx[k] = i;
	}
	double sum = 0.0;
	for (int corner = 0; corner < (1 << d.nd); corner++) {
		unsigned long long off = 0ull;
		double wt = 1.0;
		for (int k = 0; k < d.nd; k++) {	/* later dimensions change faster */
			const int bit = (corner >> k) & 1;
			off = off * (unsigned long long)d.dim[k].ne + (unsigned long long)(idx[k] + bit);
			wt *= w[k][bit];
		}
		const unsigned int word = params.words[(unsigned long long)d.arr + off];
		double y;
		if (d.type == 0)
			y = (double)__uint_as_float(word);
		else {						/* colrval() */
			const unsigned int e = word >> 24;
			y = e ? ldexp((double)((word >> (8 * (d.type - 1))) & 0xffu) + 0.5, (int)e - (128 + 8)) : 0.0;
		}
		sum += wt * y;
	}
	return sum;
}

/* inglyph(): is (x, y), in [0,255), inside glyph go (0 for none)? */
static __device__ bool ox9InGlyph(double x, double y, unsigned int go)
{
	if (!go)
		return false;
	const unsigned int *g = params.words + go;
	int xlb = (int)x, ylb = (int)y;
	if ((int)g[1] > xlb || (int)g[2] <= xlb ||	/* left, right, bottom, top */
			(int)g[4] > ylb || (int)g[3] <= ylb)
		return false;
	xlb = xlb << 1 | 1;		/* add 1/2 to test points... */
	ylb = ylb << 1 | 1;		/* ...so no equal comparisons */
	int n = (int)g[0];
	const unsigned int *p0 = g + 5 + 2 * (n - 1), *p1 = g + 5;
	int ncross = 0;
	while (n--) {
		const int x0 = (int)p0[0], y0 = (int)p0[1], x1 = (int)p1[0], y1 = (int)p1[1];
		if ((y0 << 1 > ylb) ^ (y1 << 1 > ylb)) {
			const int tv = (x0 << 1 > xlb) | ((x1 << 1 > xlb) << 1);
			if (tv == 3)
				ncross++;
			else if (tv)
				ncross += (y1 > y0) ^ ((y0 - y) * (x1 - x) > (x0 - x) * (y1 - y));
		}
		p0 = p1;
		p1 += 2;
	}
	return ncross & 1;
}

/* intext(): is point p (in the pattern's coordinates) inside a glyph of text to? */
static __device__ bool ox9InText(unsigned int to, const float3 &p)
{
	const unsigned int *t = params.words + to;
	const double v0 = (double)p.x - __uint_as_float(t[0]);
	const double v1 = (double)p.y - __uint_as_float(t[1]);
	const double v2 = (double)p.z - __uint_as_float(t[2]);
	double x = v0 * __uint_as_float(t[3]) + v1 * __uint_as_float(t[4]) + v2 * __uint_as_float(t[5]);
	x *= (double)__uint_as_float(t[9]);
	int h = (int)x;
	double y = v0 * __uint_as_float(t[6]) + v1 * __uint_as_float(t[7]) + v2 * __uint_as_float(t[8]);
	int i = (int)y;
	if (x < 0.0 || y < 0.0)
		return false;
	x -= (double)h;
	y = ((i + 1) - y) * 255.;
	if (i >= (int)t[OX9_TEXT_NLINES])
		return false;
	unsigned int lo = to + OX9_TEXT_LINES;	/* find the line */
	for (int k = 0; k < i; k++)
		lo += 2u + 2u * params.words[lo + 1];
	const int width = (int)params.words[lo], len = (int)params.words[lo + 1];
	if (h >= width)
		return false;
	const unsigned int font = t[OX9_TEXT_FONT];
	for (int c = 0; c < len && (h -= (int)params.words[lo + 2 + c]) >= 0; c++)
		if (h < 255 && ox9InGlyph(h + x, y, params.words[font + params.words[lo + 2 + len + c]]))
			return true;
	return false;
}

/* The values of a pattern, texture or mixture (see Ox9Mod) into out[0..2]. */
static __device__ __noinline__ int ox9SrcEval(int src, int func, int func2, int data, const Ox9Ray &r, const Ox9Surf &s, double *out)
{
	if (src == OX9_SRC_TEXT) {	/* do_text() */
		float3 p = s.rop;
		const Ox9Instance &x = params.instances[s.inst];
		if (x.has_xf)		/* multp3(v, r->rop, r->rox->b.xfm) */
			p = f3(p.x * x.bxf[0] + p.y * x.bxf[3] + p.z * x.bxf[6] + x.bxf[9],
				p.x * x.bxf[1] + p.y * x.bxf[4] + p.z * x.bxf[7] + x.bxf[10],
				p.x * x.bxf[2] + p.y * x.bxf[5] + p.z * x.bxf[8] + x.bxf[11]);
		const int side = ox9InText((unsigned int)data, p) ? 10 : 13;
		for (int j = 0; j < 3; j++)
			out[j] = __uint_as_float(params.words[data + side + j]);
		return OX9_CALC_OK;
	}
	if (src == OX9_SRC_FUNC)
		return ox9EvalFunc(func, r, s, out);
	double pt[OX9_CALC_OUT], in[3];	/* p_bdata(), p_cdata(), p_pdata(), t_data(), mx_data(), mx_pdata() */
	const int st = ox9EvalFunc(func, r, s, pt);
	if (st != OX9_CALC_OK)
		return st;
	if (src == OX9_SRC_PICT) {	/* y major ordering */
		const double t = pt[0];
		pt[0] = pt[1];
		pt[1] = t;
	}
	const Ox9Function &f2 = params.functions[func2];
	const int nd = src == OX9_SRC_PICT ? 3 : f2.nout;
	for (int k = 0; k < nd; k++)
		in[k] = ox9DataValue(data + k, pt);
	Ox9CalcRay c;
	ox9CalcSurf(c, r, s);
	ox9CalcXf(c, f2, s.inst);
	return ox9CalcStatus(ox9CalcRun(params.func_code, f2.entry, c, in, out, NULL));
}

/* One pattern or texture: p_bfunc(), p_cfunc(), t_func() and their data,
 * picture and text kinds. A compute error skips it, as the CPU does after
 * its "compute error" warning. */
static __device__ void ox9ApplyMod(const Ox9Mod &md, const Ox9Ray &r, const Ox9Surf &s, float3 &pcol, float3 &pert)
{
	double v[3];
	if (ox9SrcEval(md.src, md.func, md.func2, md.data, r, s, v) != OX9_CALC_OK)
		return;
	if (md.kind == OX9_MOD_BRIGHT)
		pcol = pcol * (float)v[0];
	else if (md.kind == OX9_MOD_COLOR)
		pcol = pcol * f3((float)v[0], (float)v[1], (float)v[2]);
	else if (md.kind == OX9_MOD_TEXTURE) {
		const Ox9Function &f = params.functions[md.func];
		const Ox9Instance &x = params.instances[s.inst];
		double d[3], e[3];
		for (int j = 0; j < 3; j++)		/* multv3(disp, disp, mf->fxp->xfm) */
			d[j] = v[0] * f.fxf[j] + v[1] * f.fxf[3 + j] + v[2] * f.fxf[6 + j];
		double k = 1.0 / f.fsca;
		if (x.has_xf) {
			for (int j = 0; j < 3; j++)
				e[j] = d[0] * x.fxf[j] + d[1] * x.fxf[3 + j] + d[2] * x.fxf[6 + j];
			for (int j = 0; j < 3; j++)
				d[j] = e[j];
			k /= x.fsca;
		}
		pert = pert + f3((float)(d[0] * k), (float)(d[1] * k), (float)(d[2] * k));
	}
}

/* Apply list mi of patterns and textures to s.pcol and s.pert. A mixture of
 * two lists mixes their results (raymixture() without materials). */
static __device__ __noinline__ void ox9ApplyMods(int mi, const Ox9Ray &r, Ox9Surf &s)
{
	for (int guard = 0; mi >= 0 && guard < 256; guard++) {
		const Ox9Mod &md = params.mods[mi];
		if (md.kind != OX9_MOD_MIX)
			ox9ApplyMod(md, r, s, s.pcol, s.pert);
		else {
			double v[3];
			if (ox9SrcEval(md.src, md.func, md.func2, md.data, r, s, v) == OX9_CALC_OK) {	/* mx_func() */
				const float coef = fminf(fmaxf((float)v[0], 0.0f), 1.0f);
				float3 pf = s.pcol, nf = s.pert, pb = s.pcol, nb = s.pert;
				if (coef > OX9_FTINY)
					for (int k = md.fore; k >= 0; k = params.mods[k].next)
						ox9ApplyMod(params.mods[k], r, s, pf, nf);
				if (coef < 1.0f - OX9_FTINY)
					for (int k = md.back; k >= 0; k = params.mods[k].next)
						ox9ApplyMod(params.mods[k], r, s, pb, nb);
				s.pert = nf * coef + nb * (1.0f - coef);
				s.pcol = pf * coef + pb * (1.0f - coef);
			}
		}
		mi = md.next;
	}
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
static __device__ __noinline__ int ox9ShadeLight(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	const bool shadow = r.crtype & OX9_SHADOW;
	const bool glowlimit = m.type == OX9_MAT_GLOW && m.arg[3] >= -OX9_FTINY;
						/* check for over-counting (badcomponent) */
	if ((params.pmap_srcskip && (r.crtype & (OX9_AMBIENT | OX9_SHADOW)) &&	/* srcRayInPmap() */
			(r.rtype & (OX9_TRANS | OX9_REFRACTED))) ||
			((r.crtype & (OX9_AMBIENT | OX9_SPECULAR)) &&
			!(shadow || s.rod < 0.0f || (glowlimit && s.rot > m.arg[3])))) {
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
	ox9ApplyMods(m.mods, r, s);	/* raytexture(), after illum has passed the ray on */
	ox9AddValue(T, r.mstate, r.coef * f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol);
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
	int tchain;		/* stack entry of a completely transparent transmitted ray (its mcol is ours), -1 */
};

#define OX9_FRESNE(ci)	(expf(-5.85f * (ci)) - 0.00287989916f)
#define OX9_FRESTHRESH	0.017999f

/* dirnorm(): coefficient of a source sample (direction ldir, solid angle omega). */
static __device__ float3 ox9DirNorm(const Ox9NormDat &np, const float3 &rdir, const float3 &ldir, float omega,
	bool pmskip)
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
	if (pmskip)
		return cval;	/* specular already in photon map */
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

static __device__ void ox9PartBegin(Ox9PartIter &it, int sn, const Ox9Ray &r, const float3 &rorg, bool nopart = false)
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
	if (nopart || params.srcsizerat <= OX9_FTINY ||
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
static __device__ __noinline__ bool ox9SourceSample(Ox9Tracer &T, int sn, const Ox9Part &part, int np,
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

static __forceinline__ __device__ float bright(float3 c);

/* ---- BRDF functions (m_brdf.c) ---- */

/* setbrdfunc(): the coordinates of function fi with NxP .. CbP set. */
static __device__ void ox9BrdfRay(Ox9CalcRay &c, const Ox9Function &f, const Ox9Ray &r, const Ox9Surf &s,
	const float3 &pnorm, float pdot, const float3 &mcolor)
{
	ox9CalcSurf(c, r, s);
	ox9CalcXf(c, f, s.inst);
	double v[3];
	for (int j = 0; j < 3; j++)	/* multv3(vec, pnorm, funcxf.xfm) / funcxf.sca */
		v[j] = (pnorm.x * c.xf[j] + pnorm.y * c.xf[3 + j] + pnorm.z * c.xf[6 + j]) / c.sca;
	c.np = f3((float)v[0], (float)v[1], (float)v[2]);
	c.rdotp = fminf(fmaxf(pdot, -1.0f), 1.0f);
	c.c = mcolor;
}

/* Evaluate the expressions of function fi after setbrdfunc(). */
static __device__ int ox9EvalBrdf(int fi, const Ox9Ray &r, const Ox9Surf &s, const float3 &pnorm, float pdot,
	const float3 &mcolor, double *out)
{
	const Ox9Function &f = params.functions[fi];
	Ox9CalcRay c;
	ox9BrdfRay(c, f, r, s, pnorm, pdot, mcolor);
	return ox9CalcStatus(ox9CalcRun(params.func_code, f.entry, c, NULL, out, NULL));
}

/* BRDFDAT */
struct Ox9BrdfDat {
	int type;
	int func;		/* the BRDF (BRTD for BRTDfunc) called by dirbrdf(); *data: the coordinates */
	int func2;		/* *data: the BRDF of the data value */
	int data;		/* *data: the Ox9Data, -1 for none */
	float3 mcolor, rdiff, tdiff;
	float rspec, trans, tspec;
	float3 pnorm;
	float pdot;
};

/* dirbrdf() */
static __device__ float3 ox9DirBrdf(const Ox9BrdfDat &np, const Ox9Ray &r, const Ox9Surf &s, const float3 &ldir, float omega,
	bool pmskip)
{
	float3 cval = f3(0.0f);
	const float ldot = dot(np.pnorm, ldir);
	if (ldot <= OX9_FTINY && ldot >= -OX9_FTINY)
		return cval;	/* too close to grazing */
	if (ldot < 0.0f ? np.trans <= OX9_FTINY : np.trans >= 1.0f - OX9_FTINY)
		return cval;	/* wrong side */
	if (ldot > 0.0f)
		cval += np.rdiff * (ldot * omega * (1.0f / OX9_PI));
	else
		cval += np.tdiff * (-ldot * omega * (1.0f / OX9_PI));
	if ((ldot > 0.0f ? np.rspec <= OX9_FTINY : np.tspec <= OX9_FTINY) || pmskip)
		return cval;	/* diffuse only */
	const Ox9Function &f = params.functions[np.func];
	Ox9CalcRay c;
	ox9BrdfRay(c, f, r, s, np.pnorm, np.pdot, np.mcolor);
	double in[4], out[OX9_CALC_OUT];
	for (int j = 0; j < 3; j++)	/* light vector in function coordinates */
		in[j] = (ldir.x * c.xf[j] + ldir.y * c.xf[3 + j] + ldir.z * c.xf[6 + j]) / c.sca;
	in[3] = omega;
	if (ox9CalcStatus(ox9CalcRun(params.func_code, f.entry, c, in, out, NULL)) != OX9_CALC_OK)
		return cval;	/* "compute error" */
	if (np.data >= 0) {		/* the BRDF of the interpolated data */
		double vin[5];
		vin[0] = ox9DataValue(np.data, out);
		for (int j = 0; j < 4; j++)
			vin[1 + j] = in[j];
		if (ox9CalcStatus(ox9CalcRun(params.func_code, params.functions[np.func2].entry, c, vin, out, NULL)) != OX9_CALC_OK)
			return cval;
	}
	float3 ctmp;
	float dtmp;
	if (np.type == OX9_MAT_BRTDF) {
		ctmp = f3((float)out[0], (float)out[1], (float)out[2]);
		dtmp = bright(ctmp);
	} else {
		dtmp = (float)out[0];
		ctmp = f3(dtmp);
	}
	if (dtmp <= OX9_FTINY)
		return cval;
	if (ldot > 0.0f) {		/* reflected non-diffuse */
		if ((np.type == OX9_MAT_MFUNC) | (np.type == OX9_MAT_MDATA))
			ctmp = ctmp * np.mcolor;
		cval += ctmp * (ldot * omega * np.rspec);
	} else {				/* transmitted non-diffuse */
		if ((np.type == OX9_MAT_TFUNC) | (np.type == OX9_MAT_TDATA))
			ctmp = ctmp * np.mcolor;
		cval += ctmp * (-ldot * omega * np.tspec);
	}
	return cval;
}

/* ---- Anisotropic materials (aniso.c) ---- */

/* ANISODAT; specfl uses OX9_SP_REFL, _TRAN, _FLAT, _RBLT and _TBLT. */
struct Ox9AnisoDat {
	int specfl;
	float3 mcolor, scolor, prdir, u, v, pnorm;
	float u_alpha, v_alpha;
	float rdiff, rspec, trans, tdiff, tspec;
	float pdot;
};

/* ashikhmin.c: Ashikhmin-Shirley (ashik2) */
struct Ox9AshikDat {
	int specfl;
	float3 mcolor, scolor, u, v, pnorm;
	float u_power, v_power, pdot;
};

/* schlick_fres() */
static __forceinline__ __device__ float ox9Schlick(float dprod)
{
	const float pf = 1.0f - dprod;
	return pf * pf * pf * pf * pf;
}

/* dirashik() */
static __device__ float3 ox9DirAshik(const Ox9AshikDat &np, const Ox9Ray &r, const float3 &ldir, float omega, bool pmskip)
{
	const float ldot = dot(np.pnorm, ldir);
	if (ldot < 0.0f)
		return f3(0.0f);	/* wrong side */
	float3 cval = np.mcolor * (ldot * omega * (1.0f / OX9_PI) * (1.0f - ox9Schlick(ldot)));
	if (!(np.specfl & OX9_SP_REFL) || pmskip)
		return cval;
	float3 h = ldir - r.dir;	/* half vector */
	normalizeLen(h);
	double d1 = dot(np.u, h);
	d1 *= d1 * np.u_power;
	double d2 = dot(np.v, h);
	d2 *= d2 * np.v_power;
	double d = dot(np.pnorm, h);
	d = pow(d, (d1 + d2) / (1.0 - d * d));
	d *= sqrt((np.u_power + 1.0) * (np.v_power + 1.0));
	d /= 8.0 * OX9_PI_D * dot(ldir, h) * fmaxf(ldot, np.pdot);
	if (d > OX9_FTINY)		/* worth using? */
		cval += np.scolor * (float)(d * ldot * omega);
	return cval;
}

/* diraniso() */
static __device__ float3 ox9DirAniso(const Ox9AnisoDat &np, const Ox9Ray &r, const float3 &ldir, float omega, bool pmskip)
{
	float3 cval = f3(0.0f);
	const float ldot = dot(np.pnorm, ldir);
	if (ldot < 0.0f ? np.trans <= OX9_FTINY : np.trans >= 1.0f - OX9_FTINY)
		return cval;	/* wrong side */
	if ((ldot > OX9_FTINY) & (np.rdiff > OX9_FTINY))
		cval += np.mcolor * (ldot * omega * np.rdiff * (1.0f / OX9_PI));
	if ((ldot < -OX9_FTINY) & (np.tdiff > OX9_FTINY))
		cval += np.mcolor * (-ldot * omega * np.tdiff * (1.0f / OX9_PI));
	if (pmskip)
		return cval;	/* specular accounted for in photon map */
	if (ldot > OX9_FTINY && (np.specfl & OX9_SP_REFL)) {
		float au2, av2;
		au2 = av2 = (np.specfl & OX9_SP_FLAT) ? omega * (0.25f / OX9_PI) : 0.0f;
		au2 += np.u_alpha * np.u_alpha;
		av2 += np.v_alpha * np.v_alpha;
		const float3 h = ldir - r.dir;	/* half vector */
		float d1 = dot(np.u, h);
		d1 *= d1 / au2;
		float d2 = dot(np.v, h);
		d2 *= d2 / av2;
		float d = dot(np.pnorm, h);
		d *= d;
		d1 = (d1 + d2) / d;
		d = expf(-d1) * dot(h, h) / (OX9_PI * d * d * sqrtf(au2 * av2));
		if (d > OX9_FTINY)
			cval += np.scolor * (d * ldot * omega);
	}
	if (ldot < -OX9_FTINY && (np.specfl & OX9_SP_TRAN)) {
		float au2, av2;
		au2 = av2 = omega * (1.0f / OX9_PI);
		au2 += np.u_alpha * np.u_alpha;
		av2 += np.v_alpha * np.v_alpha;
		const float3 h = ldir - np.prdir;	/* "half vector" */
		float d = dot(h, h);
		if (d > OX9_FTINY * OX9_FTINY) {
			float d1 = dot(h, np.pnorm);
			d = 1.0f - d1 * d1 / d;
			if (d > OX9_FTINY * OX9_FTINY) {
				d1 = dot(h, np.u);
				d1 *= d1 / au2;
				float d2 = dot(h, np.v);
				d2 *= d2 / av2;
				d = (d1 + d2) / d;
			}
		} else
			d = 0.0f;
		d = expf(-d) * (1.0f / OX9_PI) * sqrtf(-ldot / (np.pdot * au2 * av2));
		if (d > OX9_FTINY)
			cval += np.mcolor * (d * np.tspec * omega);
	}
	return cval;
}

/* What direct() needs from a material: its data for the source
 * coefficient. Materials fill it in and ox9Shade() calls ox9Direct() once,
 * after them: everything that leads to optixTrace() is inlined at each call
 * site, so one call site keeps the module small. */
/* ---- BSDF materials (m_bsdf.c): direct() coefficients ---- */

#include "ox9_bsdf.cuh"

#define OX9_BD_BSDF	0	/* dir_bsdf() */
#define OX9_BD_BRDF	1	/* dir_brdf() */
#define OX9_BD_BTDF	2	/* dir_btdf() */

/* BSDFDAT */
struct Ox9BsdfDat {
	unsigned int B;		/* the BSDF in params.words */
	int mode;			/* OX9_BD_* for direct() */
	int passes;			/* direct() passes: a second one, dir_btdf(), from rop + offset */
	float3 offset;
	float3 pnorm;
	double vray[3];
	double sr_vpsa[2];
	float toloc[3][3], fromloc[3][3];
	float thick;
	float3 cthru, rdiff, tdiff, runsamp, tunsamp;
	float3 pcol;		/* r->pcol */
	float rweight;		/* r->rweight */
	float rod;			/* r->rod */
};

static __device__ bool ox9MapF(double *res, const float m[3][3], const double *in)
{
	double t[3];
	for (int i = 0; i < 3; i++)
		t[i] = m[i][0] * in[0] + m[i][1] * in[1] + m[i][2] * in[2];
	if (ox9Normalize3(t) == 0)
		return false;
	res[0] = t[0]; res[1] = t[1]; res[2] = t[2];
	return true;
}

/* bsdf_jitter() */
static __device__ void ox9BsdfJitter(double *vres, const Ox9BsdfDat &nd, double sr_psa, Ox9Rng &rng)
{
	vres[0] = nd.vray[0]; vres[1] = nd.vray[1]; vres[2] = nd.vray[2];
	if (params.specjitter < 1.f)
		sr_psa *= params.specjitter;
	if (sr_psa <= OX9_FTINY)
		return;
	vres[0] += sr_psa * (.5 - rng.uniform());
	vres[1] += sr_psa * (.5 - rng.uniform());
	ox9Normalize3(vres);
}

/* direct_specular_OK() */
static __device__ __noinline__ bool ox9BsdfDirectSpecular(float3 &cval, const float3 &ldir, double omega, const Ox9BsdfDat &nd, Ox9Rng &rng)
{
	const unsigned int *W = params.words + nd.B;
	cval = f3(0.0f);
	double vsrc[3];
	const double ld[3] = { ldir.x, ldir.y, ldir.z };
	if (!ox9MapF(vsrc, nd.toloc, ld))
		return false;
	Ox9SDValue sv;
	switch ((vsrc[2] > 0) << 1 | (nd.vray[2] > 0)) {
	case 3:
		if (!W[OX9_BSDF_RF]) return false;
		sv = ox9SDLamb(W, OX9_BSDF_RLF);
		break;
	case 0:
		if (!W[OX9_BSDF_RB]) return false;
		sv = ox9SDLamb(W, OX9_BSDF_RLB);
		break;
	default:
		if (!W[OX9_BSDF_TF] && !W[OX9_BSDF_TB]) return false;
		sv = ox9SDLamb(W, OX9_BSDF_TL);
		break;
	}
	double diffY;
	float3 cdiff;
	if (sv.Y > OX9_FTINY) {
		sv.Y *= 1. / OX9_PI_D;
		sv.xyz = sv.xyz * (float)(1. / OX9_PI_D);
		diffY = sv.Y;
		cdiff = ox9SDrgb(W, sv);
	} else {
		diffY = 0;
		cdiff = f3(0.0f);
	}
	omega *= fabs(vsrc[2]);
	if (((vsrc[2] > 0) ^ (nd.vray[2] > 0)) && bright(nd.cthru) > OX9_FTINY) {	/* indirect over-counting */
		const double dx = vsrc[0] + nd.vray[0], dy = vsrc[1] + nd.vray[1];
		const unsigned int dfp = ox9SDtdf(W, nd.rod > 0);
		const double mps = ox9Wf(W, dfp);
		if (dx * dx + dy * dy <= (2.5 * 4. / OX9_PI_D) * (omega + mps + 2. * sqrt(omega * mps)))
			return false;
	}
	double tomega;
	if (!ox9SDsize(W, &tomega, nd.vray, vsrc, OX9_SDqueryMin))
		return false;
	double sf = params.specjitter * nd.rweight;
	int nsamp;
	if (tomega <= 0)
		nsamp = 1;
	else if (25. * tomega <= omega)
		nsamp = (int)(100. * sf + .5);
	else
		nsamp = (int)(4. * sf * omega / tomega + .5);
	nsamp += !nsamp;
	sf = sqrt(omega);
	const double tsr = sqrt(tomega);
	double wtot = 0;
	for (int i = nsamp; i--; ) {
		double vsmp[3] = { vsrc[0], vsrc[1], vsrc[2] }, vjit[3];
		if (nsamp > 1) {
			double sd[2];
			ox9SDmultiSamp2(sd, (i + rng.uniform()) / (double)nsamp, rng);
			vsmp[0] += (sd[0] - .5) * sf;
			vsmp[1] += (sd[1] - .5) * sf;
			ox9Normalize3(vsmp);
		}
		ox9BsdfJitter(vjit, nd, tsr, rng);
		sv = ox9SDeval(W, vjit, vsmp);
		if (sv.Y - diffY <= OX9_FTINY)
			continue;	/* no specular part */
		double tomega2;
		if (!ox9SDsize(W, &tomega2, vjit, vsmp, OX9_SDqueryMin))
			return false;
		if (tomega2 < .12 * tomega)
			continue;	/* not safe to include */
		float3 csmp = ox9SDrgb(W, sv);
		if (sf < 2.5 * tsr) {	/* weight by Y for small sources */
			csmp = csmp * (float)sv.Y;
			wtot += sv.Y;
		} else
			wtot += 1.;
		cval += csmp;
	}
	if (wtot <= OX9_FTINY)
		return false;
	cval = cval * (float)(1. / wtot);
	if (diffY > OX9_FTINY)		/* subtract diffuse contribution */
		cval = f3(fmaxf(cval.x - cdiff.x, 0.0f), fmaxf(cval.y - cdiff.y, 0.0f), fmaxf(cval.z - cdiff.z, 0.0f));
	return true;
}

/* dir_bsdf(), dir_brdf() and dir_btdf() */
static __device__ __noinline__ float3 ox9DirBsdf(const Ox9BsdfDat &np, const float3 &ldir, float omega, Ox9Rng &rng,
	bool pmskip)
{
	float3 cval = f3(0.0f), ctmp;
	const float ldot = dot(np.pnorm, ldir);
	if (np.mode == OX9_BD_BSDF) {
		if ((-OX9_FTINY <= ldot) & (ldot <= OX9_FTINY))
			return cval;
	} else if (np.mode == OX9_BD_BRDF) {
		if (ldot <= OX9_FTINY)
			return cval;
	} else if (ldot >= -OX9_FTINY)
		return cval;
	if (ldot > 0 && bright(np.rdiff) > OX9_FTINY)		/* diffuse reflection */
		cval += np.rdiff * (ldot * omega * (1.0f / OX9_PI));
	if (ldot < 0 && bright(np.tdiff) > OX9_FTINY)		/* diffuse transmission */
		cval += np.tdiff * (-ldot * omega * (1.0f / OX9_PI));
	if (pmskip || !ox9BsdfDirectSpecular(ctmp, ldir, omega, np, rng))
		return cval;	/* (specular already in photon map) */
	if (ldot < 0)		/* pattern for specular transmission */
		cval += ctmp * np.pcol * (-ldot * omega);
	else
		cval += ctmp * (ldot * omega);
	return cval;
}

#define OX9_DIR_NONE	0
#define OX9_DIR_NORMAL	1	/* dirnorm() */
#define OX9_DIR_BRDF	2	/* dirbrdf() */
#define OX9_DIR_ANISO	3	/* diraniso() */
#define OX9_DIR_BSDF	4	/* dir_bsdf(), dir_brdf(), dir_btdf() */
#define OX9_DIR_SCATTER	5	/* srcscatter(): one sample per source of the ray's mists */
#define OX9_DIR_ASHIK	6	/* dirashik() */

/* srcscatter() at one sample position along the ray. */
struct Ox9ScatDat {
	float3 k;		/* cext * albedo * extinction to the sample * rot / (4 pi nsamps) */
	float len;		/* the ray's length */
	int nsamps;
};
struct Ox9DirDat {
	int kind;
	union {
		Ox9NormDat n;
		Ox9BrdfDat b;
		Ox9AnisoDat a;
		Ox9BsdfDat d;
		Ox9ScatDat sc;
		Ox9AshikDat as;
	};
};

/* The coefficient of a source sample. */
static __device__ __noinline__ float3 ox9DirCoef(const Ox9DirDat &d, const Ox9Ray &r, const Ox9Surf &s, const float3 &ldir, float dom,
	Ox9Rng &rng)
{
	const bool pm = ox9AmbRayInPmap(r);
	switch (d.kind) {
	case OX9_DIR_NORMAL: return ox9DirNorm(d.n, r.dir, ldir, dom, pm);
	case OX9_DIR_BRDF: return ox9DirBrdf(d.b, r, s, ldir, dom, pm);
	case OX9_DIR_ANISO: return ox9DirAniso(d.a, r, ldir, dom, pm);
	case OX9_DIR_BSDF: return ox9DirBsdf(d.d, ldir, dom, rng, pm);
	case OX9_DIR_ASHIK: return ox9DirAshik(d.as, r, ldir, dom, pm);
	case OX9_DIR_SCATTER: {
		float p = 1.0f;		/* P(theta) */
		if (r.gecc > OX9_FTINY) {
			const float g = r.gecc;
			const float d = 1.0f + g * g - 2.0f * g * dot(r.dir, ldir);
			p = (1.0f - g * g) / (d * sqrtf(d));
		}
		return d.sc.k * (p * dom);
	}
	default: return f3(0.0f);
	}
}

/* direct(): queue a shadow ray for every source sample with a nonzero coefficient. */
static __device__ void ox9Direct(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9DirDat &nd)
{
	if (params.amb_collect)
		return;		/* only finding where records are missing */
	const bool scatter = nd.kind == OX9_DIR_SCATTER;	/* srcscatter(): no srcskip(), nopart() */
	for (int sn = 0; sn < params.source_count; sn++) {
		const Ox9Source &src = params.sources[sn];
		if (scatter) {
			if (!(src.mist & r.mist))
				continue;	/* not in r->slights */
		} else {			/* srcskip() */
			if (src.sflags & OX9_SSKIP)
				continue;
			if ((src.sflags & (OX9_SPROX | OX9_SDISTANT)) == OX9_SPROX) {
				const float3 dv = s.rop - src.sloc;
				const float lim = src.prox + src.srad;
				if (dot(dv, dv) > lim * lim)
					continue;
			}
		}
		Ox9PartIter it;
		Ox9Part part;
		ox9PartBegin(it, sn, r, s.rop, scatter);
		int np = 0;		/* leaf count (si->np) */
		while (ox9PartNext(it, s.rop, part))
			np++;
		ox9PartRewind(it);
		while (ox9PartNext(it, s.rop, part)) {
			float3 ldir;
			float dom;
			if (!ox9SourceSample(T, sn, part, np, s.rop, ldir, dom))
				continue;
			const float3 coef = ox9DirCoef(nd, r, s, ldir, dom, T.rng);
			if (intens(coef) <= 0.0f)
				continue;
			Ox9Ray sr;
			sr.org = s.rop;
			sr.dir = ldir;
			sr.coef = r.coef * coef;
			sr.weight = scatter ? 1.0f : r.weight;	/* srcscatter(): srcray() with no parent */
			sr.rmax = 0.0f;
			sr.dist = r.dist + s.rot;
			sr.crtype = scatter ? OX9_SHADOW : r.crtype | OX9_SHADOW;
			sr.rtype = OX9_SHADOW;
			sr.rlvl = scatter ? 0 : r.rlvl + 1;
			sr.rsrc = sn;
			sr.lengthen = 0;
			sr.adepth = r.adepth;
			sr.kind = OX9_RAY;
			sr.sbase = sr.dist;
			sr.cext = r.cext;
			sr.albedo = r.albedo;
			sr.gecc = r.gecc;
			sr.mist = r.mist;
			sr.clip = r.clip;
			sr.mstate = r.mstate == OX9_M_MIRROR ? OX9_M_MIRROR : OX9_M_NONE;
			if (!scatter && ox9ExtinctEstimate(r.cext, s.rot) <= 0.0f)
				continue;	/* rayorigin() fails */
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
	const float delta_r2 = fmaxf(2.0f - 2.0f * d, 0.0f);	/* d can pass 1 by an ulp */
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
	h.rtype = r.rtype;
	h.rlvl = r.rlvl;
	h.rsrc = -1;
	h.lengthen = 0;
	h.adepth = r.adepth + 1;
	h.sbase = r.sbase;
	h.cext = r.cext;
	h.albedo = r.albedo;
	h.gecc = r.gecc;
	h.mist = r.mist;
	h.clip = r.clip;
	h.mstate = r.mstate == OX9_M_MIRROR ? OX9_M_MIRROR : OX9_M_NONE;
	h.weight *= ox9ExtinctEstimate(r.cext, s.rot);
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
		ox9AddValue(T, e.mstate, e.coef * (v * (1.0f / wsum)));
		return;
	}
	if (!ox9AmbSpawnable(e)) {	/* hemisphere sampling would fail: dumbamb */
		ox9AddValue(T, e.mstate, e.coef * params.ambval);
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
	ox9SurfClear(s);
	ox9PushHemi(T, e, s, e.dir, e.coef * (1.0f / (float)(n * n)), n, e.weight * OX9_AVGREFL);
}

/* ---- Photon maps (pmapkdt.c, pmutil.c, pmapamb.c) ---- */

struct Ox9PhotonQ {
	float d2;
	int idx;
};

/* kdT_FindNearest() (k > 0: the k nearest photons, a max-heap in sq, as
 * many as found returned) or kdT_Find1Nearest() (k == 0: the nearest, its
 * index returned, -1 for none), walked in the same order without recursion.
 * Photons whose normal faces away from nrm are skipped, with Radiance's
 * random tolerance. */
static __device__ __noinline__ int ox9FindPhotons(const Ox9PhotonMap &pm, const float3 &pos, const float3 &nrm,
	Ox9Rng &rng, int k, Ox9PhotonQ *sq, float &maxDist2)
{
	struct Frame { unsigned int node; float d; int phase; } stack[40];
	const unsigned int n = pm.count;
	int sp = 0, tail = 0, best = -1;
	stack[sp++] = { 1u, 0.0f, 0 };
	while (sp > 0) {
		Frame &f = stack[sp - 1];
		const Ox9Photon &p = pm.photons[f.node - 1];
		if (f.phase == 0) {			/* near side first */
			const int discr = (p.bits >> 24) & 3;
			f.d = (discr == 0 ? pos.x - p.pos.x : discr == 1 ? pos.y - p.pos.y : pos.z - p.pos.z);
			f.phase = 1;
			const unsigned int c = f.node << 1;
			if (f.d < 0.0f ? c <= n : c < n)
				stack[sp++] = { f.d < 0.0f ? c : c + 1, 0.0f, 0 };
			continue;
		}
		if (f.phase == 1) {			/* far side if within the search radius */
			f.phase = 2;
			const unsigned int c = f.node << 1;
			if (f.d * f.d < maxDist2 && (f.d < 0.0f ? c < n : c <= n))
				stack[sp++] = { f.d < 0.0f ? c + 1 : c, 0.0f, 0 };
			continue;
		}
		const int idx = (int)f.node - 1;	/* this photon */
		sp--;
		const float ndot = nrm.x * (float)(signed char)(p.bits & 0xff) +
			nrm.y * (float)(signed char)((p.bits >> 8) & 0xff) + nrm.z * (float)(signed char)((p.bits >> 16) & 0xff);
		const float3 dv = pos - p.pos;
		const float d2 = dot(dv, dv);
		if (k == 0) {
			if (d2 < maxDist2 && ndot > 0.02f * 127.0f * rng.uniform()) {
				maxDist2 = d2;
				best = idx;
			}
			continue;
		}
		if (ndot <= 0.02f * 127.0f * rng.uniform())
			continue;		/* normal faces away */
		if (!(d2 < maxDist2))
			continue;
		int i, j;
		if (tail < k) {		/* queue not full: append and restore the heap */
			i = ++tail;
			while (i > 1 && sq[(i >> 1) - 1].d2 <= d2) {
				sq[i - 1] = sq[(i >> 1) - 1];
				i >>= 1;
			}
			sq[--i] = { d2, idx };
			if (tail >= k)
				maxDist2 = sq[0].d2;
		} else {			/* full: replace the furthest */
			i = 1;
			while (i <= k >> 1) {
				j = i << 1;
				if (j < k && sq[j - 1].d2 < sq[j].d2)
					j++;
				if (d2 >= sq[j - 1].d2)
					break;
				sq[i - 1] = sq[j - 1];
				i = j;
			}
			sq[--i] = { d2, idx };
			maxDist2 = sq[0].d2;
		}
	}
	return k == 0 ? best : tail;
}

/* photonDensity() without bias compensation, or photonPreCompDensity():
 * irradiance (over pi) at pos with surface normal nrm. */
static __device__ __noinline__ float3 ox9PhotonIrrad(const Ox9PhotonMap &pm, const float3 &pos, const float3 &nrm, Ox9Rng &rng)
{
	float3 irrad = f3(0.0f);
	if (!pm.photons || !pm.count)
		return irrad;
	if (pm.type == OX9_PMAP_PRECOMP) {	/* find1Photon() */
		float maxDist2 = params.pmap_cusize;
		const int i = ox9FindPhotons(pm, pos, nrm, rng, 0, NULL, maxDist2);
		return i >= 0 ? pm.photons[i].flux : irrad;
	}
	Ox9PhotonQ sq[OX9_PMAP_QMAX];
	float maxDist2 = pm.maxdist2;
	const int tail = ox9FindPhotons(pm, pos, nrm, rng, pm.qlen, sq, maxDist2);
	if (tail < 2)
		return irrad;	/* need at least 2 photons */
	float r2 = tail > 2 ? fmaxf(sq[1].d2, sq[2].d2) : sq[1].d2;
	r2 = 0.25f * (maxDist2 + r2 + 2.0f * sqrtf(maxDist2 * r2));	/* between the furthest two */
	for (int i = 1; i < tail; i++)	/* skip the extra photon */
		irrad += pm.photons[sq[i].idx].flux;
	return irrad * (1.0f / (OX9_PI * OX9_PI * r2));
}

/* multambient(): add the ambient value times acol, from the irradiance
 * cache (-aa > 0), from a sampled hemisphere (doambient() without storage,
 * -aa 0) or from -av (dumbamb). A hemisphere is pushed as one stack entry;
 * ox9AmbientSample() spawns its rays. */
static __device__ void ox9Ambient(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, float3 acol, float3 normal)
{
	if (params.pmap_amb.photons && ((r.adepth > 0) | (params.ambounce < 0))) {	/* ambPmap() */
		ox9AddValue(T, r.mstate, r.coef * acol * ox9PhotonIrrad(params.pmap_amb, s.rop, s.ron, T.rng));
		return;
	}
	if (params.pmap_caustic.photons && ((r.adepth == 0) | !params.pmap_amb.photons))	/* ambPmapCaustic() */
		ox9AddValue(T, r.mstate, r.coef * acol * ox9PhotonIrrad(params.pmap_caustic, s.rop, s.ron, T.rng));
	if ((params.ambdiv > 0) & (r.adepth < params.ambounce) &&
			!(s.obj >= 0 && (params.objects[s.obj].flags & OX9_OF_AMBEXCL)) &&
			bright(acol) > OX9_FTINY) {
		if (params.ambacc > OX9_FTINY) {	/* look up the cache later, from the loop */
			Ox9Ray e = r;
			e.kind = OX9_LOOKUP;
			e.mstate = r.mstate == OX9_M_MIRROR ? OX9_M_MIRROR : OX9_M_NONE;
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
	ox9AddValue(T, r.mstate, r.coef * acol * params.ambval);	/* dumbamb */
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
	ox9SurfClear(s);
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
			ox9AddValue(T, h.mstate, h.coef * (float)(h.ns * h.ns) * params.ambval);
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
static __device__ __noinline__ void ox9GaussSamp(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9NormDat &np)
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
static __device__ __noinline__ bool ox9NormalBegin(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9NormDat &nd)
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
	nd.tchain = -1;
	nd.mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol;
	nd.specfl = 0;
	nd.alpha2 = m.arg[4] * m.arg[4];
	if (nd.alpha2 <= OX9_FTINY)
		nd.specfl |= OX9_SP_PURE;
	const bool hastexture = ox9HasTexture(s);
	if (hastexture)
		nd.pdot = ox9RayNormal(nd.pnorm, s, r.dir);
	else {
		nd.pnorm = s.ron;
		nd.pdot = s.rod;
	}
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
			if (hastexture && !(r.crtype & (OX9_SHADOW | OX9_AMBIENT))) {	/* perturb */
				const float3 d = r.dir - s.pert;
				if (dot(d, s.ron) < -OX9_FTINY) {
					nd.prdir = d;
					normalizeLen(nd.prdir);
				}
			}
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
			if (nd.tspec >= 1.0f - OX9_FTINY) {	/* completely transparent */
				c.mstate = ox9ChainChild(r.mstate);
				nd.tchain = T.sp;
			}
			ox9Push(T, c);
		}
	}
	return !shadow;
}

/* m_normal(): plastic, metal and trans. */
static __device__ __noinline__ void ox9ShadeNormal(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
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
		if (ox9HasTexture(s) && dot(nd.vrefl, s.ron) <= OX9_FTINY)	/* penetration? */
			nd.vrefl = r.dir + s.ron * (2.0f * s.rod);
		normalizeLen(nd.vrefl);
	} else
		nd.scolor = f3(0.0f);
	if ((nd.specfl & (OX9_SP_REFL | OX9_SP_PURE | OX9_SP_RBLT)) == (OX9_SP_REFL | OX9_SP_PURE)) {
		Ox9Ray c;
		if (ox9Spawn(T, r, s, OX9_REFLECTED, &nd.scolor, c)) {
			c.dir = nd.vrefl;
			c.mstate = ox9MirrorChild(r.mstate);
			if (nd.tchain >= 0 && nd.tchain < T.sp && r.mstate == OX9_M_CHAIN)
				T.stack[nd.tchain].mstate = OX9_M_NONE;	/* mcol is the reflection's */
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
		ox9Ambient(T, r, s, ctmp, ox9HasTexture(s) ? nd.pnorm : s.ron);
	}
	if (nd.tdiff > OX9_FTINY)		/* ambient from other side */
		ox9Ambient(T, r, s, nd.mcolor * ((nd.specfl & OX9_SP_TBLT) ? nd.trans : nd.tdiff),
			ox9HasTexture(s) ? -nd.pnorm : -s.ron);
	dd.kind = OX9_DIR_NORMAL;
	dd.n = nd;
}

/* m_glass(): thin glass. arg[3] holds the refractive index. */
static __device__ __noinline__ void ox9ShadeGlass(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	if (ox9AmbRayInPmap(r))
		return;		/* refracted ambient ray accounted for in photon map */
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
	const float3 pcol = s.pcol;
	if (s.rod < 0.0f)
		ox9Flip(s);
	const bool hastexture = ox9HasTexture(s);
	float3 pnorm = s.ron;
	float pdot = s.rod;
	if (hastexture)
		pdot = ox9RayNormal(pnorm, s, r.dir);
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
			if (hastexture && !(r.crtype & (OX9_SHADOW | OX9_AMBIENT))) {
				c.dir = r.dir + s.pert * (2.0f * (1.0f - rindex));
				if (normalizeLen(c.dir) == 0.0f)
					c.dir = r.dir;
				c.lengthen = 0;		/* rxt is only lengthened without a texture */
			}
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
		c.mstate = ox9MirrorChild(r.mstate);
		ox9Push(T, c);
	}
}

/* m_mirror(): mirror, including relays to virtual sources. */
/* Returns the alternate material to shade with instead, or -1 when done. */
/* m_direct(): prism1 and prism2 send the ray on in the direction(s) their
 * function gives; a ray aimed at a virtual source only for that source's
 * projection. func returns coefficient and direction per projection. */
static __device__ __noinline__ void ox9ShadeDirect(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
{
	const Ox9Source *src = r.rsrc >= 0 ? &params.sources[r.rsrc] : NULL;
	if (src && src->obj != s.obj)
		return;		/* got the wrong guy */
	const Ox9Function &f = params.functions[m.func];
	Ox9CalcRay c;
	ox9CalcSurf(c, r, s);
	ox9CalcXf(c, f, s.inst);
	if (src) {		/* DxA, DyA, DzA: towards the source aimed at next */
		const Ox9Source &sp = params.sources[src->next];
		float3 d = sp.sloc;
		if (!(sp.sflags & OX9_SDISTANT)) {
			d = sp.sloc - s.rop;
			normalizeLen(d);
		}
		const double *x = c.xf;
		c.da = f3((float)((d.x * x[0] + d.y * x[3] + d.z * x[6]) / c.sca),
			(float)((d.x * x[1] + d.y * x[4] + d.z * x[7]) / c.sca),
			(float)((d.x * x[2] + d.y * x[5] + d.z * x[8]) / c.sca));
	}
	double v[8];
	if (ox9CalcStatus(ox9CalcRun(params.func_code, f.entry, c, NULL, v, NULL)) != OX9_CALC_OK)
		return;		/* "compute error" */
	const Ox9Instance &inst = params.instances[s.inst];
	for (int n = 0; n < 2; n++) {
		if (n == 0 ? !(m.type == OX9_MAT_DIRECT1 || !src || src->pn == 0) :
				!(m.type == OX9_MAT_DIRECT2 && (!src || src->pn == 1)))
			continue;
		const float3 coef = f3((float)v[4 * n]);
		Ox9Ray nr;
		if (!ox9Spawn(T, r, s, OX9_TRANS, &coef, nr))
			continue;
		double w[3], u[3];
		for (int j = 0; j < 3; j++)		/* multv3(rdir, rdir, mf->fxp->xfm) */
			w[j] = v[4 * n + 1] * f.fxf[j] + v[4 * n + 2] * f.fxf[3 + j] + v[4 * n + 3] * f.fxf[6 + j];
		if (inst.has_xf) {				/* multv3(rdir, rdir, r->rox->f.xfm) */
			for (int j = 0; j < 3; j++)
				u[j] = w[0] * inst.fxf[j] + w[1] * inst.fxf[3 + j] + w[2] * inst.fxf[6 + j];
			w[0] = u[0], w[1] = u[1], w[2] = u[2];
		}
		nr.dir = f3((float)w[0], (float)w[1], (float)w[2]);
		if (normalizeLen(nr.dir) == 0.0f)
			continue;	/* "compute error" */
		if (src)
			nr.rsrc = src->next;
		nr.lengthen = r.lengthen && s.flat;
		ox9Push(T, nr);
	}
}

static __device__ __noinline__ int ox9ShadeMirror(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m)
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
	const float3 mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol;
	Ox9Ray c;
	const bool ok = ox9Spawn(T, r, s, OX9_REFLECTED, &mcolor, c);
	if (src) {
		if (!ok)	/* only an expired weight stops a shadow ray */
			return -1;
		c.rsrc = src->next;	/* source we're aiming for next */
		c.dir = r.dir + s.ron * (2.0f * s.rod);	/* ignore textures */
	} else {
		if (!ok)
			return -1;
		bool rpure = true;
		if (!(r.crtype & OX9_AMBIENT) && ox9HasTexture(s)) {
			float3 pnorm;
			const float pdot = ox9RayNormal(pnorm, s, r.dir);
			c.dir = r.dir + pnorm * (2.0f * pdot);
			rpure = false;
		}
		if (rpure || dot(c.dir, s.ron) <= OX9_FTINY)	/* check for penetration */
			c.dir = r.dir + s.ron * (2.0f * s.rod);
	}
	normalizeLen(c.dir);
	c.mstate = ox9MirrorChild(r.mstate);
	ox9Push(T, c);
	return -1;
}

/* rayshade() for one material, with the -i irradiance hack (raytirrad()).
 * A mixture of materials (raymixture()) shades both with scaled
 * coefficients; they wait in a short list, as OptiX forbids recursion. */
/* m_brdf2(): plasfunc, metfunc and transfunc. Shadow rays never get here
 * (they are always blocked). */
static __device__ __noinline__ void ox9ShadeBrdf2(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
{
	if (s.rod < 0.0f) {		/* back side */
		if (!params.backvis) {
			ox9RayTrans(T, r, s);
			return;
		}
		ox9Flip(s);
	}
	Ox9BrdfDat nd;
	nd.type = m.type;
	nd.func = m.func;
	nd.func2 = m.func2;
	nd.data = m.data;
	nd.rspec = m.arg[3];
	if ((m.type == OX9_MAT_TFUNC) | (m.type == OX9_MAT_TDATA)) {
		nd.trans = m.arg[4] * (1.0f - nd.rspec);
		nd.tspec = nd.trans * m.arg[5];
	} else
		nd.tspec = nd.trans = 0.0f;
	const float tdiff = nd.trans - nd.tspec;
	const float rdiff = 1.0f - nd.trans - nd.rspec;
	nd.pdot = ox9RayNormal(nd.pnorm, s, r.dir);
	nd.mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol;
	nd.rdiff = nd.mcolor * rdiff;
	nd.tdiff = nd.mcolor * tdiff;
	if (nd.trans < 1.0f - OX9_FTINY)	/* ambient, modified by the material color */
		ox9Ambient(T, r, s, nd.mcolor * (1.0f - nd.trans), nd.pnorm);
	if (nd.trans > OX9_FTINY)			/* from the other side */
		ox9Ambient(T, r, s, nd.mcolor * nd.trans, -nd.pnorm);
	dd.kind = OX9_DIR_BRDF;
	dd.b = nd;
}

/* m_brdf(): BRTDfunc. Shadow rays take the transmitted ray only. */
template <bool SHADOW>
static __device__ __noinline__ void ox9ShadeBrtdf(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
{
	Ox9BrdfDat nd;
	nd.type = m.type;
	nd.func = m.func3;
	nd.func2 = -1;
	nd.data = -1;
	nd.rspec = nd.tspec = 1.0f;		/* dummy values */
	nd.trans = 0.5f;
	float3 rdiff = s.rod > 0.0f ? f3(m.arg[0], m.arg[1], m.arg[2]) : f3(m.arg[3], m.arg[4], m.arg[5]);
	float3 tdiff = f3(m.arg[6], m.arg[7], m.arg[8]);
	const bool hastexture = ox9HasTexture(s);
	if (hastexture)
		nd.pdot = ox9RayNormal(nd.pnorm, s, r.dir);
	else {
		nd.pnorm = s.ron;
		nd.pdot = s.rod;
	}
	const bool hitfront = s.rod >= 0.0f;
	if (!hitfront) {			/* orient perturbed values */
		nd.pdot = -nd.pdot;
		nd.pnorm = -nd.pnorm;
		s.pert = -s.pert;
	}
	nd.mcolor = s.pcol;
	nd.rdiff = rdiff * nd.mcolor;
	nd.tdiff = tdiff * nd.mcolor;
	const bool hasrefl = bright(nd.rdiff) > OX9_FTINY;
	const bool hastrans = bright(nd.tdiff) > OX9_FTINY;
	double out[3];
	Ox9Ray c;
						/* transmitted ray */
	if (ox9EvalBrdf(m.func2, r, s, nd.pnorm, nd.pdot, nd.mcolor, out) == OX9_CALC_OK) {
		const float3 ctmp = f3((float)out[0], (float)out[1], (float)out[2]);
		if (ox9Spawn(T, r, s, OX9_TRANS, &ctmp, c)) {
			const bool straight = !hastexture || (r.crtype & (OX9_SHADOW | OX9_AMBIENT));
			c.dir = r.dir;
			if (!straight) {		/* perturb direction */
				c.dir = r.dir - s.pert;
				if (normalizeLen(c.dir) == 0.0f)
					c.dir = r.dir;	/* "illegal perturbation" */
			}
			c.lengthen = r.lengthen && straight && nd.tspec > bright(nd.tdiff) + bright(nd.rdiff);
			ox9Push(T, c);
		}
	}
	if constexpr (!SHADOW) {
						/* reflected ray */
		if (ox9EvalBrdf(m.func, r, s, nd.pnorm, nd.pdot, nd.mcolor, out) == OX9_CALC_OK) {
			const float3 ctmp = f3((float)out[0], (float)out[1], (float)out[2]);
			if (ox9Spawn(T, r, s, OX9_REFLECTED, &ctmp, c)) {
				c.dir = r.dir + nd.pnorm * (2.0f * nd.pdot);
				normalizeLen(c.dir);
				c.mstate = ox9MirrorChild(r.mstate);
				ox9Push(T, c);
			}
		}
		if (hasrefl)
			ox9Ambient(T, r, s, nd.rdiff, nd.pnorm);
		if (hastrans)
			ox9Ambient(T, r, s, nd.tdiff, -nd.pnorm);
		if (hasrefl | hastrans || (m.flags & OX9_MF_BRTDIR)) {
			dd.kind = OX9_DIR_BRDF;
			dd.b = nd;
		}
	}
}

/* agaussamp(): sample the anisotropic Gaussian. */
static __device__ __noinline__ void ox9AnisoSamp(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9AnisoDat &np)
{
	Ox9Ray sr;
	for (int pass = 0; pass < 2; pass++) {
		const bool refl = pass == 0;
		if (refl ? (np.specfl & (OX9_SP_REFL | OX9_SP_RBLT)) != OX9_SP_REFL
				: (np.specfl & (OX9_SP_TRAN | OX9_SP_TBLT)) != OX9_SP_TRAN)
			continue;
		const float3 coef = refl ? np.scolor : np.mcolor * np.tspec;
		if (!ox9Spawn(T, r, s, OX9_SPECULAR, &coef, sr))
			continue;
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
			float cosp = cosf(d) * np.u_alpha, sinp = sinf(d) * np.v_alpha;
			d = 1.0f / sqrtf(cosp * cosp + sinp * sinp);
			cosp *= d;
			sinp *= d;
			if ((0.0f <= params.specjitter) & (params.specjitter < 1.0f))
				rv1 = 1.0f - params.specjitter * rv1;
			if (rv1 <= OX9_FTINY)
				d = 1.0f;
			else
				d = sqrtf(-logf(rv1) / (cosp * cosp / (np.u_alpha * np.u_alpha) +
					sinp * sinp / (np.v_alpha * np.v_alpha)));
			const float3 off = (np.u * cosp + np.v * sinp) * d;
			float3 dir;
			if (refl) {
				const float3 h = np.pnorm + off;
				d = -2.0f * dot(h, r.dir) / (1.0f + d * d);
				dir = r.dir + h * d;
				if ((d = dot(dir, s.ron)) <= OX9_FTINY)
					continue;	/* sample rejection test */
				wts[nstaken] = nstarget > 1 ? 2.0f / (1.0f + s.rod / d) : 1.0f;	/* W-G-M-D adjustment */
			} else {
				dir = np.prdir + off;
				if (dot(dir, s.ron) >= -OX9_FTINY)
					continue;
				wts[nstaken] = 1.0f;
			}
			normalizeLen(dir);
			dirs[nstaken++] = dir;
		}
		const float scale = refl && nstarget > 1 ? (float)nstarget / ntrials : 1.0f;
		for (int i = 0; i < nstaken; i++) {
			Ox9Ray c = sr;
			c.dir = dirs[i];
			c.coef = sr.coef * (wts[i] * scale);
			ox9Push(T, c);
		}
	}
}

/* m_aniso(): plastic2, metal2 and trans2. Shadow rays never get here. */
static __device__ __noinline__ void ox9ShadeAniso(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
{
	if (s.rod < 0.0f) {		/* back side */
		if (!params.backvis) {
			ox9RayTrans(T, r, s);
			return;
		}
		ox9Flip(s);
	}
	Ox9AnisoDat nd;
	nd.specfl = 0;
	nd.u_alpha = m.arg[4];
	nd.v_alpha = m.arg[5];
	nd.pdot = ox9RayNormal(nd.pnorm, s, r.dir);
	if (nd.pdot < 0.001f)
		nd.pdot = 0.001f;		/* non-zero for diraniso() */
	nd.mcolor = f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol;
	nd.scolor = f3(0.0f);
	if ((nd.rspec = m.arg[3]) > OX9_FTINY) {
		nd.specfl |= OX9_SP_REFL;
		nd.scolor = (m.type == OX9_MAT_METAL2 ? nd.mcolor : f3(1.0f)) * nd.rspec;
		if (params.specthresh >= nd.rspec - OX9_FTINY)
			nd.specfl |= OX9_SP_RBLT;
	}
	nd.prdir = r.dir;
	if (m.type == OX9_MAT_TRANS2) {
		nd.trans = m.arg[6] * (1.0f - nd.rspec);
		nd.tspec = nd.trans * m.arg[7];
		nd.tdiff = nd.trans - nd.tspec;
		if (nd.tspec > OX9_FTINY) {
			nd.specfl |= OX9_SP_TRAN;
			if (params.specthresh >= nd.tspec - OX9_FTINY)
				nd.specfl |= OX9_SP_TBLT;
			if (ox9HasTexture(s)) {		/* perturb */
				const float3 d = r.dir - s.pert;
				if (dot(d, s.ron) < -OX9_FTINY) {
					nd.prdir = d;
					normalizeLen(nd.prdir);
				}
			}
		}
	} else
		nd.tdiff = nd.tspec = nd.trans = 0.0f;
	nd.rdiff = 1.0f - nd.trans - nd.rspec;
	if (s.flat)
		nd.specfl |= OX9_SP_FLAT;
						/* getacoords() */
	double uv[3];
	if (ox9EvalFunc(m.func, r, s, uv) == OX9_CALC_OK) {
		const Ox9Function &f = params.functions[m.func];
		double w[3];
		for (int j = 0; j < 3; j++)		/* multv3(u, u, mf->fxp->xfm) */
			w[j] = uv[0] * f.fxf[j] + uv[1] * f.fxf[3 + j] + uv[2] * f.fxf[6 + j];
		nd.u = f3((float)w[0], (float)w[1], (float)w[2]);
	} else
		nd.u = f3(0.0f);
	nd.v = cross(nd.pnorm, nd.u);
	if (normalizeLen(nd.v) == 0.0f) {	/* "illegal orientation vector": punt */
		nd.u = ox9PerpendicularRandom(T.rng, nd.pnorm);
		nd.v = cross(nd.pnorm, nd.u);
		nd.u_alpha = nd.v_alpha = sqrtf(0.5f * (nd.u_alpha * nd.u_alpha + nd.v_alpha * nd.v_alpha));
	} else
		nd.u = cross(nd.v, nd.pnorm);
	if (nd.specfl & (OX9_SP_REFL | OX9_SP_TRAN))
		ox9AnisoSamp(T, r, s, nd);
	if (nd.rdiff > OX9_FTINY) {		/* ambient from this side */
		float3 ctmp = nd.mcolor * nd.rdiff;
		if (nd.specfl & OX9_SP_RBLT)
			ctmp += nd.scolor;
		ox9Ambient(T, r, s, ctmp, nd.pnorm);
	}
	if (nd.tdiff > OX9_FTINY)		/* ambient from the other side */
		ox9Ambient(T, r, s, nd.mcolor * ((nd.specfl & OX9_SP_TBLT) ? nd.trans : nd.tdiff), -nd.pnorm);
	dd.kind = OX9_DIR_ANISO;
	dd.a = nd;
}

/* ashiksamp(): sample the Ashikhmin-Shirley specular lobe. */
static __device__ __noinline__ void ox9AshikSamp(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9AshikDat &np)
{
	Ox9Ray sr;
	if (!ox9Spawn(T, r, s, OX9_SPECULAR, &np.scolor, sr))
		return;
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
	const int maxiter = 10 * nstarget;	/* MAXITER */
	for (int nstaken = 0, ntrials = 0; nstaken < nstarget && ntrials < maxiter; ntrials++) {
		const float rv0 = T.rng.uniform(), rv1 = T.rng.uniform();
		const float d = 2.0f * OX9_PI * rv0;
		float cosph = sqrtf(np.v_power + 1.0f) * cosf(d);
		float sinph = sqrtf(np.u_power + 1.0f) * sinf(d);
		const float n = 1.0f / sqrtf(cosph * cosph + sinph * sinph);
		cosph *= n;
		sinph *= n;
		const float costh = powf(rv1, 1.0f / (np.u_power * cosph * cosph + np.v_power * sinph * sinph + 1.0f));
		if (costh <= OX9_FTINY)
			continue;
		const float sinth = sqrtf(1.0f - costh * costh);
		const float3 h = np.u * (cosph * sinth) + np.v * (sinph * sinth) + np.pnorm * costh;
		Ox9Ray c = sr;
		c.dir = r.dir + h * (-2.0f * dot(h, r.dir));
		if (dot(c.dir, s.ron) <= OX9_FTINY)
			continue;	/* sample rejection test */
		normalizeLen(c.dir);
		ox9Push(T, c);
		nstaken++;
	}
}

/* m_ashikhmin(): ashik2. Shadow rays never get here (it is opaque). */
static __device__ __noinline__ void ox9ShadeAshik(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
{
	if (s.rod < 0.0f) {		/* back side */
		if (!params.backvis) {
			ox9RayTrans(T, r, s);
			return;
		}
		ox9Flip(s);
	}
	Ox9AshikDat nd;
	nd.mcolor = f3(m.arg[0], m.arg[1], m.arg[2]);
	nd.scolor = f3(m.arg[3], m.arg[4], m.arg[5]);
	nd.specfl = 0;
	nd.u_power = m.arg[6];
	nd.v_power = m.arg[7];
	nd.pdot = ox9RayNormal(nd.pnorm, s, r.dir);	/* perturb normal */
	if (nd.pdot < 0.001f)
		nd.pdot = 0.001f;		/* non-zero for dirashik() */
	nd.mcolor = nd.mcolor * s.pcol;	/* modify diffuse color */
	if (bright(nd.scolor) > OX9_FTINY) {	/* adjust specular color */
		nd.specfl |= OX9_SP_REFL;
		if (params.specthresh >= bright(nd.scolor) - OX9_FTINY)
			nd.specfl |= OX9_SP_RBLT;
		const float fres = ox9Schlick(nd.pdot);	/* Schlick's Fresnel approximation */
		nd.scolor = nd.scolor + (f3(1.0f) - nd.scolor) * fres;
	}
	if (s.flat)
		nd.specfl |= OX9_SP_FLAT;
						/* getacoords_as() */
	double uv[3];
	if (ox9EvalFunc(m.func, r, s, uv) == OX9_CALC_OK) {
		const Ox9Function &f = params.functions[m.func];
		double w[3];
		for (int j = 0; j < 3; j++)		/* multv3(u, u, mf->fxp->xfm) */
			w[j] = uv[0] * f.fxf[j] + uv[1] * f.fxf[3 + j] + uv[2] * f.fxf[6 + j];
		nd.u = f3((float)w[0], (float)w[1], (float)w[2]);
	} else
		nd.u = f3(0.0f);
	nd.v = cross(nd.pnorm, nd.u);
	if (normalizeLen(nd.v) == 0.0f) {	/* "bad orientation vector": punt */
		nd.u = ox9PerpendicularRandom(T.rng, nd.pnorm);
		nd.v = cross(nd.pnorm, nd.u);
		nd.u_power = nd.v_power = 2.0f / (1.0f / (nd.u_power + 1e-5f) + 1.0f / (nd.v_power + 1e-5f));
	} else
		nd.u = cross(nd.v, nd.pnorm);
	if ((nd.specfl & (OX9_SP_REFL | OX9_SP_RBLT)) == OX9_SP_REFL)
		ox9AshikSamp(T, r, s, nd);	/* specular sampling */
	if (bright(nd.mcolor) > OX9_FTINY) {	/* diffuse interreflection */
		float3 ctmp = nd.mcolor;
		if (nd.specfl & OX9_SP_RBLT)	/* add in specular as well */
			ctmp += nd.scolor;
		ox9Ambient(T, r, s, ctmp, nd.pnorm);
	}
	dd.kind = OX9_DIR_ASHIK;
	dd.as = nd;
}

/* Special log for extinction coefficients (dielectric.c mylog()). */
static __forceinline__ __device__ float ox9MyLog(float x)
{
	return x < 1e-40f ? -100.0f : x >= 1.0f ? 0.0f : logf(x);
}

/* m_dielectric(): dielectric and interface. r is the ray as shading sees it;
 * when self is set, this surface decides the medium r itself crossed, and r's
 * extinction over its path is applied here. (DISPERSE is not defined in the
 * CPU build either.) */
/* ---- BSDF and aBSDF (m_bsdf.c) ---- */

/* compute_through() */
static __device__ __noinline__ void ox9BsdfThrough(Ox9BsdfDat &nd, Ox9Rng &rng)
{
	const unsigned int *W = params.words + nd.B;
	const float dir2check[13][2] = { {0, 0}, {-0.8f, 0}, {0, 0.8f}, {0, -0.8f}, {0.8f, 0}, {-0.8f, 0.8f}, {-0.8f, -0.8f},
		{0.8f, 0.8f}, {0.8f, -0.8f}, {-1.6f, 0}, {0, 1.6f}, {0, -1.6f}, {1.6f, 0} };
	const double peak_over = 1.3 + .4 * rng.uniform();
	const unsigned int dfp = ox9SDtdf(W, nd.rod > 0);
	if (!dfp)
		return;
	if (bright(nd.pcol) <= OX9_FTINY)
		return;
	const double srchrad = sqrt((double)ox9Wf(W, dfp));
	float3 vpeak = f3(0.0f), vsum = f3(0.0f);
	double pdir[3] = { 0, 0, 0 };
	for (int i = 0; i < 13; i++) {
		double tdir[3] = { -nd.vray[0] + dir2check[i][0] * srchrad, -nd.vray[1] + dir2check[i][1] * srchrad, -nd.vray[2] };
		ox9Normalize3(tdir);
		const Ox9SDValue sv = ox9SDeval(W, tdir, nd.vray);
		const float3 vcol = ox9SDrgb(W, sv);
		vsum += vcol;
		if (sv.Y > bright(vpeak)) {
			vpeak = vcol;
			pdir[0] = tdir[0]; pdir[1] = tdir[1]; pdir[2] = tdir[2];
		}
	}
	if (pdir[2] == 0.0)
		return;
	double tomega;
	if (!ox9SDsize(W, &tomega, pdir, nd.vray, OX9_SDqueryMin))
		return;
	if (tomega > 1.5 * ox9Wf(W, dfp))
		return;		/* not really a peak? */
	if ((bright(vpeak) - ox9Wf(W, OX9_BSDF_TL + 3) * (1. / OX9_PI_D)) * tomega <= .001)
		return;		/* < 0.1% transmission */
	vsum = vsum - vpeak;
	if (peak_over * bright(vsum) >= 12 * bright(vpeak))
		return;		/* not peaky enough */
	nd.cthru = vpeak * (float)tomega * nd.pcol;
}

/* sample_sdcomp() */
static __device__ __noinline__ void ox9BsdfSampComp(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9BsdfDat &nd,
	unsigned int comp, bool xmit)
{
	const unsigned int *W = params.words + nd.B;
	const bool hasthru = xmit && !(r.crtype & (OX9_SPECULAR | OX9_AMBIENT)) && bright(nd.cthru) > OX9_FTINY;
	int nstarget = 1;
	if (params.specjitter > 1.5f) {
		nstarget = (int)(params.specjitter * r.weight + .5f);
		nstarget += !nstarget;
	}
	for (int n = 0; n < nstarget; n++) {
		double xrand;
		if (nstarget == 1) {
			xrand = T.rng.uniform();
			if (params.specjitter < 1.f)
				xrand = .5 + params.specjitter * (xrand - .5);
		} else
			xrand = (n + T.rng.uniform()) / (double)nstarget;
		double vsmp[3], vinc[3];
		ox9BsdfJitter(vsmp, nd, nd.sr_vpsa[0], T.rng);
		vinc[0] = vsmp[0]; vinc[1] = vsmp[1]; vinc[2] = vsmp[2];
		Ox9SDValue bsv = ox9SDsampComp(W, comp, vsmp, xrand, T.rng);
		if (bsv.Y <= OX9_FTINY) {
			if ((vsmp[0] == 0.0) & (vsmp[1] == 0.0) & (vsmp[2] == 0.0))
				break;		/* zero component */
			continue;		/* a sample of weight 0 */
		}
		if (hasthru) {		/* exclude the view sample */
			const double dx = vinc[0] + vsmp[0], dy = vinc[1] + vsmp[1];
			if (dx * dx + dy * dy <= nd.sr_vpsa[0] * nd.sr_vpsa[0])
				continue;
		}
		double wdir[3];
		if (!ox9MapF(wdir, nd.fromloc, vsmp))
			break;
		if (nstarget > 1) {
			bsv.Y /= (double)nstarget;
			bsv.xyz = bsv.xyz * (1.0f / nstarget);
		}
		float3 rcoef = ox9SDrgb(W, bsv);
		if (xmit)
			rcoef = rcoef * nd.pcol;
		Ox9Ray c;
		if (!ox9Spawn(T, r, s, OX9_SPECULAR, &rcoef, c)) {
			if (!n & (nstarget > 1)) {	/* fewer, stronger samples */
				const float rw = r.weight * fminf(intens(rcoef), 1.0f);
				const int was = nstarget;
				nstarget = (int)(nstarget * rw / params.minweight);
				if (was == nstarget)
					break;
				n = -1;
			}
			continue;
		}
		c.dir = f3((float)wdir[0], (float)wdir[1], (float)wdir[2]);
		if (xmit && nd.thick != 0.0f)	/* offset origin */
			c.org = c.org - s.ron * nd.thick;
		ox9Push(T, c);
	}
}

/* sample_sdf(): unsampled (below -st) part in unsc */
static __device__ __noinline__ void ox9BsdfSampDF(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, Ox9BsdfDat &nd, int sflags, float3 &unsc)
{
	const unsigned int *W = params.words + nd.B;
	bool hasthru = sflags == OX9_SDsampSpT && !(r.crtype & (OX9_SPECULAR | OX9_AMBIENT)) && bright(nd.cthru) > OX9_FTINY;
	unsigned int dfp;
	if (sflags == OX9_SDsampSpT)
		dfp = ox9SDtdf(W, nd.rod > 0);
	else
		dfp = W[nd.rod > 0 ? OX9_BSDF_RF : OX9_BSDF_RB];
	unsc = f3(0.0f);
	if (!dfp)
		return;
	double b = 0;
	if (hasthru) {		/* separate view sample */
		Ox9Ray c;
		if (ox9Spawn(T, r, s, OX9_TRANS, &nd.cthru, c)) {
			c.dir = r.dir;
			ox9Push(T, c);
			b = bright(nd.cthru);
		}
	}
	if (ox9Wf(W, dfp + 1) - b <= OX9_FTINY)
		b = 0;
	else {
		double vjit[3];
		ox9BsdfJitter(vjit, nd, nd.sr_vpsa[1], T.rng);
		b = ox9SDdirectHemi(W, vjit, sflags) - b;
		if (b < 0) b = 0;
	}
	if (b <= params.specthresh + OX9_FTINY) {	/* below the sampling threshold */
		if (b > OX9_FTINY)
			unsc = sflags == OX9_SDsampSpT ? nd.pcol * (float)b : f3((float)b);
		return;
	}
	for (int n = (int)W[dfp + 2]; n--; )
		ox9BsdfSampComp(T, r, s, nd, W[dfp + 3 + n], sflags == OX9_SDsampSpT);
}

template <bool SHADOW>
static __device__ __noinline__ void ox9ShadeBsdf(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, const Ox9Material &m, Ox9DirDat &dd)
{
	const bool hasthick = m.type == OX9_MAT_BSDF;
	const bool hitfront = s.rod > 0.0f;
	double fv[4];
	if (ox9EvalFunc(m.func, r, s, fv) != OX9_CALC_OK)
		return;
	const Ox9Function &f = params.functions[m.func];
	const Ox9Instance &x = params.instances[s.inst];
	Ox9BsdfDat nd;
	nd.thick = hasthick ? (float)fv[0] : 0.0f;
	if ((-OX9_FTINY <= nd.thick) & (nd.thick <= OX9_FTINY))
		nd.thick = 0.0f;
	if (!hitfront & !params.backvis) {	/* backface visibility */
		ox9RayTrans(T, r, s);
		return;
	}
	if (nd.thick != 0.0f && ((r.crtype & OX9_SHADOW) || !(r.crtype & (OX9_SPECULAR | OX9_AMBIENT)) ||
			((nd.thick > 0.0f) ^ hitfront))) {
		ox9RayTrans(T, r, s);		/* hide our proxy */
		return;
	}
	if (hasthick && (r.crtype & OX9_SHADOW))
		return;
	nd.B = (unsigned int)m.data;
	const unsigned int *W = params.words + nd.B;
	if ((r.crtype & OX9_SHADOW) && !W[OX9_BSDF_TF] && !W[OX9_BSDF_TB])
		return;
	/* diffuse values, plus the real arguments (zero where not given) */
	nd.rdiff = ox9SDrgb(W, ox9SDLamb(W, hitfront ? OX9_BSDF_RLF : OX9_BSDF_RLB)) +
		(hitfront ? f3(m.arg[0], m.arg[1], m.arg[2]) : f3(m.arg[3], m.arg[4], m.arg[5]));
	nd.tdiff = ox9SDrgb(W, ox9SDLamb(W, OX9_BSDF_TL)) + f3(m.arg[6], m.arg[7], m.arg[8]);
	nd.pcol = s.pcol;
	nd.rdiff = nd.rdiff * s.pcol;
	nd.tdiff = nd.tdiff * s.pcol;
	nd.rweight = r.weight;
	nd.rod = s.rod;
	double up[3], w[3];			/* the up vector, in world coordinates */
	for (int j = 0; j < 3; j++)
		up[j] = fv[hasthick + j];
	for (int j = 0; j < 3; j++)	/* multv3(upvec, upvec, mf->fxp->xfm) */
		w[j] = up[0] * f.fxf[j] + up[1] * f.fxf[3 + j] + up[2] * f.fxf[6 + j];
	nd.thick *= f.fsca;
	if (x.has_xf) {
		for (int j = 0; j < 3; j++)
			up[j] = w[0] * x.fxf[j] + w[1] * x.fxf[3 + j] + w[2] * x.fxf[6 + j];
		for (int j = 0; j < 3; j++)
			w[j] = up[j];
		nd.thick *= x.fsca;
	}
	ox9RayNormal(nd.pnorm, s, r.dir);
	double tl[3][3];
	const double pn[3] = { nd.pnorm.x, nd.pnorm.y, nd.pnorm.z };
	const double mr[3] = { -r.dir.x, -r.dir.y, -r.dir.z };
	if (!ox9SDcompXform(tl, pn, w) || !ox9SDmapDir(nd.vray, tl, mr))
		return;		/* "Illegal orientation vector" */
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			nd.toloc[i][j] = (float)tl[i][j];
	nd.cthru = f3(0.0f);
	if (m.type == OX9_MAT_ABSDF) {
		ox9BsdfThrough(nd, T.rng);
		if (r.crtype & OX9_SHADOW) {	/* pass the shadow ray, scaled */
			Ox9Ray c;
			if (ox9Spawn(T, r, s, OX9_TRANS, &nd.cthru, c)) {
				c.dir = r.dir;
				ox9Push(T, c);
			}
			return;
		}
	}
	if constexpr (!SHADOW) {
		double fl[3][3];
		if (!ox9SDinvXform(fl, tl) || !ox9SDsize(W, nd.sr_vpsa, nd.vray, NULL, OX9_SDqueryMin + OX9_SDqueryMax))
			return;
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				nd.fromloc[i][j] = (float)fl[i][j];
		nd.sr_vpsa[0] = sqrt(nd.sr_vpsa[0]);
		nd.sr_vpsa[1] = sqrt(nd.sr_vpsa[1]);
		if (!hitfront)			/* perturb normal towards hit */
			nd.pnorm = -nd.pnorm;
		ox9BsdfSampDF(T, r, s, nd, OX9_SDsampSpR, nd.runsamp);
		ox9BsdfSampDF(T, r, s, nd, OX9_SDsampSpT, nd.tunsamp);
		float3 ctmp = nd.rdiff + nd.runsamp;
		if (bright(ctmp) > OX9_FTINY) {		/* ambient from reflection */
			Ox9Surf a = s;
			if (!hitfront)
				ox9Flip(a);
			ox9Ambient(T, r, a, ctmp, nd.pnorm);
		}
		ctmp = nd.tdiff + nd.tunsamp;
		if (bright(ctmp) > OX9_FTINY) {		/* ambient from the other side */
			Ox9Surf a = s;
			if (hitfront)
				ox9Flip(a);
			if (nd.thick != 0.0f)			/* proxy with offset */
				a.rop = a.rop + a.ron * nd.thick;
			ox9Ambient(T, r, a, ctmp, -nd.pnorm);
		}
		nd.passes = 1;			/* direct component */
		if ((bright(nd.tdiff) <= OX9_FTINY) & !W[OX9_BSDF_TF] & !W[OX9_BSDF_TB])
			nd.mode = OX9_BD_BRDF;
		else if (nd.thick == 0.0f)
			nd.mode = OX9_BD_BSDF;
		else {
			nd.mode = OX9_BD_BRDF;		/* reflection, then transmission from beneath */
			nd.passes = 2;
			nd.offset = s.ron * -nd.thick;
		}
		dd.kind = OX9_DIR_BSDF;
		dd.d = nd;
	}
}

static __device__ __noinline__ void ox9ShadeDielectric(Ox9Tracer &T, Ox9Ray r, Ox9Surf &s, const Ox9Material &m, bool self)
{
	if (ox9AmbRayInPmap(r)) {	/* refracted ambient ray accounted for in photon map */
		if (self)
			ox9Participate(T, r, s.rot);
		return;
	}
	int hastexture = ox9HasTexture(s) ? 1 : 0;
	float3 dnorm;
	float cos1;
	if (hastexture)
		cos1 = ox9RayNormal(dnorm, s, r.dir);	/* perturb normal */
	else {
		dnorm = s.ron;
		cos1 = s.rod;
	}
	const bool flatsurface = s.flat && (!hastexture || (r.crtype & OX9_AMBIENT));
	float nratio = m.type == OX9_MAT_DIELECTRIC ? m.arg[3] + m.arg[4] * (1.0f / 500.0f) : m.arg[3] / m.arg[7];
	float3 ctrans, talb = f3(0.0f);
	const float3 c1 = f3(-ox9MyLog(m.arg[0] * s.pcol.x), -ox9MyLog(m.arg[1] * s.pcol.y), -ox9MyLog(m.arg[2] * s.pcol.z));
	if (cos1 < 0.0f) {		/* inside */
		hastexture = -hastexture;
		cos1 = -cos1;
		dnorm = -dnorm;
		r.cext = c1;
		r.albedo = f3(0.0f);
		r.gecc = 0.0f;
		if (m.type == OX9_MAT_INTERFACE)
			ctrans = f3(-ox9MyLog(m.arg[4] * s.pcol.x), -ox9MyLog(m.arg[5] * s.pcol.y), -ox9MyLog(m.arg[6] * s.pcol.z));
		else {
			ctrans = params.cext;	/* cextinction, salbedo */
			talb = params.albedo;
		}
	} else {				/* outside */
		nratio = 1.0f / nratio;
		ctrans = c1;
		if (m.type == OX9_MAT_INTERFACE) {
			r.cext = f3(-ox9MyLog(m.arg[4] * s.pcol.x), -ox9MyLog(m.arg[5] * s.pcol.y), -ox9MyLog(m.arg[6] * s.pcol.z));
			r.albedo = f3(0.0f);
			r.gecc = 0.0f;
		}
	}
	if (self)		/* rayparticipate() with the medium found here */
		r.coef = r.coef * ox9Participate(T, r, s.rot);
	float d2 = 1.0f - nratio * nratio * (1.0f - cos1 * cos1);	/* cos theta2 */
	float refl;
	Ox9Ray c;
	if (d2 < OX9_FTINY)		/* total reflection */
		refl = 1.0f;
	else {					/* refraction: Fresnel's equations */
		const float cos2 = sqrtf(d2);
		float d1 = cos1;
		d2 = nratio * cos2;
		d1 = (d1 - d2) / (d1 + d2);
		refl = d1 * d1;
		d1 = 1.0f / cos1;
		d2 = nratio / cos2;
		d1 = (d1 - d2) / (d1 + d2);
		refl += d1 * d1;
		refl *= 0.5f;
		const float trans = (1.0f - refl) * nratio * nratio;	/* solid angle ratio */
		const float3 tc = f3(trans);
		if (ox9Spawn(T, r, s, OX9_REFRACTED, &tc, c)) {
			d1 = nratio * cos1 - cos2;
			c.dir = r.dir * nratio + dnorm * d1;
			if (hastexture && dot(c.dir, s.ron) * hastexture >= -OX9_FTINY) {
				d1 *= (float)hastexture;	/* accidental reflection: ignore texture */
				c.dir = r.dir * nratio + s.ron * d1;
			}
			normalizeLen(c.dir);
			c.cext = ctrans;
			c.albedo = talb;
			c.lengthen = r.lengthen && (flatsurface || ((1.0f - OX9_FTINY <= nratio) & (nratio <= 1.0f + OX9_FTINY)));
			ox9Push(T, c);
		}
	}
	if (r.crtype & OX9_SHADOW)
		return;
	const float3 rc = f3(refl);
	if (ox9Spawn(T, r, s, OX9_REFLECTED, &rc, c)) {
		c.dir = r.dir + dnorm * (2.0f * cos1);
		if (hastexture && dot(c.dir, s.ron) * hastexture <= OX9_FTINY)	/* accidental penetration */
			c.dir = r.dir + s.ron * (2.0f * s.rod);
		normalizeLen(c.dir);
		c.mstate = ox9MirrorChild(r.mstate);
		ox9Push(T, c);
	}
}

/* m_clip(): antimatter. With a material as its first argument it would shade
 * after counting penetrations up the ray tree, but that test compares a ray
 * type with the RAYREFL mask, which never matches, so the CPU always
 * transfers the ray, as here. */
static __device__ __noinline__ void ox9ShadeClip(Ox9Tracer &T, const Ox9Ray &r, const Ox9Surf &s, const Ox9Material &m)
{
	Ox9Ray c;
	if (ox9Spawn(T, r, s, OX9_TRANS, NULL, c)) {
		const unsigned int set = (unsigned int)m.func2;
		c.clip = s.rod > 0.0f ? r.clip | set : r.clip & ~set;	/* entering or leaving */
		c.dir = r.dir;
		c.lengthen = r.lengthen;
		c.mstate = ox9ChainChild(r.mstate);
		ox9Push(T, c);
	}
}

/* m_mist(): the ray continues with the medium changed. func2 holds the
 * mist's bit (0 without a source list), func3 its number of real arguments. */
static __device__ __noinline__ void ox9ShadeMist(Ox9Tracer &T, Ox9Ray r, Ox9Surf &s, const Ox9Material &m, bool self)
{
	const int nf = m.func3;
	const unsigned int bit = (unsigned int)m.func2;
	const float3 mext = nf > 2 ? f3(m.arg[0], m.arg[1], m.arg[2]) * s.pcol : f3(0.0f);
	Ox9Ray c;
	if (!ox9Spawn(T, r, s, OX9_TRANS, NULL, c)) {
		if (self)
			ox9Participate(T, r, s.rot);	/* the value is only the scattering */
		return;
	}
	c.dir = r.dir;
	if (s.rod > 0.0f) {		/* entering ray */
		c.cext = r.cext + mext;
		if (nf > 5)
			c.albedo = f3(m.arg[3], m.arg[4], m.arg[5]);
		if (nf > 6)
			c.gecc = m.arg[6];
		c.mist = r.mist | bit;
	} else {				/* leaving ray */
		if (bit && !(r.mist & bit)) {	/* it started inside: fix its medium */
			r.cext = r.cext + mext;
			if (nf > 5)
				r.albedo = f3(m.arg[3], m.arg[4], m.arg[5]);
			if (nf > 6)
				r.gecc = m.arg[6];
			r.mist |= bit;
		}
		c.cext = f3(fmaxf(r.cext.x - mext.x, params.cext.x), fmaxf(r.cext.y - mext.y, params.cext.y),
			fmaxf(r.cext.z - mext.z, params.cext.z));
		if (nf > 5)
			c.albedo = params.albedo;
		if (nf > 6)
			c.gecc = params.gecc;
		c.mist = r.mist & ~bit;
	}
	if (self)		/* rayparticipate() with the medium found here */
		c.coef = c.coef * ox9Participate(T, r, s.rot);
	c.lengthen = r.lengthen;
	c.mstate = ox9ChainChild(r.mstate);
	ox9Push(T, c);
}

/* srcscatter(): the samples along a ray in a mist with sources. */
static __device__ void ox9ScatterBegin(const Ox9Ray &r, Ox9DirDat &dd)
{
	int nsamps;
	dd.kind = OX9_DIR_SCATTER;
	dd.sc.len = r.rmax;
	if (params.ssampdist <= OX9_FTINY || (nsamps = (int)(r.rmax / params.ssampdist + 0.5f)) < 1)
		nsamps = 1;
	else if (nsamps > 16)
		nsamps = 16;	/* MAXSSAMP */
	dd.sc.nsamps = nsamps;
}

/* Sample position pass of srcscatter(); false when too far away. */
static __device__ bool ox9ScatterPass(Ox9Tracer &T, const Ox9Ray &r, int pass, Ox9Surf &ws, Ox9DirDat &dd)
{
	const float t = dd.sc.len * (pass + T.rng.uniform()) / dd.sc.nsamps;
	const float3 e = r.cext * t;
	const float3 cvext = f3(e.x > 92.0f ? 0.0f : expf(-e.x), e.y > 92.0f ? 0.0f : expf(-e.y), e.z > 92.0f ? 0.0f : expf(-e.z));
	if (fmaxf(cvext.x, fmaxf(cvext.y, cvext.z)) <= OX9_FTINY)
		return false;
	ws.rop = r.org + r.dir * t;
	ws.rot = t;
	dd.sc.k = r.cext * r.albedo * cvext * (dd.sc.len / (4.0f * OX9_PI * dd.sc.nsamps));
	return true;
}

template <bool SHADOW>
static __device__ void ox9Shade(Ox9Tracer &T, const Ox9Ray &r, Ox9Surf &s, int material)
{
	struct Job { int material; float scale; float3 pcol, pert; };
	enum { NJOBS = 4 };
	Job jobs[NJOBS];
	int nj = 1;
	jobs[0] = { material, 1.0f, s.pcol, s.pert };
	const bool clipped = s.obj >= 0 && (params.objects[s.obj].clip & r.clip);
	/* A dielectric or mist hit by the ray itself changes the medium the ray
	 * crossed, so it does rayparticipate(); mixtures shade copies, whose
	 * changes stay with them. */
	bool selfmed = false;
	if (!clipped && material >= 0) {
		const Ox9Material &m0 = params.materials[material];
		selfmed = (m0.type == OX9_MAT_DIELECTRIC || m0.type == OX9_MAT_INTERFACE || m0.type == OX9_MAT_MIST) &&
			!(m0.flags & OX9_MF_UNHANDLED) &&
			!(params.do_irrad && !(r.crtype & ~(OX9_PRIMARY | OX9_TRANS)));
	}
	const float3 ce = selfmed ? f3(1.0f) : ox9Participate(T, r, s.rot);	/* rayparticipate() */
	if (clipped) {	/* raycont(): clipped */
		Ox9Ray rr = r;
		rr.coef = rr.coef * ce;
		ox9RayTrans(T, rr, s);
		return;
	}
	const Ox9Surf base = s;
	for (int job = 0; nj > 0; job++) {
		const Job j = jobs[--nj];
		Ox9Ray rr = r;
		if (job) {
			rr.coef = rr.coef * j.scale;
			rr.weight *= j.scale;
		}
		const bool self = job == 0 && selfmed;
		if (!self)
			rr.coef = rr.coef * ce;
		Ox9Surf w = base;
		w.pcol = j.pcol;
		w.pert = j.pert;
		material = j.material;
		/* Alternate materials (illum, mirror) loop here, and shadow rays get
		 * their own instantiation that never calls direct(). */
		for (int depth = 0; depth < 4; depth++) {
			if (material < 0) {	/* no material */
				ox9RayTrans(T, rr, w);
				break;
			}
			const Ox9Material *m = &params.materials[material];
			const bool islight = m->type == OX9_MAT_LIGHT || m->type == OX9_MAT_ILLUM ||
				m->type == OX9_MAT_GLOW || m->type == OX9_MAT_SPOT;
			if (params.do_irrad && !(rr.crtype & ~(OX9_PRIMARY | OX9_TRANS)) &&
					m->type != OX9_MAT_CLIP && m->type != OX9_MAT_SCATTER) {
				if (m->flags & OX9_MF_TRANSP) {
					ox9RayTrans(T, rr, w);
					break;
				}
				if (!islight)
					m = &params.materials[params.lamb];
			}
			if (m->flags & OX9_MF_UNHANDLED)
				break;	/* the host warned about it */
			if (!islight)
				ox9ApplyMods(m->mods, rr, w);	/* raytexture(); lights apply theirs */
			material = -1;
			Ox9DirDat dd;
			dd.kind = OX9_DIR_NONE;
			switch (m->type) {
			case OX9_MAT_PLASTIC:
			case OX9_MAT_METAL:
			case OX9_MAT_TRANS:
				if constexpr (SHADOW) {
					Ox9NormDat nd;
					ox9NormalBegin(T, rr, w, *m, nd);
				} else
					ox9ShadeNormal(T, rr, w, *m, dd);
				break;
			case OX9_MAT_GLASS:
				ox9ShadeGlass(T, rr, w, *m);
				break;
			case OX9_MAT_PFUNC:
			case OX9_MAT_MFUNC:
			case OX9_MAT_TFUNC:
			case OX9_MAT_PDATA:
			case OX9_MAT_MDATA:
			case OX9_MAT_TDATA:
				if constexpr (!SHADOW)
					ox9ShadeBrdf2(T, rr, w, *m, dd);
				break;		/* shadow rays: blocked */
			case OX9_MAT_BRTDF:
				ox9ShadeBrtdf<SHADOW>(T, rr, w, *m, dd);
				break;
			case OX9_MAT_BSDF:
			case OX9_MAT_ABSDF:
				ox9ShadeBsdf<SHADOW>(T, rr, w, *m, dd);
				break;
			case OX9_MAT_DIELECTRIC:
			case OX9_MAT_INTERFACE:
				ox9ShadeDielectric(T, rr, w, *m, self && depth == 0);
				break;
			case OX9_MAT_CLIP:
				ox9ShadeClip(T, rr, w, *m);
				break;
			case OX9_MAT_MIST:
				ox9ShadeMist(T, rr, w, *m, self && depth == 0);
				break;
			case OX9_MAT_SCATTER:
				if constexpr (!SHADOW)
					ox9ScatterBegin(rr, dd);
				break;
			case OX9_MAT_PLASTIC2:
			case OX9_MAT_METAL2:
			case OX9_MAT_TRANS2:
				if constexpr (!SHADOW)
					ox9ShadeAniso(T, rr, w, *m, dd);
				break;		/* shadow rays: blocked */
			case OX9_MAT_DIRECT1:
			case OX9_MAT_DIRECT2:
				ox9ShadeDirect(T, rr, w, *m);
				break;
			case OX9_MAT_ASHIKHMIN:
				if constexpr (!SHADOW)
					ox9ShadeAshik(T, rr, w, *m, dd);
				break;		/* shadow rays: blocked */
			case OX9_MAT_MIRROR:
				material = ox9ShadeMirror(T, rr, w, *m);
				break;
			case OX9_MAT_LIGHT:
			case OX9_MAT_ILLUM:
			case OX9_MAT_GLOW:
			case OX9_MAT_SPOT:
				material = ox9ShadeLight(T, rr, w, *m);
				break;
			case OX9_MAT_MIX: {	/* mx_func(), mx_data(), mx_pdata(), do_text(), raymixture() */
				double v[3];
				if (ox9SrcEval(m->src, m->func, m->func2, m->data, rr, w, v) != OX9_CALC_OK)
					break;	/* "compute error": not shaded */
				const float coef = fminf(fmaxf((float)v[0], 0.0f), 1.0f);
				const float jscale = job ? j.scale : 1.0f;
				if (coef < 1.0f - OX9_FTINY && nj < NJOBS)
					jobs[nj++] = { m->alt2, jscale * (1.0f - coef), w.pcol, w.pert };
				if (coef > OX9_FTINY && nj < NJOBS)
					jobs[nj++] = { m->alt, jscale * coef, w.pcol, w.pert };
				break;
			}
			default:
				break;
			}
			if constexpr (!SHADOW) {
				const int passes = dd.kind == OX9_DIR_BSDF ? dd.d.passes :
					dd.kind == OX9_DIR_SCATTER ? dd.sc.nsamps : dd.kind != OX9_DIR_NONE;
				for (int pass = 0; pass < passes; pass++) {
					Ox9Surf ws = w;
					if (dd.kind == OX9_DIR_SCATTER) {
						if (!ox9ScatterPass(T, rr, pass, ws, dd))
							break;	/* too far away */
					} else if (pass) {		/* BSDF with a thickness: dir_btdf() from beneath */
						ws.rop = w.rop + dd.d.offset;
						dd.d.mode = OX9_BD_BTDF;
					}
					ox9Direct(T, rr, ws, dd);	/* the only call site */
				}
			}
			if (material < 0)
				break;
		}
		if (!job)
			s = w;	/* the caller (rcontrib) sees the first shading's surface */
	}
}

/* ---- rcontrib: bin expressions and contributions ---- */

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
	double b = 0.0;
	if (m.entry >= 0) {
		Ox9CalcRay c;
		ox9CalcSurf(c, r, s);
		ox9CalcXfWorld(c);
		if (ox9CalcStatus(ox9CalcRun(params.contrib_code, m.entry, c, NULL, NULL, &b)) == OX9_CALC_FAIL)
			return -1;
	}
	if (!(b > -0.5))
		return -1;	/* silently ignore negatives */
	const int bn = (int)(b + 0.5);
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
		ox9SurfClear(s);
		T.length = s.rot;
		material = params.lamb;
	} else if (!SHADOW && r.kind == OX9_SCATTER) {	/* srcscatter() of a ray already traced */
		s.rot = 0.0f;
		s.rop = r.org;
		s.ron = -r.dir;
		s.rod = 1.0f;
		ox9SurfClear(s);
		material = params.scatter_mat;
	} else {
		Ox9Hit hit;
		const bool limited = r.rmax > OX9_FTINY;
		const bool root = (r.crtype == OX9_PRIMARY) & (r.dist == 0.0f) & (r.kind == OX9_RAY);
		if (ox9TraceClosest(r.org, r.dir, limited ? r.rmax : OX9_RAY_END, hit, root)) {
			s.rot = hit.t;
			s.rop = r.org + r.dir * hit.t;
			s.ron = hit.n;
			s.rod = -dot(r.dir, hit.n);
			s.obj = hit.obj;
			s.pert = hit.pert;
			s.pcol = f3(1.0f);
			s.u = hit.u;
			s.v = hit.v;
			s.inst = hit.inst;
			const Ox9Object &o = params.objects[hit.obj];
			s.flat = o.otype == OX9_OBJ_FACE || o.otype == OX9_OBJ_RING;
			if (r.lengthen)
				T.length += s.rot;
			material = o.material;
		} else {
			if (r.lengthen)
				T.length += OX9_FHUGE;
			sn = limited ? -1 : ox9SourceHit(r);	/* limited: hit the aft clipping plane */
			if (sn < 0) {
				if (!SHADOW) {
					T.hit_done = true;	/* the root missed: ro NULL, rot FHUGE */
					ox9Participate(T, r, OX9_FHUGE);
				}
				return;
			}
			s.rot = OX9_FHUGE;
			s.rop = r.org + r.dir * OX9_FHUGE;
			s.ron = -r.dir;
			s.rod = 1.0f;
			ox9SurfClear(s);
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
	const float3 ron0 = s.ron;
	ox9Shade<SHADOW>(T, r, s, material);	/* one call site: it is inlined */
	if (!SHADOW && !T.hit_done) {	/* the root: what rtrace's first-hit outputs print */
		T.hit_done = true;
		T.hit_t = s.rot;
		T.hit_p = s.rop;
		T.hit_n = s.ron;
		T.hit_pert = s.pert;
		T.hit_rod = s.rod;
		T.hit_u = s.u;
		T.hit_v = s.v;
		T.hit_flips = dot(s.ron, ron0) < 0.0f;
		T.hit_obj = r.kind == OX9_IRRAD ? -1 : sn >= 0 ? -2 - sn : s.obj;
	}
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
	T.mirror = f3(0.0f);
	T.hit_done = false;
	T.hit_t = OX9_FHUGE;
	T.hit_obj = -1;
	T.hit_p = T.hit_n = T.hit_pert = f3(0.0f);
	T.hit_rod = 0.0f;
	T.hit_u = T.hit_v = 0.0f;
	T.hit_flips = 0;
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
	r.crtype = r.rtype = OX9_PRIMARY;
	r.rlvl = 0;
	r.rsrc = -1;
	r.lengthen = 1;
	r.adepth = 0;
	r.kind = OX9_RAY;
	r.sbase = 0.0f;
	r.cext = params.cext;	/* rayorigin() with no parent */
	r.albedo = params.albedo;
	r.gecc = params.gecc;
	r.mist = 0u;
	r.clip = 0u;
	r.mstate = OX9_M_CHAIN;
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
static __device__ __noinline__ bool ox9AmbSampleRay(Ox9Tracer &T, unsigned int rec, unsigned int k, Ox9Ray &c, bool &ok)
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
	p.crtype = p.rtype = q.crtype;
	p.rlvl = q.rlvl;
	p.rsrc = -1;
	p.adepth = q.level + 1;	/* rdepth++ before makeambient() */
	p.sbase = 0.0f;
	p.cext = params.cext;	/* the medium and clip set of the record's ray are not kept */
	p.albedo = params.albedo;
	p.gecc = params.gecc;
	p.mist = 0u;
	p.clip = 0u;
	p.mstate = OX9_M_NONE;
	Ox9Surf s;
	s.rop = q.pos;
	s.ron = q.nrm;
	s.rod = 1.0f;
	s.rot = 0.0f;
	ox9SurfClear(s);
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
static __device__ __noinline__ unsigned int ox9AmbCorral(const Ox9AmbSample *sa, int ns, Ox9D3 rop, const Ox9D3 uv[2], double r0, double r1)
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
/* ambsupersamp() planning for record rec: how many more samples each
 * division gets, from the differences between neighbours (getambdiffs()). */
static __device__ __noinline__ void ox9AmbSuperPlan(unsigned int rec)
{
	const Ox9AmbRequest &q = params.amb_todo[rec];
	float wt;
	const int ns = ox9AmbDivisions(q.weight, q.level, wt);
	Ox9AmbSample *sa = params.amb_samples + (size_t)rec * params.amb_ns * params.amb_ns;
	int ok = 0;
	for (int k = 0; k < ns * ns; k++) {
		sa[k].nss = 0;
		sa[k].e = 0.0f;
		ok += sa[k].ok;
	}
	int cnt = (int)(params.ambssamp * wt + 0.5f);
	if ((ok < ns * ns) | (ok < 64) | (cnt <= 8))
		return;		/* soft failure, too few for super-sampling or not asked */
	for (int i = 0; i < ns; i++)	/* sum squared neighbour differences */
		for (int j = 0; j < ns; j++) {
			Ox9AmbSample *ap = sa + i * ns + j;
			const float b = bright(ap->v);
			const int nb[3][2] = { { -ns, i > 0 }, { -1, j > 0 }, { -ns - 1, (i > 0) & (j > 0) } };
			for (int n = 0; n < 3; n++) {
				if (!nb[n][1])
					continue;
				const float b1 = bright(ap[nb[n][0]].v);
				float d2 = b - b1;
				d2 = b + b1 > 0.0f ? d2 * d2 / (b + b1) : 0.0f;
				ap->e += d2;
				ap[nb[n][0]].e += d2;
			}
		}
	for (int i = 0; i < ns; i++)	/* correct for number of neighbours */
		for (int j = 0; j < ns; j++) {
			const int edges = (i == 0) + (i == ns - 1) + (j == 0) + (j == ns - 1);
			if (edges == 2)
				sa[i * ns + j].e *= 8.0f / 3.0f;
			else if (edges == 1)
				sa[i * ns + j].e *= 8.0f / 5.0f;
		}
	double e2rem = 0.0;
	for (int k = ns * ns; k--; )
		e2rem += sa[k].e;
	Ox9Rng rng;
	rng.init(rec, params.seed ^ 0x68e31da4u);
	for (int k = 0; k < ns * ns; k++) {
		if (e2rem <= OX9_FTINY)
			return;		/* nothing left to do */
		int nss = (int)(sa[k].e / e2rem * cnt + rng.uniform());
		if (nss > cnt)
			nss = cnt;
		sa[k].nss = nss;
		if (!(cnt -= nss))
			return;
		e2rem -= sa[k].e;
	}
}

static __device__ __noinline__ void ox9AmbRowSums(unsigned int i, unsigned int rec)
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
static __device__ __noinline__ void ox9AmbReduce(unsigned int rec)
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
