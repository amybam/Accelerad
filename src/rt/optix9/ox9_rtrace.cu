/*
 *  ox9_rtrace.cu - OptiX 7+ programs for rtrace.
 *
 *  Ray generation evaluates each input ray's tree with the Radiance port in
 *  ox9_radiance.cuh. The hit programs only report the closest surface:
 *  faces are triangles; spheres, cones, cylinders and rings are custom
 *  primitives intersected here (in double precision, like Radiance).
 */

#include "ox9_radiance.cuh"

/* ---- Ray generation ---- */

extern "C" __global__ void __raygen__rtrace()
{
	const uint3 idx = optixGetLaunchIndex();
	const uint3 dim = optixGetLaunchDimensions();

	if (params.amb_mode == OX9_AMB_ROWS) {	/* row idx.x of record idx.y */
		if (idx.y < params.amb_todo_count)
			ox9AmbRowSums(idx.x, idx.y);
		return;
	}
	if (params.amb_mode == OX9_AMB_SSPLAN) {	/* -as: where record idx.x takes more samples */
		if (idx.x < params.amb_todo_count)
			ox9AmbSuperPlan(idx.x);
		return;
	}
	if (params.amb_mode == OX9_AMB_REDUCE) {	/* records from the row sums */
		if (idx.x < params.amb_todo_count)
			ox9AmbReduce(idx.x);
		return;
	}

	Ox9Tracer T;
	Ox9Ray root;
	Ox9RayData *ray = NULL;
	Ox9AmbSample *sample = NULL;
	unsigned int done = 0xffffffffu;	/* collect: bit index in params.amb_done */
	int reps = 0;		/* -as: more samples of this division, averaged into it */
	if (params.amb_mode == OX9_AMB_SSAMPLE) {
		if (idx.y >= params.amb_todo_count)
			return;
		const unsigned int ns2 = (unsigned int)(params.amb_ns * params.amb_ns);
		if (idx.x >= ns2)
			return;
		sample = &params.amb_samples[(size_t)idx.y * ns2 + idx.x];
		if ((reps = sample->nss) <= 0)
			return;
		T.rng.init(idx.y * ns2 + idx.x, params.seed ^ 0x5bd1e995u);	/* not the first sample's sequence */
		T.index = idx.y * ns2 + idx.x;
	} else if (params.amb_mode == OX9_AMB_SAMPLE) {	/* sample idx.x of record idx.y */
		if (idx.y >= params.amb_todo_count)
			return;
		const unsigned int ns2 = (unsigned int)(params.amb_ns * params.amb_ns);
		if (params.amb_collect && params.amb_done) {
			done = params.amb_done_base + idx.y * ns2 + idx.x;
			if (params.amb_done[done >> 5] & (1u << (done & 31u)))
				return;		/* found its records in an earlier round */
		}
		T.rng.init(idx.y * ns2 + idx.x, params.seed);
		T.index = idx.y * ns2 + idx.x;
		bool ok;
		if (!ox9AmbSampleRay(T, idx.y, idx.x, root, ok))
			return;
		sample = params.amb_collect ? NULL : &params.amb_samples[(size_t)idx.y * ns2 + idx.x];
		if (!ok) {
			if (sample) {
				sample->ok = 0;
				sample->v = make_float3(0.0f, 0.0f, 0.0f);
				sample->d = 0.0f;
				sample->p = params.amb_todo[idx.y].pos;
			}
			return;
		}
	} else {
		const unsigned int index = idx.y * dim.x + idx.x;
		if (index >= params.ray_count)
			return;
		if (params.amb_collect && params.amb_done) {
			done = index;
			if (params.amb_done[done >> 5] & (1u << (done & 31u)))
				return;		/* found its records in an earlier round */
		}
		ray = &params.rays[index];
		if (ray->dir.x == 0.0f && ray->dir.y == 0.0f && ray->dir.z == 0.0f) {	/* bogus ray: empty record */
			if (!params.amb_collect) {
				ray->val = make_float3(0.0f, 0.0f, 0.0f);
				ray->mirror = ray->val;
				ray->length = ray->mirrored_length = 0.0f;
				ray->hit_p = ray->hit_n = ray->hit_pert = ray->val;
				ray->hit_t = OX9_FHUGE;
				ray->hit_rod = ray->hit_u = ray->hit_v = 0.0f;
				ray->hit_obj = -1;
				ray->hit_flips = 0;
			}
			return;
		}
		T.rng.init(index, params.seed);
		T.index = index;
		root = ox9PrimaryRay(ray->origin, ray->dir, ray->max > OX9_FTINY ? ray->max : 0.0f, params.imm_irrad != 0);
	}

	for (int rep = 1; ; rep++) {	/* once, but for -as */
		if (reps) {			/* ambsample() with n = rep: no collision test */
			bool ok;
			if (!ox9AmbSampleRay(T, idx.y, idx.x, root, ok) || !ok)
				return;
		}
		ox9TraceRoot(T, root);
		if (params.amb_collect) {
			/* The tree does not depend on the records (a lookup ends its branch
			 * in collect launches) and records are only added, so a tree whose
			 * lookups all found records finds them in every later round. */
			if (!T.missed && !T.overflow && done != 0xffffffffu)
				atomicOr(&params.amb_done[done >> 5], 1u << (done & 31u));
			return;
		}

		if (reps) {		/* update the recorded value */
			const float zd = T.length;
			if (zd <= OX9_FTINY)
				return;
			if (zd * sample->d < 1.0f)	/* new/closer distance? */
				sample->d = 1.0f / zd;
			const float w = 1.0f / (rep + 1);
			sample->v = sample->v * (rep * w) + T.value * w;
			if (rep >= reps)
				return;
			continue;
		}
		if (sample) {	/* ambsample() */
			float zd = T.length;
			if (zd <= OX9_FTINY) {
				sample->ok = 0;
				sample->v = make_float3(0.0f, 0.0f, 0.0f);
				sample->d = 0.0f;
				sample->p = root.org;
				return;
			}
			sample->ok = 1;
			sample->v = T.value;
			sample->d = 1.0f / zd;
			const float zmax = 10.0f * params.cusize + 1000.0f;
			if (zd > zmax)
				zd = zmax;
			sample->p = root.org + root.dir * zd;
			return;
		}
		ray->val = T.value;
		ray->mirror = T.mirror;
		ray->length = T.length;
		ray->mirrored_length = T.length;	/* -oR: approximated by -oX (see OPTIX9_PORT.md) */
		ray->hit_p = T.hit_p;
		ray->hit_n = T.hit_n;
		ray->hit_pert = T.hit_pert;
		ray->hit_t = T.hit_t;
		ray->hit_rod = T.hit_rod;
		ray->hit_u = T.hit_u;
		ray->hit_v = T.hit_v;
		ray->hit_obj = T.hit_obj;
		ray->hit_flips = T.hit_flips;
		return;
	}
}

/* ---- Hits ---- */

extern "C" __global__ void __miss__radiance()
{
	/* Ox9Hit.obj stays -1 */
}

/* An object-space normal in world space, as Radiance's multv3(ron, f.xfm)
 * followed by normalize(); the placement transforms are rotations, uniform
 * scales and mirrors, for which that equals the normal transform. */
static __forceinline__ __device__ float3 ox9WorldNormal(float3 n, int inst)
{
	if (!params.instances[inst].placed)
		return n;	/* untouched: renormalizing a unit vector with fast math can lengthen it */
	n = optixTransformNormalFromObjectToWorldSpace(n);
	normalizeLen(n);
	return n;
}

/* The fields every hit sets; obj is the geometric object. */
static __forceinline__ __device__ void ox9HitCommon(Ox9Hit *hit, int obj)
{
	hit->t = optixGetRayTmax();
	hit->inst = (int)optixGetInstanceId();
	const int ovr = params.instances[hit->inst].obj;
	hit->obj = ovr >= 0 ? ovr : obj;	/* an instance with a modifier shades its contents */
	hit->pert = make_float3(0.0f, 0.0f, 0.0f);
	hit->u = hit->v = 0.0f;
}

extern "C" __global__ void __closesthit__triangle()
{
	Ox9Hit *hit = ox9GetPrd<Ox9Hit>();
	const unsigned int prim = optixGetPrimitiveIndex();
	const int obj = params.tri_obj[prim];
	ox9HitCommon(hit, obj);
	const Ox9Object &o = params.objects[obj];
	if (!(o.flags & OX9_OF_MESH)) {
		hit->n = ox9WorldNormal(o.normal, hit->inst);
		return;
	}
	/* o_mesh(): normal from the vertex order, then vertex normals and (u,v) */
	const uint3 t = params.indices[prim];
	const float3 v0 = params.vertices[t.x], v1 = params.vertices[t.y], v2 = params.vertices[t.z];
	hit->n = cross(v0 - v2, v1 - v0);
	normalizeLen(hit->n);
	hit->n = ox9WorldNormal(hit->n, hit->inst);
	const Ox9VertAttr &a0 = params.vattr[t.x], &a1 = params.vattr[t.y], &a2 = params.vattr[t.z];
	const int fl = a0.fl & a1.fl & a2.fl;
	if (!(fl & 06))		/* MT_N | MT_UV */
		return;
	const float2 b = optixGetTriangleBarycentrics();
	const float w0 = 1.0f - b.x - b.y, w1 = b.x, w2 = b.y;
	if (fl & 02) {		/* MT_N */
		float3 pn = a0.n * w0 + a1.n * w1 + a2.n * w2;
		normalizeLen(pn);
		pn = ox9WorldNormal(pn, hit->inst);
		if (dot(pn, pn) > 0.0f)
			hit->pert = pn - hit->n;
	}
	if (fl & 04) {		/* MT_UV */
		hit->u = a0.u * w0 + a1.u * w1 + a2.u * w2;
		hit->v = a0.v * w0 + a1.v * w1 + a2.v * w2;
	}
}

extern "C" __global__ void __closesthit__custom()
{
	Ox9Hit *hit = ox9GetPrd<Ox9Hit>();
	ox9HitCommon(hit, params.custom_obj[optixGetPrimitiveIndex()]);
	hit->n = ox9WorldNormal(make_float3(__uint_as_float(optixGetAttribute_0()),
		__uint_as_float(optixGetAttribute_1()), __uint_as_float(optixGetAttribute_2())), hit->inst);
}

/* ---- Custom primitive intersection ---- */

struct D3 { double x, y, z; };
static __forceinline__ __device__ D3 d3(float3 a) { return { a.x, a.y, a.z }; }
static __forceinline__ __device__ D3 operator-(D3 a, D3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static __forceinline__ __device__ D3 operator+(D3 a, D3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static __forceinline__ __device__ D3 operator*(D3 a, double s) { return { a.x * s, a.y * s, a.z * s }; }
static __forceinline__ __device__ double ddot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static __forceinline__ __device__ void report(double t, D3 n, bool inward)
{
	double len = sqrt(ddot(n, n));
	if (len <= 0.0)
		return;
	if (inward)
		len = -len;
	optixReportIntersection((float)t, 0,
		__float_as_uint((float)(n.x / len)), __float_as_uint((float)(n.y / len)), __float_as_uint((float)(n.z / len)));
}

/* Real roots of a t^2 + b t + c, smaller first; false if none. */
static __forceinline__ __device__ bool quadratic(double a, double b, double c, double &t0, double &t1)
{
	if (fabs(a) < 1e-300)
		return false;
	const double disc = b * b - 4.0 * a * c;
	if (disc < 0.0)
		return false;
	const double sq = sqrt(disc);
	const double q = b < 0.0 ? -0.5 * (b - sq) : -0.5 * (b + sq);
	t0 = q / a;
	t1 = q != 0.0 ? c / q : t0;
	if (t0 > t1) {
		const double tmp = t0; t0 = t1; t1 = tmp;
	}
	return true;
}

extern "C" __global__ void __intersection__custom()
{
	const Ox9Object &o = params.objects[params.custom_obj[optixGetPrimitiveIndex()]];
	const D3 org = d3(optixGetObjectRayOrigin());
	const D3 dir = d3(optixGetObjectRayDirection());
	const double tmin = optixGetRayTmin(), tmax = optixGetRayTmax();

	switch (o.otype) {
	case OX9_OBJ_SPHERE:
	case OX9_OBJ_BUBBLE: {
		const D3 oc = org - d3(o.p0);
		const double r = o.r0;
		double t0, t1;
		if (!quadratic(ddot(dir, dir), 2.0 * ddot(oc, dir), ddot(oc, oc) - r * r, t0, t1))
			return;
		const double t = t0 > tmin ? t0 : t1;
		if (t <= tmin || t >= tmax)
			return;
		report(t, oc + dir * t, o.otype == OX9_OBJ_BUBBLE);
		return;
	}
	case OX9_OBJ_RING: {
		const D3 n = d3(o.normal);
		const double denom = ddot(dir, n);
		if (fabs(denom) < 1e-12)
			return;
		const double t = ddot(d3(o.p0) - org, n) / denom;
		if (t <= tmin || t >= tmax)
			return;
		const D3 v = org + dir * t - d3(o.p0);
		const double r2 = ddot(v, v);
		if (r2 < (double)o.r0 * o.r0 || r2 > (double)o.r1 * o.r1)
			return;
		report(t, n, false);
		return;
	}
	default: {	/* cone, cup, cylinder, tube: radius r0 at p0 to r1 at p1 */
		const D3 a = d3(o.normal);	/* unit axis */
		const double len = o.length;
		const double k = ((double)o.r1 - o.r0) / len;
		const D3 w = org - d3(o.p0);
		const double ho = ddot(w, a), hd = ddot(dir, a);
		const D3 q = w - a * ho, e = dir - a * hd;
		const double rr = o.r0 + k * ho;
		double t[2];
		if (!quadratic(ddot(e, e) - k * k * hd * hd, 2.0 * (ddot(q, e) - k * hd * rr), ddot(q, q) - rr * rr, t[0], t[1]))
			return;
		for (int i = 0; i < 2; i++) {
			if (t[i] <= tmin || t[i] >= tmax)
				continue;
			const double h = ho + t[i] * hd;
			if (h < 0.0 || h > len || o.r0 + k * h < 0.0)
				continue;
			const D3 radial = q + e * t[i];
			const double rl = sqrt(ddot(radial, radial));
			if (rl <= 0.0)
				continue;
			const D3 n = radial * (1.0 / rl) - a * k;
			report(t[i], n, o.otype == OX9_OBJ_CUP || o.otype == OX9_OBJ_TUBE);
			return;
		}
		return;
	}
	}
}

/* ---- Irradiance cache records ---- */

/* Never reports a hit: it adds each record that covers the lookup point. */
extern "C" __global__ void __intersection__ambient()
{
	ox9AmbIntersect();
}

/* ---- Exceptions ---- */

extern "C" __global__ void __exception__all()
{
	ox9RecordException(optixGetExceptionCode());
}
