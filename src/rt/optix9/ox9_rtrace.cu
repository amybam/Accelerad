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
	const unsigned int index = idx.y * dim.x + idx.x;
	if (index >= params.ray_count)
		return;

	Ox9RayData &ray = params.rays[index];
	if (ray.dir.x == 0.0f && ray.dir.y == 0.0f && ray.dir.z == 0.0f) {	/* bogus ray: empty record */
		ray.val = make_float3(0.0f, 0.0f, 0.0f);
		ray.mirror = ray.val;
		ray.length = ray.mirrored_length = 0.0f;
		return;
	}

	Ox9Tracer T;
	T.rng.init(index, params.seed);
	T.index = index;
	ox9TraceTree(T, ray.origin, ray.dir, ray.max > OX9_FTINY ? ray.max : 0.0f, params.imm_irrad != 0);

	ray.val = T.value;
	ray.mirror = make_float3(0.0f, 0.0f, 0.0f);	/* -or/-ox are not supported yet */
	ray.length = T.length;
	ray.mirrored_length = T.length;
}

/* ---- Hits ---- */

extern "C" __global__ void __miss__radiance()
{
	/* Ox9Hit.obj stays -1 */
}

extern "C" __global__ void __closesthit__triangle()
{
	Ox9Hit *hit = ox9GetPrd<Ox9Hit>();
	hit->t = optixGetRayTmax();
	hit->obj = params.tri_obj[optixGetPrimitiveIndex()];
	hit->n = params.objects[hit->obj].normal;
}

extern "C" __global__ void __closesthit__custom()
{
	Ox9Hit *hit = ox9GetPrd<Ox9Hit>();
	hit->t = optixGetRayTmax();
	hit->obj = params.custom_obj[optixGetPrimitiveIndex()];
	hit->n = make_float3(__uint_as_float(optixGetAttribute_0()),
		__uint_as_float(optixGetAttribute_1()), __uint_as_float(optixGetAttribute_2()));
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

/* ---- Exceptions ---- */

extern "C" __global__ void __exception__all()
{
	ox9RecordException(optixGetExceptionCode());
}
