/*
 *  ox9_rtrace.cu - OptiX 7+ programs for rtrace.
 *
 *  Phase 1 scaffold: rays are traced against params.top (0 = empty scene),
 *  misses return params.miss_color and the closest hit returns black. Scene
 *  translation, materials, sources and sky arrive in phase 2.
 */

#include "ox9_device.h"

struct PerRayDataRadiance {
	float3 result;
	float3 mirror;
	float distance;
	float mirror_distance;
	float tmax;
	float weight;
	int depth;
};

extern "C" __global__ void __raygen__rtrace()
{
	const uint3 idx = optixGetLaunchIndex();
	const uint3 dim = optixGetLaunchDimensions();
	const unsigned int i = idx.y * dim.x + idx.x;
	if (i >= params.ray_count)
		return;

	Ox9RayData &ray = params.rays[i];

	PerRayDataRadiance prd;
	prd.result = prd.mirror = make_float3(0.0f, 0.0f, 0.0f);
	prd.distance = prd.mirror_distance = OX9_RAY_END;
	prd.weight = 1.0f;
	prd.depth = 0;

	/* Zero or negative aft clipping distance means unlimited. */
	prd.tmax = ray.max > 1e-6f ? ray.max : OX9_RAY_END;

	/* A zero direction marks a bogus ray (rtrace flush request). */
	const float dlen2 = ray.dir.x * ray.dir.x + ray.dir.y * ray.dir.y + ray.dir.z * ray.dir.z;
	if (dlen2 > 0.0f) {
		unsigned int p0, p1;
		ox9PackPointer(&prd, p0, p1);
		optixTrace(params.top, ray.origin, ray.dir, ox9RayStart(ray.origin), prd.tmax, 0.0f,
			OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
			OX9_RAY_RADIANCE, OX9_RAY_TYPE_COUNT, OX9_RAY_RADIANCE, p0, p1);
	}

	ray.val = prd.result;
	ray.length = prd.distance;
	ray.mirror = prd.mirror;
	ray.mirrored_length = prd.mirror_distance;
	ray.weight = prd.weight;
}

extern "C" __global__ void __miss__radiance()
{
	PerRayDataRadiance *prd = ox9GetPrd<PerRayDataRadiance>();
	prd->result = params.miss_color;
	prd->mirror = make_float3(0.0f, 0.0f, 0.0f);
	prd->distance = prd->mirror_distance = prd->tmax;
}

extern "C" __global__ void __closesthit__radiance()
{
	/* Placeholder until materials are ported (phase 2). */
	PerRayDataRadiance *prd = ox9GetPrd<PerRayDataRadiance>();
	prd->result = make_float3(0.0f, 0.0f, 0.0f);
	prd->distance = optixGetRayTmax();
}

extern "C" __global__ void __exception__all()
{
	ox9RecordException(optixGetExceptionCode());
}
