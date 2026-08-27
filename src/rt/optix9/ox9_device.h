/*
 *  ox9_device.h - device-side helpers shared by the OptiX 7+ programs.
 */

#pragma once

#include <optix.h>
#include "ox9_params.h"

/* Each OptiX module is compiled separately and must define the launch
 * parameters itself (the braced form is a definition, not a declaration). */
extern "C" {
__constant__ Ox9LaunchParams params;
}

/* Per-ray data travels as a 64-bit pointer split over payload registers 0 and 1. */
static __forceinline__ __device__ void ox9PackPointer(void *ptr, unsigned int &p0, unsigned int &p1)
{
	const unsigned long long u = reinterpret_cast<unsigned long long>(ptr);
	p0 = static_cast<unsigned int>(u >> 32);
	p1 = static_cast<unsigned int>(u & 0xffffffffull);
}

template <typename T>
static __forceinline__ __device__ T *ox9GetPrd()
{
	const unsigned long long u = (static_cast<unsigned long long>(optixGetPayload_0()) << 32) | optixGetPayload_1();
	return reinterpret_cast<T *>(u);
}

/* Safe ray start distance for an origin (legacy ray_start()). */
static __forceinline__ __device__ float ox9RayStart(const float3 &origin)
{
	const float len = sqrtf(origin.x * origin.x + origin.y * origin.y + origin.z * origin.z);
	return OX9_RAY_START * fmaxf(1.0f, len);
}

/* Record the first exception of a launch without its launch index: for
 * code outside the inlined trace path (non-inlined functions may not call
 * optixGetLaunchIndex(), and OptiX would inline them again). */
static __forceinline__ __device__ void ox9RecordExceptionAnywhere(int code)
{
	if (atomicAdd(&params.error->count, 1) == 0) {
		params.error->code = code;
		params.error->index[0] = params.error->index[1] = params.error->index[2] = 0xffffffffu;
	}
}

/* Record the first exception of a launch for the host to report. */
static __forceinline__ __device__ void ox9RecordException(int code)
{
	if (atomicAdd(&params.error->count, 1) == 0) {
		const uint3 idx = optixGetLaunchIndex();
		params.error->code = code;
		params.error->index[0] = idx.x;
		params.error->index[1] = idx.y;
		params.error->index[2] = idx.z;
	}
}
