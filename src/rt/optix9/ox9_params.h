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

typedef struct {
	OptixTraversableHandle top;	/* scene; 0 = empty scene (every ray misses) */

	/* rtrace */
	Ox9RayData *rays;
	unsigned int ray_count;

	/* Shared settings */
	float3 miss_color;			/* placeholder background until sources/sky are ported */
	float minweight;			/* -lw */
	int maxdepth;				/* -lr */

	Ox9ErrorRecord *error;		/* device exception record, always set */
} Ox9LaunchParams;

#ifdef __cplusplus
}
#endif
