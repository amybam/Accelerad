/*
 *  ox9_rtrace.c - rtrace entry point for the OptiX 7+ backend.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "ox9.h"

/* Phase 1: the pipeline runs, but the scene is not translated yet, so every
 * ray misses. Refuse to print those values unless the caller explicitly asks
 * for a plumbing test, so nobody mistakes them for results. */
#define OX9_INCOMPLETE_ENV	"ACCELERAD_ALLOW_INCOMPLETE_GPU"

static float3 colorToFloat3(const COLOR c)
{
	float3 f;
	f.x = colval(c, RED); f.y = colval(c, GRN); f.z = colval(c, BLU);
	return f;
}

static void getRay(Ox9RayData *data, const RAY *ray)
{
	data->origin = make_float3_host(ray->rorg);
	data->dir = make_float3_host(ray->rdir);
	data->val = colorToFloat3(ray->rcol);
	data->mirror = colorToFloat3(ray->mcol);
	data->max = (float)ray->rmax;
	data->weight = (float)ray->rweight;
	data->length = (float)ray->rxt;
	data->mirrored_length = (float)ray->rmt;
}

static void setRay(RAY *ray, const Ox9RayData *data)
{
	setcolor(ray->rcol, data->val.x, data->val.y, data->val.z);
	setcolor(ray->mcol, data->mirror.x, data->mirror.y, data->mirror.z);
	ray->rmax = data->max;
	ray->rweight = data->weight;
	ray->rxt = data->length;
	ray->rmt = data->mirrored_length;
}

/**
 * Trace the cached rays on the GPU, as rtrace would on the CPU.
 */
void computeOptix(const size_t width, const size_t height, const unsigned int imm_irrad, RAY *rays)
{
	Ox9Context ctx;
	Ox9Pipeline pipe;
	Ox9Buffer ray_buffer;
	Ox9LaunchParams params;
	Ox9RayData *data;
	OptixModule module;
	unsigned int hit_group;
	const size_t size = width * height;
	const char *allow = getenv(OX9_INCOMPLETE_ENV);
	size_t i;

	if (!size)
		error(USER, "Number of points is zero or not set.");
	if (size > 0xffffffffu)
		error(USER, "too many rays for one GPU launch");
	if (imm_irrad)
		error(USER, "-I is not yet supported by the OptiX 9 backend (use -g- to run on the CPU)");

	ox9CreateContext(&ctx);

	/* Pipeline */
	ox9PipelineInit(&pipe, &ctx, 0u);
	module = ox9LoadModule(&pipe, "ox9_rtrace");
	ox9SetRaygen(&pipe, module, "__raygen__rtrace");
	ox9SetException(&pipe, module, "__exception__all");
	ox9SetMiss(&pipe, OX9_RAY_RADIANCE, module, "__miss__radiance");
	hit_group = ox9AddHitgroup(&pipe, module, "__closesthit__radiance", NULL, NULL, NULL, NULL);
	ox9PipelineLink(&pipe, ox9TraceDepth(&ctx, maxdepth));
	ox9BuildSbt(&pipe, 1u, &hit_group, NULL);

	/* Rays */
	data = (Ox9RayData *)malloc(sizeof(Ox9RayData) * size);
	if (!data)
		error(SYSTEM, "out of memory in computeOptix");
	for (i = 0u; i < size; i++)
		getRay(&data[i], &rays[i]);
	ox9BufferCreate(&ray_buffer, sizeof(Ox9RayData), size);
	ox9BufferUpload(&ray_buffer, data);

	memset(&params, 0, sizeof(params));
	params.top = 0;	/* scene translation arrives in phase 2 */
	params.rays = (Ox9RayData *)ray_buffer.ptr;
	params.ray_count = (unsigned int)size;
	params.miss_color = make_float3_host(NULL);
	params.minweight = (float)minweight;
	params.maxdepth = maxdepth;

	ox9Launch(&pipe, &params, (unsigned int)width, (unsigned int)height, 1u);

	ox9BufferDownload(&ray_buffer, data);

	/* Clean up GPU state before deciding what to report. */
	ox9BufferFree(&ray_buffer);
	ox9PipelineDestroy(&pipe);
	ox9DestroyContext(&ctx);

	if (!allow || !*allow || *allow == '0') {
		free(data);
		error(USER, "the OptiX 9 GPU backend cannot trace scenes yet (port phase 1); "
			"use -g- to run on the CPU, or set " OX9_INCOMPLETE_ENV "=1 for a plumbing test");
	}
	error(WARNING, "OptiX 9 backend is incomplete: GPU results ignore the scene (" OX9_INCOMPLETE_ENV " is set)");

	for (i = 0u; i < size; i++)
		setRay(&rays[i], &data[i]);
	free(data);
}
