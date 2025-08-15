/*
 *  ox9_rtrace.c - rtrace entry point for the OptiX 7+ backend.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "ox9.h"
#include "ox9_scene.h"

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
	Ox9Scene scene;
	Ox9Buffer ray_buffer;
	Ox9LaunchParams params;
	Ox9RayData *data;
	OptixModule module;
	unsigned int hit_groups[2];
	const size_t size = width * height;
	size_t i;

	if (!size)
		error(USER, "Number of points is zero or not set.");
	if (size > 0xffffffffu)
		error(USER, "too many rays for one GPU launch");
	if (ambounce > 0 && ambdiv > 0) {
		if (ambacc > FTINY)
			error(USER, "-ab > 0 with -aa > 0 needs the irradiance cache, which the OptiX 9 "
				"backend does not have yet (port phase 6); use -aa 0 for brute-force sampling, "
				"or -g- to run on the CPU");
		if (ambssamp > 0)
			error(WARNING, "the OptiX 9 backend does not super-sample the ambient "
				"hemisphere; results are as with -as 0");
	}

	ox9CreateContext(&ctx);
	ox9SceneBuild(&ctx, &scene);

	/* Pipeline: one ray type; hit group record 0 for triangles, 1 for custom primitives */
	ox9PipelineInit(&pipe, &ctx, 0u);
	module = ox9LoadModule(&pipe, "ox9_rtrace");
	ox9SetRaygen(&pipe, module, "__raygen__rtrace");
	ox9SetException(&pipe, module, "__exception__all");
	ox9SetMiss(&pipe, OX9_RAY_RADIANCE, module, "__miss__radiance");
	hit_groups[0] = ox9AddHitgroup(&pipe, module, "__closesthit__triangle", NULL, NULL, NULL, NULL);
	hit_groups[1] = ox9AddHitgroup(&pipe, module, "__closesthit__custom", NULL, NULL, module, "__intersection__custom");
	ox9PipelineLink(&pipe, 1u);	/* ray trees are walked iteratively in ray generation */
	ox9BuildSbt(&pipe, 2u, hit_groups, NULL);

	/* Rays */
	data = (Ox9RayData *)malloc(sizeof(Ox9RayData) * size);
	if (!data)
		error(SYSTEM, "out of memory in computeOptix");
	for (i = 0u; i < size; i++)
		getRay(&data[i], &rays[i]);
	ox9BufferCreate(&ray_buffer, sizeof(Ox9RayData), size);
	ox9BufferUpload(&ray_buffer, data);

	memset(&params, 0, sizeof(params));
	ox9SceneParams(&scene, &params);
	ox9SettingsParams(&params);
	params.rays = (Ox9RayData *)ray_buffer.ptr;
	params.ray_count = (unsigned int)size;
	params.imm_irrad = imm_irrad ? 1 : 0;

	ox9Launch(&pipe, &params, (unsigned int)width, (unsigned int)height, 1u);

	ox9BufferDownload(&ray_buffer, data);
	for (i = 0u; i < size; i++)
		setRay(&rays[i], &data[i]);
	free(data);

	ox9BufferFree(&ray_buffer);
	ox9SceneFree(&scene);
	ox9PipelineDestroy(&pipe);
	ox9DestroyContext(&ctx);
}
