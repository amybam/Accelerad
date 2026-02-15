/*
 *  ox9_rtrace.c - rtrace entry point for the OptiX 7+ backend.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "source.h"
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

static void setRay(RAY *ray, const Ox9RayData *data, const Ox9Scene *scene)
{
	setcolor(ray->rcol, data->val.x, data->val.y, data->val.z);
	setcolor(ray->mcol, data->mirror.x, data->mirror.y, data->mirror.z);
	ray->rmax = data->max;
	ray->rweight = data->weight;
	ray->rxt = data->length;
	ray->rmt = data->mirrored_length;
	/* first intersection (outputs L, p, N, n, c, s, m and M) */
	ray->rot = data->hit_t >= 0.99f * (float)FHUGE ? FHUGE : data->hit_t;
	ray->rop[0] = data->hit_p.x; ray->rop[1] = data->hit_p.y; ray->rop[2] = data->hit_p.z;
	ray->ron[0] = data->hit_n.x; ray->ron[1] = data->hit_n.y; ray->ron[2] = data->hit_n.z;
	ray->pert[0] = data->hit_pert.x; ray->pert[1] = data->hit_pert.y; ray->pert[2] = data->hit_pert.z;
	ray->rod = data->hit_rod;
	ray->uv[0] = data->hit_u;
	ray->uv[1] = data->hit_v;
	ray->rflips = data->hit_flips;
	ray->rox = NULL;
	if (data->hit_obj >= 0 && (size_t)data->hit_obj < scene->hit_ro_count)
		ray->ro = (OBJREC *)scene->hit_ro[data->hit_obj];
	else if (data->hit_obj <= -2 && -2 - data->hit_obj < nsources)
		ray->ro = source[-2 - data->hit_obj].so;
	else
		ray->ro = NULL;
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
	const size_t size = width * height;
	size_t i;

	if (!size)
		error(USER, "Number of points is zero or not set.");
	if (size > 0xffffffffu)
		error(USER, "too many rays for one GPU launch");
	ox9CheckSettings();

	ox9CreateContext(&ctx);
	ox9SceneBuild(&ctx, &scene);
	ox9TracePipeline(&ctx, &pipe);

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

	ox9AmbientPrepare(&ctx, &pipe, &params, (unsigned int)width, (unsigned int)height);
	ox9Launch(&pipe, &params, (unsigned int)width, (unsigned int)height, 1u);
	ox9AmbientReport();

	ox9BufferDownload(&ray_buffer, data);
	for (i = 0u; i < size; i++)
		setRay(&rays[i], &data[i], &scene);
	free(data);

	ox9BufferFree(&ray_buffer);
	ox9AmbientFree();
	ox9SceneFree(&scene);
	ox9PipelineDestroy(&pipe);
	ox9DestroyContext(&ctx);
}
