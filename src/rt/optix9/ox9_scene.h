/*
 *  ox9_scene.h - Radiance scene on the GPU for the OptiX 7+ backend.
 */

#pragma once

#include "ox9.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	Ox9Buffer objects, tri_obj, custom_obj, materials, functions, sources;
	Ox9Buffer mods, func_code;	/* patterns and textures, compiled .cal functions */
	Ox9Buffer data, words;		/* data arrays and pictures; their values, texts and fonts */
	Ox9Buffer vertices, indices, aabbs, instances;
	Ox9Buffer placements;		/* Ox9Instance per instance ID */
	Ox9Buffer vattr;			/* mesh vertex attributes (empty without meshes) */
	CUdeviceptr *gas_bufs, ias;	/* one GAS per geometry set and kind */
	int gas_count;
	OptixTraversableHandle top;	/* 0 for an empty scene */
	int source_count;
	int lamb;
	int scatter_mat;
	Ox9Buffer pmap_photons[2];	/* photon maps: ambPmap()'s and the caustic one */
	Ox9PhotonMap pmaps[2];
	int pmap_on, pmap_srcskip;
	void **hit_ro;			/* host: OBJREC *, r->ro of a hit on each object (Ox9RayData.hit_obj) */
	size_t hit_ro_count;
} Ox9Scene;

/* Translate the loaded octree (objects, materials, sources) and build its
 * acceleration structures. Warns about anything the GPU cannot render. */
void ox9SceneBuild(Ox9Context *ctx, Ox9Scene *scene);
void ox9SceneFree(Ox9Scene *scene);

/* Point the launch parameters at the scene. */
void ox9SceneParams(const Ox9Scene *scene, Ox9LaunchParams *params);
/* Copy Radiance's ray settings (-lw, -lr, -bv, -dv, -i, -st, -ss, -dj, -ds, -av). */
void ox9SettingsParams(Ox9LaunchParams *params);

/* rcontrib sets this before ox9SceneBuild(): the index of a tracked modifier
 * (Ox9Object.cmod, Ox9Source.cmod), or -1. */
extern int (*ox9TrackedModifier)(int mod);

/* stop or warn about settings the backend does not support. */
void ox9CheckSettings(void);
/* the ray-tracing pipeline (ox9_rtrace.cu) used by rtrace and rcontrib. */
void ox9TracePipeline(Ox9Context *ctx, Ox9Pipeline *pipe);

/* Irradiance cache (ox9_ambient.c). Before a launch of the trace pipeline
 * over width x height rays in params, make the records its lookups need;
 * does nothing without -aa > 0. Records stay for later launches until
 * ox9AmbientFree(). ox9AmbientReport() prints statistics for -gv. */
void ox9AmbientPrepare(Ox9Context *ctx, Ox9Pipeline *pipe, Ox9LaunchParams *params, unsigned int width, unsigned int height);
void ox9AmbientReport(void);
void ox9AmbientFree(void);

#ifdef __cplusplus
}
#endif
