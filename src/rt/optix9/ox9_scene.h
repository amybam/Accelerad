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
	Ox9Buffer vertices, indices, aabbs, instances;
	CUdeviceptr gas_triangles, gas_custom, ias;
	OptixTraversableHandle top;	/* 0 for an empty scene */
	int source_count;
	int lamb;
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

#ifdef __cplusplus
}
#endif
