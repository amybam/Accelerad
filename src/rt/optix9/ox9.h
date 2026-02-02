/*
 *  ox9.h - host-side helpers for the OptiX 7+ backend (context, device
 *  buffers, modules, pipelines, shader binding tables, launches).
 *
 *  This layer replaces the OptiX 6 helpers in optix_util.c. All errors go
 *  through Radiance's error(), so a failed OptiX or CUDA call stops the
 *  program with a message instead of producing silent wrong output.
 */

#pragma once

#include <stddef.h>
#include <time.h>
#include <optix.h>
#include <cuda_runtime_api.h>

#include "ox9_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Error checking ---- */

void ox9CheckOptix(OptixResult result, const char *call, const char *file, int line);
void ox9CheckCuda(cudaError_t result, const char *call, const char *file, int line);

#define OX9_CHECK(call)	ox9CheckOptix((call), #call, __FILE__, __LINE__)
#define CUDA_CHECK(call)	ox9CheckCuda((call), #call, __FILE__, __LINE__)

/* ---- Context ---- */

typedef struct {
	OptixDeviceContext optix;
	cudaStream_t stream;
	int device;
	char device_name[256];
	int sm_major, sm_minor;
	unsigned int rtcore_version;
	unsigned int max_trace_depth;
	Ox9ErrorRecord *error;		/* device memory, cleared before each launch */
	double t_create;			/* wall-clock seconds, reported with -gv 1 */
	double t_start;				/* when context creation began */
	double t_modules;			/* module compile/load and pipeline link */
	double t_launches;			/* optixLaunch() until the results are back */
	unsigned int launches;
} Ox9Context;

double ox9Seconds(void);

void ox9CreateContext(Ox9Context *ctx);
void ox9DestroyContext(Ox9Context *ctx);

/* ---- Device buffers ---- */

typedef struct {
	CUdeviceptr ptr;
	size_t elem_size;
	size_t count;
} Ox9Buffer;

void ox9BufferCreate(Ox9Buffer *buf, size_t elem_size, size_t count);
void ox9BufferUpload(Ox9Buffer *buf, const void *host);
void ox9BufferDownload(const Ox9Buffer *buf, void *host);
void ox9BufferClear(Ox9Buffer *buf);
void ox9BufferFree(Ox9Buffer *buf);

/* ---- Pipelines ---- */

#define OX9_MAX_MODULES	16
#define OX9_MAX_GROUPS	64

typedef struct {
	Ox9Context *ctx;
	OptixModuleCompileOptions module_options;
	OptixPipelineCompileOptions compile_options;
	OptixModule modules[OX9_MAX_MODULES];
	unsigned int module_count;

	OptixProgramGroup raygen;
	OptixProgramGroup exception;
	OptixProgramGroup miss[OX9_RAY_TYPE_COUNT];
	OptixProgramGroup hitgroups[OX9_MAX_GROUPS];
	unsigned int hitgroup_count;

	OptixPipeline pipeline;
	unsigned int max_trace_depth;

	size_t record_data_size;	/* bytes of user data after each SBT record header */
	size_t record_stride;
	CUdeviceptr sbt_memory;
	OptixShaderBindingTable sbt;

	CUdeviceptr params;			/* device copy of the launch parameters */
} Ox9Pipeline;

/* Start a pipeline. record_data_size is the size of the per-record data in
 * the shader binding table (0 for header-only records). */
void ox9PipelineInit(Ox9Pipeline *p, Ox9Context *ctx, size_t record_data_size);

/* Load NAME.optixir (or, failing that, NAME.ptx) from RAYPATH. */
OptixModule ox9LoadModule(Ox9Pipeline *p, const char *name);

void ox9SetRaygen(Ox9Pipeline *p, OptixModule m, const char *entry);
void ox9SetException(Ox9Pipeline *p, OptixModule m, const char *entry);
void ox9SetMiss(Ox9Pipeline *p, unsigned int ray_type, OptixModule m, const char *entry);
/* Add a hit group; returns its index for ox9BuildSbt(). Null modules are allowed. */
unsigned int ox9AddHitgroup(Ox9Pipeline *p, OptixModule ch, const char *ch_entry,
	OptixModule ah, const char *ah_entry, OptixModule is, const char *is_entry);

/* Link the pipeline and size its stacks for the given trace depth. */
void ox9PipelineLink(Ox9Pipeline *p, unsigned int max_trace_depth);

/* Build the shader binding table. Record i of the hit group table uses hit
 * group group_index[i] and copies record_data_size bytes from
 * data + i * record_data_size (data may be NULL). */
void ox9BuildSbt(Ox9Pipeline *p, unsigned int hit_record_count, const unsigned int *group_index, const void *data);

/* Upload params, launch, wait, and report any device exception as an error. */
void ox9Launch(Ox9Pipeline *p, Ox9LaunchParams *params, unsigned int width, unsigned int height, unsigned int depth);

void ox9PipelineDestroy(Ox9Pipeline *p);

/* ---- Misc ---- */

void ox9PrintDeviceInfo(const Ox9Context *ctx);

/* Convert a Radiance double[3] (NULL gives zero) to a CUDA float3. */
float3 make_float3_host(const double *v);

/* OptiX trace depth for Radiance's -lr setting: |lr| + 1 for the primary ray,
 * or the device limit when lr is 0 (no limit). ox9PipelineLink() clamps. */
unsigned int ox9TraceDepth(const Ox9Context *ctx, int lr);

#ifdef __cplusplus
}
#endif
