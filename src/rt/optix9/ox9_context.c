/*
 *  ox9_context.c - OptiX 7+ host layer: context, buffers, modules,
 *  pipelines, shader binding tables and launches.
 */

#include "accelerad_copyright.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <sys/time.h>
#endif

#include "rtio.h"
#include "paths.h"		/* R_OK for getpath() */
#include "rterror.h"

#include <optix_function_table_definition.h>	/* exactly once per program */
#include <optix_stubs.h>
/* optix_stack_size.h is C++ only; its two helpers are re-implemented below. */

#include "ox9.h"

extern int optix_verbosity;	/* -gv, defined in renderopts.c */

static char ox9_log[8192];
static char ox9_msg[sizeof(ox9_log) + 1024];	/* Radiance's errmsg is only 512 bytes */

static void accumulateStackSizes(OptixProgramGroup group, OptixStackSizes *sizes, OptixPipeline pipeline);
static void computeStackSizes(const OptixStackSizes *s, unsigned int max_trace_depth, unsigned int max_cc_depth,
	unsigned int max_dc_depth, unsigned int *dc_from_traversal, unsigned int *dc_from_state, unsigned int *continuation);

/* ---- Errors ---- */

void ox9CheckOptix(OptixResult result, const char *call, const char *file, int line)
{
	if (result == OPTIX_SUCCESS)
		return;
	snprintf(ox9_msg, sizeof(ox9_msg), "OptiX error %s (%d): %s\n(%s:%d)%s%s",
		optixGetErrorName(result), (int)result, call, file, line,
		ox9_log[0] ? "\nlog: " : "", ox9_log);
	error(INTERNAL, ox9_msg);
}

void ox9CheckCuda(cudaError_t result, const char *call, const char *file, int line)
{
	if (result == cudaSuccess)
		return;
	snprintf(ox9_msg, sizeof(ox9_msg), "CUDA error %s (%d): %s\n(%s:%d)",
		cudaGetErrorString(result), (int)result, call, file, line);
	error(INTERNAL, ox9_msg);
}

/* Log size for calls that return a compiler/linker log. */
#define OX9_LOG_ARGS	ox9_log, &ox9_log_size

/* Clear the log after a successful compile/link call. The log callback
 * already printed its content at the verbosity chosen with -gv. */
static void flushLog(const char *what)
{
	(void)what;
	ox9_log[0] = '\0';
}

static void logCallback(unsigned int level, const char *tag, const char *message, void *cbdata)
{
	if (erract[WARNING].pf && message && *message) {	/* may run on several compile threads */
		char msg[2048];
		const size_t n = strlen(message);
		snprintf(msg, sizeof(msg), "OptiX [%u][%s]: %s%s", level, tag, message, message[n - 1] == '\n' ? "" : "\n");
		(*erract[WARNING].pf)(msg);
	}
}

/* ---- Context ---- */

void ox9CreateContext(Ox9Context *ctx)
{
	OptixResult init;
	OptixDeviceContextOptions options;
	struct cudaDeviceProp prop;
	int count = 0;

	memset(ctx, 0, sizeof(*ctx));
	ctx->t_start = ox9Seconds();

	if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
		error(USER, "no CUDA-capable GPU found (use -g- to run on the CPU)");
	ctx->device = 0;
	CUDA_CHECK(cudaSetDevice(ctx->device));
	CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx->device));
	strncpy(ctx->device_name, prop.name, sizeof(ctx->device_name) - 1);
	ctx->sm_major = prop.major;
	ctx->sm_minor = prop.minor;
	CUDA_CHECK(cudaFree(0));	/* create the CUDA context */
	CUDA_CHECK(cudaStreamCreate(&ctx->stream));

	init = optixInit();
	if (init != OPTIX_SUCCESS) {
		snprintf(ox9_msg, sizeof(ox9_msg), "cannot load OptiX from the graphics driver (%s); this build needs a driver with OptiX %d.%d support (use -g- to run on the CPU)",
			optixGetErrorName(init), OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100);
		error(SYSTEM, ox9_msg);
	}

	memset(&options, 0, sizeof(options));
	options.logCallbackFunction = logCallback;
	options.logCallbackLevel = optix_verbosity > 0 ? 4 : 2;	/* 2 = errors and warnings */
#ifdef ACCELERAD_DEBUG
	options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
#else
	if (getenv("ACCELERAD_OPTIX_VALIDATE"))
		options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
#endif
	OX9_CHECK(optixDeviceContextCreate(0, &options, &ctx->optix));	/* 0 = current CUDA context */
	OX9_CHECK(optixDeviceContextGetProperty(ctx->optix, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,
		&ctx->rtcore_version, sizeof(ctx->rtcore_version)));
	OX9_CHECK(optixDeviceContextGetProperty(ctx->optix, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRACE_DEPTH,
		&ctx->max_trace_depth, sizeof(ctx->max_trace_depth)));

	CUDA_CHECK(cudaMalloc((void **)&ctx->error, sizeof(Ox9ErrorRecord)));
	ctx->t_create = ox9Seconds() - ctx->t_start;

	if (optix_verbosity > 0)
		ox9PrintDeviceInfo(ctx);
}

void ox9DestroyContext(Ox9Context *ctx)
{
	if (optix_verbosity > 0 && ctx->t_start > 0.0) {
		const double total = ox9Seconds() - ctx->t_start;
		snprintf(ox9_msg, sizeof(ox9_msg),
			"GPU time: %.3f s = context %.3f s + GPU programs %.3f s + %u launch(es) %.3f s + scene, transfers and host %.3f s\n",
			total, ctx->t_create, ctx->t_modules, ctx->launches, ctx->t_launches,
			total - ctx->t_create - ctx->t_modules - ctx->t_launches);
		if (erract[WARNING].pf)
			(*erract[WARNING].pf)(ox9_msg);
	}
	if (ctx->error)
		cudaFree(ctx->error);
	if (ctx->optix)
		optixDeviceContextDestroy(ctx->optix);
	if (ctx->stream)
		cudaStreamDestroy(ctx->stream);
	memset(ctx, 0, sizeof(*ctx));
}

void ox9PrintDeviceInfo(const Ox9Context *ctx)
{
	if (!erract[WARNING].pf)
		return;
	snprintf(ox9_msg, sizeof(ox9_msg), "OptiX %d.%d.%d on %s (sm_%d%d), RT core version %u, max trace depth %u\n",
		OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100, OPTIX_VERSION % 100,
		ctx->device_name, ctx->sm_major, ctx->sm_minor, ctx->rtcore_version, ctx->max_trace_depth);
	(*erract[WARNING].pf)(ox9_msg);
}

/* ---- Buffers ---- */

void ox9BufferCreate(Ox9Buffer *buf, size_t elem_size, size_t count)
{
	buf->elem_size = elem_size;
	buf->count = count;
	buf->ptr = 0;
	if (elem_size * count)
		CUDA_CHECK(cudaMalloc((void **)&buf->ptr, elem_size * count));
}

void ox9BufferUpload(Ox9Buffer *buf, const void *host)
{
	if (buf->elem_size * buf->count)
		CUDA_CHECK(cudaMemcpy((void *)buf->ptr, host, buf->elem_size * buf->count, cudaMemcpyHostToDevice));
}

void ox9BufferDownload(const Ox9Buffer *buf, void *host)
{
	if (buf->elem_size * buf->count)
		CUDA_CHECK(cudaMemcpy(host, (const void *)buf->ptr, buf->elem_size * buf->count, cudaMemcpyDeviceToHost));
}

void ox9BufferClear(Ox9Buffer *buf)
{
	if (buf->elem_size * buf->count)
		CUDA_CHECK(cudaMemset((void *)buf->ptr, 0, buf->elem_size * buf->count));
}

void ox9BufferFree(Ox9Buffer *buf)
{
	if (buf->ptr)
		CUDA_CHECK(cudaFree((void *)buf->ptr));
	buf->ptr = 0;
	buf->count = 0;
}

/* ---- Pipelines ---- */

void ox9PipelineInit(Ox9Pipeline *p, Ox9Context *ctx, size_t record_data_size)
{
	memset(p, 0, sizeof(*p));
	p->ctx = ctx;
	p->record_data_size = record_data_size;

	p->module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
#ifdef ACCELERAD_DEBUG
	p->module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
	p->module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
#else
	p->module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
	p->module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
#endif
	{	/* ACCELERAD_OPTIX_OPT=0..3 overrides the optimization level */
		const char *opt = getenv("ACCELERAD_OPTIX_OPT");
		if (opt && *opt >= '0' && *opt <= '3')
			p->module_options.optLevel = (OptixCompileOptimizationLevel)(OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 + (*opt - '0'));
	}

	p->compile_options.usesMotionBlur = 0;
	p->compile_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
	p->compile_options.numPayloadValues = 2;	/* pointer to per-ray data */
	p->compile_options.numAttributeValues = 3;	/* custom primitives report their normal */
	p->compile_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW | OPTIX_EXCEPTION_FLAG_TRACE_DEPTH;
#ifdef ACCELERAD_DEBUG
	p->compile_options.exceptionFlags |= OPTIX_EXCEPTION_FLAG_DEBUG;
#endif
	p->compile_options.pipelineLaunchParamsVariableName = "params";
	p->compile_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

	CUDA_CHECK(cudaMalloc((void **)&p->params, sizeof(Ox9LaunchParams)));
}

static char *readFile(const char *path, size_t *length)
{
	FILE *f;
	char *data;
	long n;

	if ((f = fopen(path, "rb")) == NULL)
		return NULL;
	fseek(f, 0, SEEK_END);
	n = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (n <= 0 || (data = (char *)malloc((size_t)n + 1)) == NULL) {
		fclose(f);
		return NULL;
	}
	if (fread(data, 1, (size_t)n, f) != (size_t)n) {
		free(data);
		fclose(f);
		return NULL;
	}
	data[n] = '\0';
	fclose(f);
	*length = (size_t)n;
	return data;
}

/* ---- Parallel module compilation ----
 * optixModuleCreateWithTasks() splits the compile into tasks that may spawn
 * more; a pool of threads (one per logical processor) runs them. The
 * calling thread waits and, if the compile is not cached and takes a
 * while, says so once. */

#define OX9_TASK_SPAWN	64	/* most new tasks per optixTaskExecute() */

typedef struct {
	OptixTask *queue;
	int count, size;		/* queued tasks */
	int running;			/* tasks being executed */
	int failed;
#ifdef _WIN32
	CRITICAL_SECTION lock;
	CONDITION_VARIABLE cond;
#else
	pthread_mutex_t lock;
	pthread_cond_t cond;
#endif
} Ox9TaskPool;

#ifdef _WIN32
#define POOL_LOCK(q)	EnterCriticalSection(&(q)->lock)
#define POOL_UNLOCK(q)	LeaveCriticalSection(&(q)->lock)
#define POOL_WAKE(q)	WakeAllConditionVariable(&(q)->cond)
#define POOL_WAIT(q)	SleepConditionVariableCS(&(q)->cond, &(q)->lock, INFINITE)
#else
#define POOL_LOCK(q)	pthread_mutex_lock(&(q)->lock)
#define POOL_UNLOCK(q)	pthread_mutex_unlock(&(q)->lock)
#define POOL_WAKE(q)	pthread_cond_broadcast(&(q)->cond)
#define POOL_WAIT(q)	pthread_cond_wait(&(q)->cond, &(q)->lock)
#endif

/* Wait on the pool for at most ms milliseconds (lock held). */
static void poolWaitTimed(Ox9TaskPool *q, unsigned int ms)
{
#ifdef _WIN32
	SleepConditionVariableCS(&q->cond, &q->lock, ms);
#else
	struct timeval now;
	struct timespec until;
	gettimeofday(&now, NULL);
	until.tv_sec = now.tv_sec + ms / 1000;
	until.tv_nsec = now.tv_usec * 1000L + (long)(ms % 1000) * 1000000L;
	if (until.tv_nsec >= 1000000000L) {
		until.tv_sec++;
		until.tv_nsec -= 1000000000L;
	}
	pthread_cond_timedwait(&q->cond, &q->lock, &until);
#endif
}

static void poolPush(Ox9TaskPool *q, const OptixTask *tasks, int n)
{
	if (q->count + n > q->size) {
		int size = q->size ? q->size : 256;
		OptixTask *grown;
		while (size < q->count + n)
			size *= 2;
		grown = (OptixTask *)realloc(q->queue, size * sizeof(OptixTask));
		if (!grown) {
			q->failed = 1;
			return;
		}
		q->queue = grown;
		q->size = size;
	}
	memcpy(q->queue + q->count, tasks, n * sizeof(OptixTask));
	q->count += n;
}

#ifdef _WIN32
static DWORD WINAPI poolWorker(LPVOID arg)
#else
static void *poolWorker(void *arg)
#endif
{
	Ox9TaskPool *q = (Ox9TaskPool *)arg;
	OptixTask spawned[OX9_TASK_SPAWN];
	POOL_LOCK(q);
	for ( ; ; ) {
		OptixTask task;
		unsigned int n = 0;
		OptixResult r;
		while (!q->count && q->running && !q->failed)
			POOL_WAIT(q);
		if (!q->count || q->failed)
			break;		/* nothing queued and nothing running: done */
		task = q->queue[--q->count];
		q->running++;
		POOL_UNLOCK(q);
		r = optixTaskExecute(task, spawned, OX9_TASK_SPAWN, &n);
		POOL_LOCK(q);
		q->running--;
		if (r != OPTIX_SUCCESS)
			q->failed = 1;
		else if (n)
			poolPush(q, spawned, (int)n);
		POOL_WAKE(q);
	}
	POOL_UNLOCK(q);
	return 0;
}

static int processorCount(void)
{
	const char *env = getenv("ACCELERAD_COMPILE_THREADS");
	int n;
	if (env && (n = atoi(env)) > 0)
		return n;
#ifdef _WIN32
	n = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
	n = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
	return n < 1 ? 1 : n > 64 ? 64 : n;
}

/* Run the tasks of a module compile started with first; returns nonzero on
 * failure. Prints a note if the compile takes more than a few seconds. */
static int runCompileTasks(OptixTask first, const char *path)
{
	Ox9TaskPool q;
	const int nthreads = processorCount();
	const double t0 = ox9Seconds();
	int i, started = 0, told = 0, failed;
#ifdef _WIN32
	HANDLE threads[64];
	InitializeCriticalSection(&q.lock);
	InitializeConditionVariable(&q.cond);
#else
	pthread_t threads[64];
	pthread_mutex_init(&q.lock, NULL);
	pthread_cond_init(&q.cond, NULL);
#endif
	q.queue = NULL;
	q.count = q.size = q.running = q.failed = 0;
	poolPush(&q, &first, 1);
	for (i = 0; i < nthreads; i++) {
#ifdef _WIN32
		if ((threads[started] = CreateThread(NULL, 0, poolWorker, &q, 0, NULL)) != NULL)
			started++;
#else
		if (!pthread_create(&threads[started], NULL, poolWorker, &q))
			started++;
#endif
	}
	if (!started)
		poolWorker(&q);	/* no threads: compile here */
	POOL_LOCK(&q);
	while ((q.count || q.running) && !q.failed) {
		poolWaitTimed(&q, 500);
		if (!told && ox9Seconds() - t0 > 3.0 && (q.count || q.running) && !q.failed) {
			told = 1;
			POOL_UNLOCK(&q);
			if (erract[WARNING].pf) {
				snprintf(ox9_msg, sizeof(ox9_msg), "compiling GPU programs (%s) for this GPU and driver"
					" on %d threads; this happens once after an install or driver update\n", path, started);
				(*erract[WARNING].pf)(ox9_msg);
			}
			POOL_LOCK(&q);
		}
	}
	POOL_UNLOCK(&q);
	for (i = 0; i < started; i++) {
#ifdef _WIN32
		WaitForSingleObject(threads[i], INFINITE);
		CloseHandle(threads[i]);
#else
		pthread_join(threads[i], NULL);
#endif
	}
	failed = q.failed;
	free(q.queue);
#ifdef _WIN32
	DeleteCriticalSection(&q.lock);
#else
	pthread_mutex_destroy(&q.lock);
	pthread_cond_destroy(&q.cond);
#endif
	if (told && erract[WARNING].pf) {
		snprintf(ox9_msg, sizeof(ox9_msg), "GPU programs compiled in %.0f s\n", ox9Seconds() - t0);
		(*erract[WARNING].pf)(ox9_msg);
	}
	return failed;
}

OptixModule ox9LoadModule(Ox9Pipeline *p, const char *name)
{
	char file[256], path[1024];
	char *fp, *data;
	size_t length = 0, ox9_log_size = sizeof(ox9_log);
	OptixModule module;
	double t;

	if (p->module_count >= OX9_MAX_MODULES)
		error(INTERNAL, "too many OptiX modules");

	/* PTX (what the build makes; see src/rt/CMakeLists.txt), else OptiX-IR.
	 * PTX first, so that an OptiX-IR file left from an older install does
	 * not shadow it. */
	sprintf(file, "%s.ptx", name);
	fp = getpath(file, getenv("RAYPATH"), R_OK);
	if (!fp) {
		sprintf(file, "%s.optixir", name);
		fp = getpath(file, getenv("RAYPATH"), R_OK);
	}
	if (!fp) {
		snprintf(ox9_msg, sizeof(ox9_msg), "GPU program %s.ptx not found in RAYPATH (add Accelerad's lib folder to RAYPATH)", name);
		error(SYSTEM, ox9_msg);
	}
	strncpy(path, fp, sizeof(path) - 1);
	path[sizeof(path) - 1] = '\0';
	if ((data = readFile(path, &length)) == NULL) {
		snprintf(ox9_msg, sizeof(ox9_msg), "cannot read GPU program %s", path);
		error(SYSTEM, ox9_msg);
	}

	ox9_log[0] = '\0';
	t = ox9Seconds();
	{
		OptixTask first;
		OptixModuleCompileState state = OPTIX_MODULE_COMPILE_STATE_FAILED;
		const char *tasks = getenv("ACCELERAD_COMPILE_TASKS");
		if (tasks && *tasks == '0') {	/* one call, on this thread */
			OX9_CHECK(optixModuleCreate(p->ctx->optix, &p->module_options, &p->compile_options,
				data, length, OX9_LOG_ARGS, &module));
			state = OPTIX_MODULE_COMPILE_STATE_COMPLETED;
		} else {
			OX9_CHECK(optixModuleCreateWithTasks(p->ctx->optix, &p->module_options, &p->compile_options,
				data, length, OX9_LOG_ARGS, &module, &first));
			OX9_CHECK(optixModuleGetCompilationState(module, &state));
		}
		if (state != OPTIX_MODULE_COMPILE_STATE_COMPLETED) {
			runCompileTasks(first, path);
			OX9_CHECK(optixModuleGetCompilationState(module, &state));
		}
		if (state != OPTIX_MODULE_COMPILE_STATE_COMPLETED) {
			snprintf(ox9_msg, sizeof(ox9_msg), "cannot compile GPU program %s%s%s", path,
				ox9_log[0] ? "\nlog: " : "", ox9_log);
			error(INTERNAL, ox9_msg);
		}
	}
	p->ctx->t_modules += ox9Seconds() - t;
	flushLog(path);
	free(data);
	p->modules[p->module_count++] = module;
	return module;
}

static OptixProgramGroup createGroup(Ox9Pipeline *p, const OptixProgramGroupDesc *desc)
{
	OptixProgramGroupOptions options;
	OptixProgramGroup group;
	size_t ox9_log_size = sizeof(ox9_log);
	const double t = ox9Seconds();

	memset(&options, 0, sizeof(options));
	ox9_log[0] = '\0';
	OX9_CHECK(optixProgramGroupCreate(p->ctx->optix, desc, 1, &options, OX9_LOG_ARGS, &group));
	p->ctx->t_modules += ox9Seconds() - t;
	flushLog("program group");
	return group;
}

void ox9SetRaygen(Ox9Pipeline *p, OptixModule m, const char *entry)
{
	OptixProgramGroupDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc.raygen.module = m;
	desc.raygen.entryFunctionName = entry;
	p->raygen = createGroup(p, &desc);
}

void ox9SetException(Ox9Pipeline *p, OptixModule m, const char *entry)
{
	OptixProgramGroupDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.kind = OPTIX_PROGRAM_GROUP_KIND_EXCEPTION;
	desc.exception.module = m;
	desc.exception.entryFunctionName = entry;
	p->exception = createGroup(p, &desc);
}

void ox9SetMiss(Ox9Pipeline *p, unsigned int ray_type, OptixModule m, const char *entry)
{
	OptixProgramGroupDesc desc;
	if (ray_type >= OX9_RAY_TYPE_COUNT)
		error(INTERNAL, "bad ray type for miss program");
	memset(&desc, 0, sizeof(desc));
	desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
	desc.miss.module = m;
	desc.miss.entryFunctionName = entry;
	p->miss[ray_type] = createGroup(p, &desc);
}

unsigned int ox9AddHitgroup(Ox9Pipeline *p, OptixModule ch, const char *ch_entry,
	OptixModule ah, const char *ah_entry, OptixModule is, const char *is_entry)
{
	OptixProgramGroupDesc desc;
	if (p->hitgroup_count >= OX9_MAX_GROUPS)
		error(INTERNAL, "too many OptiX hit groups");
	memset(&desc, 0, sizeof(desc));
	desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc.hitgroup.moduleCH = ch;
	desc.hitgroup.entryFunctionNameCH = ch ? ch_entry : NULL;
	desc.hitgroup.moduleAH = ah;
	desc.hitgroup.entryFunctionNameAH = ah ? ah_entry : NULL;
	desc.hitgroup.moduleIS = is;
	desc.hitgroup.entryFunctionNameIS = is ? is_entry : NULL;
	p->hitgroups[p->hitgroup_count] = createGroup(p, &desc);
	return p->hitgroup_count++;
}

/* Collect every program group of the pipeline. */
static unsigned int allGroups(const Ox9Pipeline *p, OptixProgramGroup *groups)
{
	unsigned int n = 0u, i;
	if (p->raygen) groups[n++] = p->raygen;
	if (p->exception) groups[n++] = p->exception;
	for (i = 0u; i < OX9_RAY_TYPE_COUNT; i++)
		if (p->miss[i]) groups[n++] = p->miss[i];
	for (i = 0u; i < p->hitgroup_count; i++)
		groups[n++] = p->hitgroups[i];
	return n;
}

void ox9PipelineLink(Ox9Pipeline *p, unsigned int max_trace_depth)
{
	OptixProgramGroup groups[OX9_MAX_GROUPS + OX9_RAY_TYPE_COUNT + 2];
	OptixPipelineLinkOptions link;
	OptixStackSizes sizes;
	unsigned int n, i, dc_traversal, dc_state, continuation;
	size_t ox9_log_size = sizeof(ox9_log);
	double t;

	if (!p->raygen)
		error(INTERNAL, "pipeline has no ray generation program");
	if (max_trace_depth < 1u)
		max_trace_depth = 1u;
	if (max_trace_depth > p->ctx->max_trace_depth) {
		snprintf(ox9_msg, sizeof(ox9_msg), "ray depth %u exceeds this GPU's OptiX limit of %u; clamping",
			max_trace_depth, p->ctx->max_trace_depth);
		error(WARNING, ox9_msg);
		max_trace_depth = p->ctx->max_trace_depth;
	}
	p->max_trace_depth = max_trace_depth;

	n = allGroups(p, groups);
	memset(&link, 0, sizeof(link));
	link.maxTraceDepth = max_trace_depth;
	ox9_log[0] = '\0';
	t = ox9Seconds();
	OX9_CHECK(optixPipelineCreate(p->ctx->optix, &p->compile_options, &link,
		groups, n, OX9_LOG_ARGS, &p->pipeline));
	p->ctx->t_modules += ox9Seconds() - t;
	flushLog("pipeline");

	/* Stack sizes for recursive closest-hit tracing, no callables yet. */
	memset(&sizes, 0, sizeof(sizes));
	for (i = 0u; i < n; i++)
		accumulateStackSizes(groups[i], &sizes, p->pipeline);
	computeStackSizes(&sizes, max_trace_depth, 0u, 0u, &dc_traversal, &dc_state, &continuation);
	OX9_CHECK(optixPipelineSetStackSize(p->pipeline, dc_traversal, dc_state, continuation,
		2u));	/* max traversable graph depth: IAS -> GAS */
}

#define OX9_MAXU(a, b)	((a) > (b) ? (a) : (b))
#define OX9_MINU(a, b)	((a) < (b) ? (a) : (b))

/* C version of optixUtilAccumulateStackSizes() from optix_stack_size.h. */
static void accumulateStackSizes(OptixProgramGroup group, OptixStackSizes *sizes, OptixPipeline pipeline)
{
	OptixStackSizes local;
	OX9_CHECK(optixProgramGroupGetStackSize(group, &local, pipeline));
	sizes->cssRG = OX9_MAXU(sizes->cssRG, local.cssRG);
	sizes->cssMS = OX9_MAXU(sizes->cssMS, local.cssMS);
	sizes->cssCH = OX9_MAXU(sizes->cssCH, local.cssCH);
	sizes->cssAH = OX9_MAXU(sizes->cssAH, local.cssAH);
	sizes->cssIS = OX9_MAXU(sizes->cssIS, local.cssIS);
	sizes->cssCC = OX9_MAXU(sizes->cssCC, local.cssCC);
	sizes->dssDC = OX9_MAXU(sizes->dssDC, local.dssDC);
}

/* C version of optixUtilComputeStackSizes() from optix_stack_size.h. */
static void computeStackSizes(const OptixStackSizes *s, unsigned int max_trace_depth, unsigned int max_cc_depth,
	unsigned int max_dc_depth, unsigned int *dc_from_traversal, unsigned int *dc_from_state, unsigned int *continuation)
{
	const unsigned int css_cc_tree = max_cc_depth * s->cssCC;
	const unsigned int css_ch_or_ms_plus_cc_tree = OX9_MAXU(s->cssCH, s->cssMS) + css_cc_tree;
	*dc_from_traversal = max_dc_depth * s->dssDC;
	*dc_from_state = max_dc_depth * s->dssDC;
	*continuation = s->cssRG + css_cc_tree
		+ (OX9_MAXU(max_trace_depth, 1u) - 1u) * css_ch_or_ms_plus_cc_tree
		+ OX9_MINU(max_trace_depth, 1u) * OX9_MAXU(css_ch_or_ms_plus_cc_tree, s->cssIS + s->cssAH);
}

static size_t roundUp(size_t x, size_t a)
{
	return (x + a - 1) / a * a;
}

void ox9BuildSbt(Ox9Pipeline *p, unsigned int hit_record_count, const unsigned int *group_index, const void *data)
{
	const size_t stride = roundUp(OPTIX_SBT_RECORD_HEADER_SIZE + p->record_data_size, OPTIX_SBT_RECORD_ALIGNMENT);
	const unsigned int miss_count = OX9_RAY_TYPE_COUNT;
	const size_t records = 2u + miss_count + hit_record_count;	/* raygen, exception, miss..., hit... */
	char *host, *rec;
	unsigned int i;

	if (p->sbt_memory)
		CUDA_CHECK(cudaFree((void *)p->sbt_memory));
	p->record_stride = stride;

	host = (char *)calloc(records, stride);
	if (!host)
		error(SYSTEM, "out of memory building shader binding table");

	rec = host;
	OX9_CHECK(optixSbtRecordPackHeader(p->raygen, rec));
	rec += stride;
	if (p->exception)
		OX9_CHECK(optixSbtRecordPackHeader(p->exception, rec));
	rec += stride;
	for (i = 0u; i < miss_count; i++, rec += stride) {
		if (!p->miss[i])
			error(INTERNAL, "missing miss program for a ray type");
		OX9_CHECK(optixSbtRecordPackHeader(p->miss[i], rec));
	}
	for (i = 0u; i < hit_record_count; i++, rec += stride) {
		const unsigned int g = group_index ? group_index[i] : 0u;
		if (g >= p->hitgroup_count)
			error(INTERNAL, "bad hit group index in shader binding table");
		OX9_CHECK(optixSbtRecordPackHeader(p->hitgroups[g], rec));
		if (data && p->record_data_size)
			memcpy(rec + OPTIX_SBT_RECORD_HEADER_SIZE, (const char *)data + i * p->record_data_size, p->record_data_size);
	}

	CUDA_CHECK(cudaMalloc((void **)&p->sbt_memory, records * stride));
	CUDA_CHECK(cudaMemcpy((void *)p->sbt_memory, host, records * stride, cudaMemcpyHostToDevice));
	free(host);

	memset(&p->sbt, 0, sizeof(p->sbt));
	p->sbt.raygenRecord = p->sbt_memory;
	if (p->exception)
		p->sbt.exceptionRecord = p->sbt_memory + stride;
	p->sbt.missRecordBase = p->sbt_memory + 2u * stride;
	p->sbt.missRecordStrideInBytes = (unsigned int)stride;
	p->sbt.missRecordCount = miss_count;
	if (hit_record_count) {
		p->sbt.hitgroupRecordBase = p->sbt_memory + (2u + miss_count) * stride;
		p->sbt.hitgroupRecordStrideInBytes = (unsigned int)stride;
		p->sbt.hitgroupRecordCount = hit_record_count;
	}
}

static const char *exceptionName(int code)
{
	switch (code) {
	case OPTIX_EXCEPTION_CODE_STACK_OVERFLOW: return "stack overflow";
	case OPTIX_EXCEPTION_CODE_TRACE_DEPTH_EXCEEDED: return "trace depth exceeded";
	case OX9_EXC_STACK: return "ray tree deeper than the GPU ray stack";
	case OX9_EXC_RAYS: return "ray tree has too many rays";
	case OX9_EXC_CALC: return ".cal expression (bin, pattern or material function) nested too deeply";
	case OX9_EXC_UNDEF: return ".cal expression (bin, pattern or material function) uses an undefined variable or function";
	default: return code >= 0 ? "user exception" : "OptiX exception";
	}
}

void ox9Launch(Ox9Pipeline *p, Ox9LaunchParams *params, unsigned int width, unsigned int height, unsigned int depth)
{
	Ox9ErrorRecord err;
	double t;

	if (!p->pipeline || !p->sbt.raygenRecord)
		error(INTERNAL, "launch before pipeline link and shader binding table");
	if (!width || !height || !depth)
		return;

	t = ox9Seconds();
	params->error = p->ctx->error;
	CUDA_CHECK(cudaMemsetAsync(p->ctx->error, 0, sizeof(Ox9ErrorRecord), p->ctx->stream));
	CUDA_CHECK(cudaMemcpyAsync((void *)p->params, params, sizeof(Ox9LaunchParams), cudaMemcpyHostToDevice, p->ctx->stream));
	OX9_CHECK(optixLaunch(p->pipeline, p->ctx->stream, p->params, sizeof(Ox9LaunchParams), &p->sbt, width, height, depth));
	CUDA_CHECK(cudaStreamSynchronize(p->ctx->stream));
	CUDA_CHECK(cudaGetLastError());
	p->ctx->t_launches += ox9Seconds() - t;
	p->ctx->launches++;

	CUDA_CHECK(cudaMemcpy(&err, p->ctx->error, sizeof(err), cudaMemcpyDeviceToHost));
	if (err.count) {
		if (err.index[0] == 0xffffffffu)	/* recorded where the launch index is not known */
			snprintf(ox9_msg, sizeof(ox9_msg), "%d GPU exception(s); first: %s (code %d)",
				err.count, exceptionName(err.code), err.code);
		else
			snprintf(ox9_msg, sizeof(ox9_msg), "%d GPU exception(s); first: %s (code %d) at launch index (%u, %u, %u)",
				err.count, exceptionName(err.code), err.code, err.index[0], err.index[1], err.index[2]);
		error(INTERNAL, ox9_msg);
	}
}

void ox9PipelineDestroy(Ox9Pipeline *p)
{
	unsigned int i;
	if (p->sbt_memory) cudaFree((void *)p->sbt_memory);
	if (p->params) cudaFree((void *)p->params);
	if (p->pipeline) optixPipelineDestroy(p->pipeline);
	if (p->raygen) optixProgramGroupDestroy(p->raygen);
	if (p->exception) optixProgramGroupDestroy(p->exception);
	for (i = 0u; i < OX9_RAY_TYPE_COUNT; i++)
		if (p->miss[i]) optixProgramGroupDestroy(p->miss[i]);
	for (i = 0u; i < p->hitgroup_count; i++)
		optixProgramGroupDestroy(p->hitgroups[i]);
	for (i = 0u; i < p->module_count; i++)
		optixModuleDestroy(p->modules[i]);
	memset(p, 0, sizeof(*p));
}
