/*
 *  ox9_ambient.c - irradiance cache (-aa > 0) for the OptiX 7+ backend.
 *
 *  Radiance makes ambient records lazily: a lookup that finds no record
 *  computes one on the spot. A GPU launch cannot stop to do that, so the
 *  cache is filled before the launch that needs it, in rounds:
 *
 *   1. A collect launch traces the rays without direct light. Each lookup
 *      that finds no record asks for one, keeping one request per grid cell
 *      and normal direction, so a round makes at most one record per cell.
 *   2. Records at level a sample their hemispheres at level a + 1, so the
 *      same is done for those hemispheres first (recursively, a collect
 *      launch over the hemisphere samples), down to -ab.
 *   3. Sample launches trace the hemispheres of the requested records and
 *      reduce launches turn the samples into records (value, Hessian radii,
 *      gradients, leak directions) as makeambient() and doambient() do.
 *   4. The records become custom primitives of their own acceleration
 *      structure; the next round's lookups find them.
 *
 *  The grid starts at the largest record radius (-aa times maxarad) and
 *  halves each round down to the smallest, so large smooth areas get few
 *  records and detailed ones get more, as in Radiance. Lookups that still
 *  find nothing in the final launch sample the hemisphere without storing a
 *  record (counted in -gv output).
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ray.h"
#include "ambient.h"
#include "ox9.h"
#include "ox9_scene.h"

#include <optix_stubs.h>

extern int optix_verbosity;		/* -gv, defined in renderopts.c */

#define KEY_BITS		23			/* request hash table: 8M cells */
#define REQUEST_MAX		(1u << 20)	/* records one round can ask for */
#define SAMPLES_MAX		(1u << 23)	/* hemisphere samples per launch */
#define ROWS_MAX		(1u << 18)	/* sample-grid rows per launch (272 bytes each) */
#define MAX_ROUNDS		12			/* rounds per level and source */
#define ROUNDS_AT_MIN	3			/* rounds at the smallest grid cell */

typedef struct {
	CUdeviceptr todo;		/* records whose hemispheres are the source, 0 for the launch's rays */
	unsigned int count;		/* number of those records */
	int level;				/* their level */
	unsigned int seed;		/* their sample sequence */
	unsigned int width, height;	/* launch size for the rays */
} AmbSource;

static struct {
	Ox9Context *ctx;
	Ox9LaunchParams base;	/* params for the launches that fill the cache */
	Ox9Buffer records, aabbs;	/* capacity in .count */
	size_t count;			/* records made (including failed ones) */
	size_t made[64];		/* records made per level */
	CUdeviceptr gas, ias;
	Ox9Buffer instance;
	OptixTraversableHandle top;
	Ox9Buffer keys, requests, request_count, samples, rows, misses;
	Ox9Buffer todo[64];		/* requests being satisfied, per level */
	Ox9Buffer done[64];		/* per level: bits of the source's samples (or rays) whose lookups all found records */
	unsigned int seed;
	int warned_ns, warned_full;
	clock_t time;
	double t_collect, t_sample, t_reduce, t_build;	/* -gv 1 breakdown, seconds */
	unsigned int rounds;
	size_t loaded;			/* records read from the ambient file (-af) */
	size_t saved;			/* records before this one are in the ambient file */
} amb;



/* Launch and add the time to *total. */
static void timedLaunch(Ox9Pipeline *pipe, Ox9LaunchParams *p, unsigned int w, unsigned int h, double *total)
{
	const double t = ox9Seconds();
	ox9Launch(pipe, p, w, h, 1u);
	*total += ox9Seconds() - t;
}

static int cacheEnabled(void)
{
	return ambacc > FTINY && ambounce > 0 && ambdiv > 0;
}

/* Hemisphere divisions per axis at a level (makeambient() weight, samp_hemi()). */
static int levelDivisions(int level)
{
	const double wt = pow(AVGREFL, level);
	int n = (int)(sqrt(ambdiv * wt) + 0.5);
	if (n < 6)
		n = 6;
	if (n > OX9_AMB_NS_MAX) {
		if (!amb.warned_ns) {
			sprintf(errmsg, "the OptiX 9 backend samples at most %d x %d ambient divisions per record",
				OX9_AMB_NS_MAX, OX9_AMB_NS_MAX);
			error(WARNING, errmsg);
			amb.warned_ns = 1;
		}
		n = OX9_AMB_NS_MAX;
	}
	return n;
}

static unsigned int nextSeed(void)
{
	unsigned int x = amb.seed += 0x9e3779b9u;
	x ^= x >> 16;
	x *= 0x85ebca6bu;
	x ^= x >> 13;
	x *= 0xc2b2ae35u;
	x ^= x >> 16;
	return x;
}

/* Make sure buf holds at least count elements, keeping its contents. */
static void growBuffer(Ox9Buffer *buf, size_t elem_size, size_t count)
{
	Ox9Buffer n;
	if (buf->ptr && buf->count >= count)
		return;
	if (count < 2 * buf->count)
		count = 2 * buf->count;
	if (count < 1024u)
		count = 1024u;
	ox9BufferCreate(&n, elem_size, count);
	if (buf->ptr) {
		CUDA_CHECK(cudaMemcpy((void *)n.ptr, (const void *)buf->ptr, buf->elem_size * buf->count, cudaMemcpyDeviceToDevice));
		ox9BufferFree(buf);
	}
	*buf = n;
}

/* Build one acceleration structure into newly allocated memory. */
static OptixTraversableHandle buildAccel(const OptixBuildInput *in, CUdeviceptr *out)
{
	OptixAccelBuildOptions options;
	OptixAccelBufferSizes sizes;
	OptixTraversableHandle handle = 0;
	CUdeviceptr temp = 0;

	memset(&options, 0, sizeof(options));
	options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
	options.operation = OPTIX_BUILD_OPERATION_BUILD;
	OX9_CHECK(optixAccelComputeMemoryUsage(amb.ctx->optix, &options, in, 1u, &sizes));
	CUDA_CHECK(cudaMalloc((void **)&temp, sizes.tempSizeInBytes));
	CUDA_CHECK(cudaMalloc((void **)out, sizes.outputSizeInBytes));
	OX9_CHECK(optixAccelBuild(amb.ctx->optix, amb.ctx->stream, &options, in, 1u, temp, sizes.tempSizeInBytes,
		*out, sizes.outputSizeInBytes, &handle, NULL, 0u));
	CUDA_CHECK(cudaStreamSynchronize(amb.ctx->stream));
	CUDA_CHECK(cudaFree((void *)temp));
	return handle;
}

/* Rebuild the acceleration structure of all records: a GAS of custom
 * primitives under a one-instance IAS, as for the scene. */
static void buildRecords(void)
{
	OptixBuildInput in;
	OptixInstance inst;
	const unsigned int flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

	if (amb.gas)
		CUDA_CHECK(cudaFree((void *)amb.gas));
	if (amb.ias)
		CUDA_CHECK(cudaFree((void *)amb.ias));
	memset(&in, 0, sizeof(in));
	in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
	in.customPrimitiveArray.aabbBuffers = &amb.aabbs.ptr;
	in.customPrimitiveArray.numPrimitives = (unsigned int)amb.count;
	in.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
	in.customPrimitiveArray.flags = &flags;
	in.customPrimitiveArray.numSbtRecords = 1u;
	memset(&inst, 0, sizeof(inst));
	inst.transform[0] = inst.transform[5] = inst.transform[10] = 1.0f;
	inst.visibilityMask = 255u;
	inst.sbtOffset = 0u;		/* lookups trace with SBT offset OX9_SBT_AMBIENT */
	inst.flags = OPTIX_INSTANCE_FLAG_NONE;
	inst.traversableHandle = buildAccel(&in, &amb.gas);
	if (!amb.instance.ptr)
		ox9BufferCreate(&amb.instance, sizeof(OptixInstance), 1u);
	ox9BufferUpload(&amb.instance, &inst);
	memset(&in, 0, sizeof(in));
	in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
	in.instanceArray.instances = amb.instance.ptr;
	in.instanceArray.numInstances = 1u;
	amb.top = buildAccel(&in, &amb.ias);
	amb.base.amb_top = amb.top;
	amb.base.amb_records = (const Ox9AmbRecord *)amb.records.ptr;
}

/* Trace the hemispheres of count records at todo (device memory). Collect
 * launches only look for missing records; otherwise the samples become
 * records out_offset onward. */
static void sampleLaunches(Ox9Pipeline *pipe, const Ox9LaunchParams *base, CUdeviceptr todo, unsigned int count,
	int level, unsigned int seed, int collect, size_t out_offset)
{
	const int ns = levelDivisions(level);
	const unsigned int ns2 = (unsigned int)(ns * ns);
	unsigned int chunk = SAMPLES_MAX / ns2, off;
	Ox9LaunchParams p = *base;

	if (chunk > ROWS_MAX / (unsigned int)ns)
		chunk = ROWS_MAX / (unsigned int)ns;
	if (!chunk)
		chunk = 1u;
	if (!collect) {
		growBuffer(&amb.samples, sizeof(Ox9AmbSample), (size_t)ns2 * (count < chunk ? count : chunk));
		growBuffer(&amb.rows, sizeof(Ox9AmbRow), (size_t)ns * (count < chunk ? count : chunk));
	}
	for (off = 0u; off < count; off += chunk) {
		const unsigned int n = count - off < chunk ? count - off : chunk;
		p.amb_mode = OX9_AMB_SAMPLE;
		p.amb_collect = collect;
		p.amb_todo = (const Ox9AmbRequest *)todo + off;
		p.amb_todo_count = n;
		p.amb_ns = ns;
		p.amb_samples = (Ox9AmbSample *)amb.samples.ptr;
		p.amb_done_base = off * ns2;
		p.seed = seed ^ (off / chunk + 1u) * 0x27d4eb2fu;	/* the same for collect and make */
		timedLaunch(pipe, &p, ns2, n, collect ? &amb.t_collect : &amb.t_sample);
		if (!collect && ambssamp > 0 && ns2 >= 64u) {	/* ambsupersamp() */
			Ox9LaunchParams q = p;	/* the same seed: it also gives each record its axes */
			q.amb_mode = OX9_AMB_SSPLAN;
			timedLaunch(pipe, &q, n, 1u, &amb.t_sample);
			q.amb_mode = OX9_AMB_SSAMPLE;
			timedLaunch(pipe, &q, ns2, n, &amb.t_sample);
		}
		if (!collect) {
			p.amb_rows = (Ox9AmbRow *)amb.rows.ptr;
			p.amb_mode = OX9_AMB_ROWS;
			timedLaunch(pipe, &p, (unsigned int)ns, n, &amb.t_reduce);
			p.amb_mode = OX9_AMB_REDUCE;
			p.amb_out = (Ox9AmbRecord *)amb.records.ptr + out_offset + off;
			p.amb_aabbs = (OptixAabb *)amb.aabbs.ptr + out_offset + off;
			timedLaunch(pipe, &p, n, 1u, &amb.t_reduce);
		}
	}
}

/* Find where lookups miss records, one request per cell; returns how many. */
static unsigned int collect(Ox9Pipeline *pipe, const AmbSource *src, float cell, CUdeviceptr done)
{
	Ox9LaunchParams p = amb.base;
	unsigned int count = 0u;

	p.amb_done = (unsigned int *)done;
	ox9BufferClear(&amb.keys);
	ox9BufferClear(&amb.request_count);
	p.amb_cell = cell;
	p.amb_keys = (unsigned long long *)amb.keys.ptr;
	p.amb_key_mask = (1u << KEY_BITS) - 1u;
	p.amb_requests = (Ox9AmbRequest *)amb.requests.ptr;
	p.amb_request_count = (unsigned int *)amb.request_count.ptr;
	p.amb_request_max = REQUEST_MAX;
	if (!src->todo) {
		p.amb_mode = OX9_AMB_RAYS;
		p.amb_collect = 1;
		timedLaunch(pipe, &p, src->width, src->height, &amb.t_collect);
	} else
		sampleLaunches(pipe, &p, src->todo, src->count, src->level, src->seed, 1, 0u);
	ox9BufferDownload(&amb.request_count, &count);
	amb.rounds++;
	if (count > REQUEST_MAX) {
		if (!amb.warned_full && optix_verbosity > 0) {
			sprintf(errmsg, "irradiance cache: %u records asked for in one round; making %u\n", count, REQUEST_MAX);
			eputs(errmsg);
			amb.warned_full = 1;
		}
		count = REQUEST_MAX;
	}
	return count;
}

/* Make records for count requests at todo, all at one level. */
static void makeRecords(Ox9Pipeline *pipe, CUdeviceptr todo, unsigned int count, int level, unsigned int seed)
{
	double t;

	growBuffer(&amb.records, sizeof(Ox9AmbRecord), amb.count + count);
	growBuffer(&amb.aabbs, sizeof(OptixAabb), amb.count + count);
	amb.base.amb_records = (const Ox9AmbRecord *)amb.records.ptr;	/* may have moved */
	sampleLaunches(pipe, &amb.base, todo, count, level, seed, 0, amb.count);
	amb.count += count;
	if (level < 64)
		amb.made[level] += count;
	t = ox9Seconds();
	buildRecords();
	amb.t_build += ox9Seconds() - t;
}

/* Make records until lookups at this level from src find them. */
static void satisfy(Ox9Pipeline *pipe, int level, const AmbSource *src)
{
	const double wt = pow(AVGREFL, level);
	double cell = ambacc * maxarad, hmin = ambacc * minarad / sqrt(wt);
	int round, at_min = 0;
	CUdeviceptr done = 0;
	double bits;

	if (level >= 64)
		return;
	if (hmin > cell)
		hmin = cell;
	/* Samples (or rays) whose lookups all found records skip later rounds. */
	if (src->todo) {
		const int ns = levelDivisions(src->level);
		bits = (double)src->count * ns * ns;
	} else
		bits = (double)src->width * src->height;
	if (bits <= 2147483648.0) {		/* at most 256 MB of flags */
		growBuffer(&amb.done[level], sizeof(unsigned int), (size_t)(bits / 32.0) + 1u);
		ox9BufferClear(&amb.done[level]);
		done = amb.done[level].ptr;
	}
	for (round = 0; round < MAX_ROUNDS; round++) {
		const unsigned int n = collect(pipe, src, (float)cell, done);
		unsigned int seed;
		if (!n)
			break;
		growBuffer(&amb.todo[level], sizeof(Ox9AmbRequest), n);
		CUDA_CHECK(cudaMemcpy((void *)amb.todo[level].ptr, (const void *)amb.requests.ptr,
			sizeof(Ox9AmbRequest) * n, cudaMemcpyDeviceToDevice));
		seed = nextSeed();
		if (level + 1 < ambounce) {	/* their hemispheres need the next level */
			AmbSource next;
			memset(&next, 0, sizeof(next));
			next.todo = amb.todo[level].ptr;
			next.count = n;
			next.level = level;
			next.seed = seed;
			satisfy(pipe, level + 1, &next);
		}
		makeRecords(pipe, amb.todo[level].ptr, n, level, seed);
		if (cell <= hmin * 1.0001) {
			if (++at_min >= ROUNDS_AT_MIN)
				break;
		} else if ((cell *= 0.5) < hmin)
			cell = hmin;
	}
}

extern void avsave(AMBVAL *av);	/* ambient.c (ACCELERAD): insert and save a value */

/* Is there an ambient file (-af) that setambient() opened? */
static int ambientFile(void)
{
	return ambfile != NULL && ambfile[0] && ambacc > FTINY;
}

/* The bounds of a record, as the reduce launch makes them. */
static void recordBox(const Ox9AmbRecord *r, OptixAabb *box)
{
	const float ext = (float)ambacc * r->rad[1] * 1.001f + 1e-6f;
	box->minX = r->pos.x - ext; box->maxX = r->pos.x + ext;
	box->minY = r->pos.y - ext; box->maxY = r->pos.y + ext;
	box->minZ = r->pos.z - ext; box->maxZ = r->pos.z + ext;
}

/* Load the records of the ambient file into the cache (setambient() has
 * already checked and opened it, and truncated a corrupted end). */
static void loadAmbientFile(void)
{
	FILE *fp;
	AMBVAL av;
	Ox9AmbRecord *rec = NULL;
	OptixAabb *box = NULL;
	size_t n = 0, cap = 0;

	if (!ambientFile() || (fp = fopen(ambfile, "rb")) == NULL)
		return;
	if (checkheader(fp, AMBFMT, NULL) < 0 || !hasambmagic(fp)) {
		fclose(fp);
		return;
	}
	while (readambval(&av, fp)) {
		FVECT v;
		Ox9AmbRecord *r;
		if (n == cap) {
			cap = cap ? 2 * cap : 4096;
			rec = (Ox9AmbRecord *)realloc(rec, cap * sizeof(*rec));
			box = (OptixAabb *)realloc(box, cap * sizeof(*box));
			if (!rec || !box)
				error(SYSTEM, "out of memory loading the ambient file");
		}
		r = rec + n;
		memset(r, 0, sizeof(*r));
		r->pos.x = av.pos[0]; r->pos.y = av.pos[1]; r->pos.z = av.pos[2];
		decodedir(v, av.ndir);
		r->ndir = make_float3_host(v);
		decodedir(v, av.udir);
		r->udir = make_float3_host(v);
		r->val.x = colval(av.val, RED); r->val.y = colval(av.val, GRN); r->val.z = colval(av.val, BLU);
		r->rad[0] = av.rad[0];
		r->rad[1] = av.rad[1];
		r->gpos[0] = av.gpos[0];
		r->gpos[1] = av.gpos[1];
		r->gdir[0] = av.gdir[0];
		r->gdir[1] = av.gdir[1];
		r->weight = av.weight;
		r->lvl = av.lvl;
		r->corral = av.corral;
		recordBox(r, box + n);
		n++;
	}
	fclose(fp);
	if (n) {
		growBuffer(&amb.records, sizeof(Ox9AmbRecord), n);
		growBuffer(&amb.aabbs, sizeof(OptixAabb), n);
		CUDA_CHECK(cudaMemcpy((void *)amb.records.ptr, rec, n * sizeof(*rec), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy((void *)amb.aabbs.ptr, box, n * sizeof(*box), cudaMemcpyHostToDevice));
		amb.count = amb.loaded = amb.saved = n;
		buildRecords();
	}
	free(rec);
	free(box);
}

/* Append the records made since the last call to the ambient file. */
static void saveRecords(void)
{
	Ox9AmbRecord *rec;
	size_t n, i;

	if (!ambientFile() || amb.count <= amb.saved)
		return;
	n = amb.count - amb.saved;
	rec = (Ox9AmbRecord *)malloc(n * sizeof(*rec));
	if (!rec)
		error(SYSTEM, "out of memory saving ambient records");
	CUDA_CHECK(cudaMemcpy(rec, (const void *)(amb.records.ptr + amb.saved * sizeof(*rec)), n * sizeof(*rec),
		cudaMemcpyDeviceToHost));
	for (i = 0; i < n; i++) {
		const Ox9AmbRecord *r = rec + i;
		AMBVAL av;
		FVECT v;
		if (r->lvl < 0)
			continue;		/* failed: no record */
		memset(&av, 0, sizeof(av));
		av.pos[0] = r->pos.x; av.pos[1] = r->pos.y; av.pos[2] = r->pos.z;
		VCOPY(v, (&r->ndir.x));
		av.ndir = encodedir(v);
		VCOPY(v, (&r->udir.x));
		av.udir = encodedir(v);
		av.lvl = (short)r->lvl;
		av.weight = r->weight;
		av.rad[0] = r->rad[0];
		av.rad[1] = r->rad[1];
		setcolor(av.val, r->val.x, r->val.y, r->val.z);
		av.gpos[0] = r->gpos[0];
		av.gpos[1] = r->gpos[1];
		av.gdir[0] = r->gdir[0];
		av.gdir[1] = r->gdir[1];
		av.corral = r->corral;
		if (ambvalOK(&av))
			avsave(&av);
	}
	free(rec);
	amb.saved = amb.count;
}

void ox9AmbientPrepare(Ox9Context *ctx, Ox9Pipeline *pipe, Ox9LaunchParams *params, unsigned int width, unsigned int height)
{
	AmbSource src;
	clock_t start;

	if (!cacheEnabled() || params->ambacc <= FTINY)
		return;
	start = clock();
	if (!amb.ctx) {			/* first use */
		amb.ctx = ctx;
		amb.seed = params->seed;
		ox9BufferCreate(&amb.keys, sizeof(unsigned long long), (size_t)1u << KEY_BITS);
		ox9BufferCreate(&amb.requests, sizeof(Ox9AmbRequest), REQUEST_MAX);
		ox9BufferCreate(&amb.request_count, sizeof(unsigned int), 1u);
		ox9BufferCreate(&amb.misses, sizeof(unsigned int), 1u);
		loadAmbientFile();
	} else if (amb.ctx != ctx)
		error(INTERNAL, "irradiance cache used with two GPU contexts");

	amb.base = *params;
	amb.base.amb_top = amb.top;
	amb.base.amb_records = (const Ox9AmbRecord *)amb.records.ptr;
	amb.base.amb_misses = NULL;

	memset(&src, 0, sizeof(src));
	src.width = width;
	src.height = height;
	satisfy(pipe, 0, &src);
	saveRecords();

	ox9BufferClear(&amb.misses);
	params->amb_mode = OX9_AMB_RAYS;
	params->amb_collect = 0;
	params->amb_top = amb.top;
	params->amb_records = (const Ox9AmbRecord *)amb.records.ptr;
	params->amb_misses = (unsigned int *)amb.misses.ptr;
	amb.time += clock() - start;
}

void ox9AmbientReport(void)
{
	unsigned int misses = 0u;
	int i;

	if (!amb.ctx || optix_verbosity <= 0)
		return;
	ox9BufferDownload(&amb.misses, &misses);
	sprintf(errmsg, "irradiance cache: %lu records (", (unsigned long)amb.count);
	for (i = 0; i < ambounce && i < 64; i++)
		sprintf(errmsg + strlen(errmsg), "%s%lu", i ? ", " : "", (unsigned long)amb.made[i]);
	sprintf(errmsg + strlen(errmsg), " by level) in %.3f s; %u lookups sampled without a record\n",
		(double)amb.time / CLOCKS_PER_SEC, misses);
	if (amb.loaded) {
		eputs(errmsg);
		sprintf(errmsg, "irradiance cache: %lu records loaded from \"%s\"\n", (unsigned long)amb.loaded, ambfile);
	}
	eputs(errmsg);
	sprintf(errmsg, "irradiance cache: %u rounds; collect %.3f s, sample %.3f s, reduce %.3f s, build %.3f s\n",
		amb.rounds, amb.t_collect, amb.t_sample, amb.t_reduce, amb.t_build);
	eputs(errmsg);
}

void ox9AmbientFree(void)
{
	int i;
	if (!amb.ctx)
		return;
	ox9BufferFree(&amb.records);
	ox9BufferFree(&amb.aabbs);
	ox9BufferFree(&amb.keys);
	ox9BufferFree(&amb.requests);
	ox9BufferFree(&amb.request_count);
	ox9BufferFree(&amb.samples);
	ox9BufferFree(&amb.rows);
	ox9BufferFree(&amb.misses);
	for (i = 0; i < 64; i++) {
		ox9BufferFree(&amb.todo[i]);
		ox9BufferFree(&amb.done[i]);
	}
	ox9BufferFree(&amb.instance);
	if (amb.gas)
		CUDA_CHECK(cudaFree((void *)amb.gas));
	if (amb.ias)
		CUDA_CHECK(cudaFree((void *)amb.ias));
	memset(&amb, 0, sizeof(amb));
}
