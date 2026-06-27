/*
 *  ox9_rcontrib.c - rcontrib entry point for the OptiX 7+ backend.
 *
 *  Rays are traced as rtrace traces them (ox9_rtrace.cu). Wherever a ray
 *  reaches a surface or distant source whose modifier is tracked (-m, -M),
 *  the device evaluates the modifier's bin expression (compiled by
 *  ox9_calc.c) and adds the ray's coefficient, or with -V its value, to that
 *  bin of the ray's output row. The host then hands each row to rcontrib's
 *  usual accumulation and output (done_contrib()).
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "lookup.h"
#include "rcontrib.h"
#include "ox9.h"
#include "ox9_scene.h"
#include "ox9_calc.h"

/* Fill mods[i] for each of the count modifier names (modname[] order) and
 * compile their bin expressions into *code (malloc'ed, *ncode instructions). */
static void ox9CalcCompile(LUTAB *modifiers, const char **names, int count, Ox9Modifier *mods, Ox9Op **code, size_t *ncode)
{
	Ox9Code c;
	int i;

	memset(&c, 0, sizeof(c));
	for (i = 0; i < count; i++) {
		MODCONT *mp = (MODCONT *)lu_find(modifiers, names[i])->data;
		mods[i].start_bin = mp->start_bin;
		mods[i].nbins = mp->nbins;
		mods[i].nvars = 0;
		if (mp->binv->type == NUM)
			mods[i].entry = -1;	/* single bin */
		else {
			set_eparams((char *)mp->params);
			mods[i].entry = ox9CalcCompileBin(&c, mp->modname, mp->binv, &mods[i].nvars);
		}
	}
	if (!c.count) {		/* never empty */
		c.op = (Ox9Op *)calloc(1, sizeof(Ox9Op));
		if (!c.op)
			error(SYSTEM, "out of memory compiling expressions");
		c.count = 1;
	}
	*code = c.op;
	*ncode = c.count;
}

#define OX9_CONTRIB_BYTES	((size_t)1 << 30)	/* output buffer per launch */

extern void done_contrib(void);

static LUTAB *tracked = NULL;

/* Index of a tracked modifier in modname[] order, or -1 (for ox9TrackedModifier). */
static int trackedModifier(int mod)
{
	MODCONT *mp = (MODCONT *)lu_find(tracked, objptr(mod)->oname)->data;
	int i;
	if (mp == NULL)
		return -1;
	for (i = 0; i < nmods; i++)
		if (!strcmp(modname[i], mp->modname))
			return i;
	return -1;
}

void contribOptix(const size_t width, const size_t height, const size_t ray_count, const unsigned int imm_irrad,
	const unsigned int lim_dist, const unsigned int contrib, const unsigned int bins, double *rays, LUTAB *modifiers)
{
	Ox9Context ctx;
	Ox9Pipeline pipe;
	Ox9Scene scene;
	Ox9Buffer ray_buffer, contrib_buffer, mods_buffer, code_buffer, bad_buffer;
	Ox9LaunchParams params;
	Ox9Modifier *mods;
	Ox9Op *code;
	size_t ncode, chunk, start, i;
	Ox9RayData *data;
	float3 *values;
	char *dummy;
	unsigned int bad = 0u;
	int j, k;

	(void)width; (void)height;	/* rows are output one ray at a time, as on the CPU */
	if (!ray_count)
		error(USER, "Number of points is zero or not set.");
	if (!bins)
		error(USER, "no modifiers to track");
	ox9CheckSettings();
	if (intens(cextinction) > FTINY)	/* raycontrib() says so when it meets one */
		error(WARNING, "ray contribution calculation does not support participating media");

	/* Bin programs */
	mods = (Ox9Modifier *)calloc(nmods, sizeof(Ox9Modifier));
	if (!mods)
		error(SYSTEM, "out of memory in contribOptix");
	ox9CalcCompile(modifiers, modname, nmods, mods, &code, &ncode);

	ox9CreateContext(&ctx);
	tracked = modifiers;
	ox9TrackedModifier = trackedModifier;
	ox9SceneBuild(&ctx, &scene);
	ox9TrackedModifier = NULL;
	ox9TracePipeline(&ctx, &pipe);

	/* Rays are processed in chunks that keep the output buffer within bounds. */
	chunk = OX9_CONTRIB_BYTES / (sizeof(float3) * bins);
	if (chunk < 1)
		chunk = 1;
	if (chunk > ray_count)
		chunk = ray_count;
	if (chunk > 0xffffffffu)
		chunk = 0xffffffffu;
	data = (Ox9RayData *)malloc(sizeof(Ox9RayData) * chunk);
	values = (float3 *)malloc(sizeof(float3) * bins * chunk);
	dummy = (char *)malloc(chunk);
	if (!data || !values || !dummy)
		error(SYSTEM, "out of memory in contribOptix");
	ox9BufferCreate(&ray_buffer, sizeof(Ox9RayData), chunk);
	ox9BufferCreate(&contrib_buffer, sizeof(float3), bins * chunk);
	ox9BufferCreate(&mods_buffer, sizeof(Ox9Modifier), nmods);
	ox9BufferUpload(&mods_buffer, mods);
	ox9BufferCreate(&code_buffer, sizeof(Ox9Op), ncode);
	ox9BufferUpload(&code_buffer, code);
	ox9BufferCreate(&bad_buffer, sizeof(unsigned int), 1u);
	ox9BufferClear(&bad_buffer);

	memset(&params, 0, sizeof(params));
	ox9SceneParams(&scene, &params);
	ox9SettingsParams(&params);
	params.rays = (Ox9RayData *)ray_buffer.ptr;
	params.imm_irrad = imm_irrad ? 1 : 0;
	params.contrib = (float3 *)contrib_buffer.ptr;
	params.contrib_bins = bins;
	params.contrib_value = contrib ? 1 : 0;
	params.contrib_mods = (const Ox9Modifier *)mods_buffer.ptr;
	params.contrib_code = (const Ox9Op *)code_buffer.ptr;
	params.bad_bins = (unsigned int *)bad_buffer.ptr;

	for (start = 0u; start < ray_count; start += chunk) {
		const size_t n = ray_count - start < chunk ? ray_count - start : chunk;
		for (i = 0u; i < n; i++) {	/* as eval_rad() and eval_irrad() in rcontrib.c */
			const double *r = rays + 6 * (start + i);
			FVECT org, dir;
			double d;
			Ox9RayData *x = &data[i];
			memset(x, 0, sizeof(*x));
			VCOPY(org, r);
			VCOPY(dir, r + 3);
			d = normalize(dir);
			dummy[i] = d == 0.0;
			if (dummy[i])
				continue;	/* traced as a zero-length ray: no contributions */
			if (imm_irrad) {
				FVECT o;
				VSUM(o, org, dir, 1.1e-4);
				x->origin = make_float3_host(o);
				dir[0] = -dir[0]; dir[1] = -dir[1]; dir[2] = -dir[2];
			} else {
				x->origin = make_float3_host(org);
				x->max = lim_dist ? (float)d : 0.0f;
			}
			x->dir = make_float3_host(dir);
		}
		ox9BufferUpload(&ray_buffer, data);
		ox9BufferClear(&contrib_buffer);
		params.ray_count = (unsigned int)n;
		ox9Launch(&pipe, &params, (unsigned int)n, 1u, 1u);
		ox9BufferDownload(&contrib_buffer, values);

		for (i = 0u; i < n; i++) {	/* hand each row to rcontrib */
			const float3 *v = values + i * bins;
			for (j = 0; j < nmods; j++) {
				MODCONT *mp = (MODCONT *)lu_find(modifiers, modname[j])->data;
				for (k = 0; k < mp->nbins; k++) {
					const float3 *c = &v[mp->start_bin + k];
					mp->cbin[k][RED] += c->x;
					mp->cbin[k][GRN] += c->y;
					mp->cbin[k][BLU] += c->z;
				}
			}
			if (dummy[i] && ((yres <= 0) | (xres <= 1)))
				waitflush = 1;	/* zero direction: an empty ray that flushes output, as in rcontrib() */
			done_contrib();
		}
	}

	ox9BufferDownload(&bad_buffer, &bad);
	if (bad) {
		sprintf(errmsg, "%u bad bin number(s) ignored", bad);
		error(WARNING, errmsg);
	}

	free(data);
	free(values);
	free(dummy);
	free(mods);
	free(code);
	ox9BufferFree(&ray_buffer);
	ox9BufferFree(&contrib_buffer);
	ox9BufferFree(&mods_buffer);
	ox9BufferFree(&code_buffer);
	ox9BufferFree(&bad_buffer);
	ox9SceneFree(&scene);
	ox9PipelineDestroy(&pipe);
	ox9DestroyContext(&ctx);
}
