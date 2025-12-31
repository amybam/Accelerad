/*
 *  ox9_rpict.c - rpict entry points for the OptiX 7+ backend.
 *
 *  Each pixel's ray is made on the host exactly as pixvalue() in rpict.c
 *  makes it (viewray() with -pj jitter, -pm motion blur, -pd depth of
 *  field) and traced on the GPU with the rtrace pipeline (ox9_rtrace.cu).
 *  Every pixel is traced, as with -ps 1: there is no adaptive sampling or
 *  interpolation (-ps, -pt). Sources smaller than a pixel are then drawn
 *  in on the CPU by drawsources(), as rpict does with -dv+. The context,
 *  scene and pipeline are kept for the frames of a sequence and freed by
 *  endOptix().
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "view.h"
#include "random.h"
#include "ox9.h"
#include "ox9_scene.h"

#define OX9_PIXELS_PER_LAUNCH	((size_t)1 << 22)

extern VIEW lastview;		/* rpict.c: the previous view, for motion blur */
extern void SDsquare2disk(double ds[2], double seedx, double seedy);

static int ready = 0;
static Ox9Context ctx;
static Ox9Pipeline pipe;
static Ox9Scene scene;
static unsigned int frame = 0u;

/* The ray for pixel (x, y), as pixvalue() in rpict.c; a zero direction if none. */
static void pixelRay(Ox9RayData *d, const VIEW *view, int x, int y, int hres, int vres,
	double dstrpix, double mblur, double dblur)
{
	FVECT org, dir, lorg, ldir;
	double hpos, vpos, vdist, rmax, lmax;
	int i;

	memset(d, 0, sizeof(*d));
	hpos = (x + .5 + dstrpix * (.5 - frandom())) / hres;
	vpos = (y + .5 + dstrpix * (.5 - frandom())) / vres;
	if ((rmax = viewray(org, dir, (VIEW *)view, hpos, vpos)) < -FTINY)
		return;
	vdist = view->vdist;
	if (lastview.type && mblur > FTINY && (lmax = viewray(lorg, ldir, &lastview, hpos, vpos)) >= -FTINY) {
		const double t = mblur * (.5 - frandom());
		rmax = (1. - t) * rmax + t * lmax;
		for (i = 3; i--; ) {
			org[i] = (1. - t) * org[i] + t * lorg[i];
			dir[i] = (1. - t) * dir[i] + t * ldir[i];
		}
		if (normalize(dir) == 0.0)
			return;
		vdist = (1. - t) * vdist + t * lastview.vdist;
	}
	if (dblur > FTINY) {
		double vc, df[2];
		SDsquare2disk(df, frandom(), frandom());
		df[0] *= .5 * dblur;
		df[1] *= .5 * dblur;
		if ((view->type == VT_PER) | (view->type == VT_PAR)) {
			double adj = 1.0;
			if (view->type == VT_PER)
				adj /= DOT(dir, view->vdir);
			df[0] /= sqrt(view->hn2);
			df[1] /= sqrt(view->vn2);
			for (i = 3; i--; ) {
				vc = view->vp[i] + adj * vdist * dir[i];
				org[i] += df[0] * view->hvec[i] + df[1] * view->vvec[i];
				dir[i] = vc - org[i];
			}
		} else {
			const double dfd = PI / 4. * dblur * (.5 - frandom());
			if ((view->type != VT_ANG) & (view->type != VT_PLS)) {
				if (view->type != VT_CYL)
					df[0] /= sqrt(view->hn2);
				df[1] /= sqrt(view->vn2);
			}
			for (i = 3; i--; ) {
				vc = view->vp[i] + vdist * dir[i];
				org[i] += df[0] * view->hvec[i] + df[1] * view->vvec[i] + dfd * view->vdir[i];
				dir[i] = vc - org[i];
			}
		}
		if (normalize(dir) == 0.0)
			return;
	}
	d->origin = make_float3_host(org);
	d->dir = make_float3_host(dir);
	d->max = (float)rmax;
}

void renderOptix(const VIEW *view, const size_t width, const size_t height, const double dstrpix,
	const double mblur, const double dblur, COLOR *colors, float *depths, void (*freport)(double))
{
	Ox9Buffer ray_buffer;
	Ox9LaunchParams params;
	Ox9RayData *data;
	const size_t size = width * height;
	size_t chunk, start, i;

	if (!size)
		return;
	if (!ready) {
		ox9CheckSettings();
		ox9CreateContext(&ctx);
		ox9SceneBuild(&ctx, &scene);
		ox9TracePipeline(&ctx, &pipe);
		ready = 1;
	}

	chunk = size < OX9_PIXELS_PER_LAUNCH ? size : OX9_PIXELS_PER_LAUNCH;
	data = (Ox9RayData *)malloc(sizeof(Ox9RayData) * chunk);
	if (!data)
		error(SYSTEM, "out of memory in renderOptix");
	ox9BufferCreate(&ray_buffer, sizeof(Ox9RayData), chunk);

	memset(&params, 0, sizeof(params));
	ox9SceneParams(&scene, &params);
	ox9SettingsParams(&params);
	params.rays = (Ox9RayData *)ray_buffer.ptr;

	for (start = 0u; start < size; start += chunk) {
		const size_t n = size - start < chunk ? size - start : chunk;
		for (i = 0u; i < n; i++) {	/* pixel (x, y), y = 0 at the bottom, as rpict stores them */
			const size_t p = start + i;
			pixelRay(&data[i], view, (int)(p % width), (int)(p / width), (int)width, (int)height,
				dstrpix, mblur, dblur);
		}
		ox9BufferUpload(&ray_buffer, data);
		params.ray_count = (unsigned int)n;
		params.seed ^= (unsigned int)(start / chunk + 1u) * 0x85ebca6bu + frame * 0xc2b2ae35u;	/* new random numbers per launch */
		ox9AmbientPrepare(&ctx, &pipe, &params, (unsigned int)n, 1u);	/* records persist across frames */
		ox9Launch(&pipe, &params, (unsigned int)n, 1u, 1u);
		ox9AmbientReport();
		ox9BufferDownload(&ray_buffer, data);
		for (i = 0u; i < n; i++) {
			setcolor(colors[start + i], data[i].val.x, data[i].val.y, data[i].val.z);
			depths[start + i] = data[i].length;	/* rxt (raydistance() without mirror distances) */
		}
		if (freport)
			freport(100.0 * (start + n) / size);
	}
	frame++;

	if (directvis) {	/* add bitty sources, as render() in rpict.c (every pixel is a sample) */
		COLOR **pic = (COLOR **)malloc(sizeof(COLOR *) * (height + 1));
		float **zbf = (float **)malloc(sizeof(float *) * (height + 1));
		COLOR *spare = (COLOR *)calloc(width, sizeof(COLOR));
		float *zspare = (float *)calloc(width, sizeof(float));
		if (!pic || !zbf || !spare || !zspare)
			error(SYSTEM, "out of memory in renderOptix");
		for (i = 0u; i < height; i++) {
			pic[i] = colors + i * width;
			zbf[i] = depths + i * width;
		}
		pic[height] = spare;	/* drawsources() may touch one row past the top */
		zbf[height] = zspare;
		init_drawsources(1);
		drawsources(pic, zbf, 0, (int)width, 0, (int)height);
		free(pic); free(zbf); free(spare); free(zspare);
	}

	free(data);
	ox9BufferFree(&ray_buffer);
}

void endOptix(void)
{
	if (!ready)
		return;
	ox9AmbientFree();
	ox9SceneFree(&scene);
	ox9PipelineDestroy(&pipe);
	ox9DestroyContext(&ctx);
	ready = 0;
}
