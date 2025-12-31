/*
 *  ox9_scene.c - translate Radiance's scene for the OptiX 7+ backend.
 *
 *  Faces become triangles in one geometry acceleration structure (GAS);
 *  spheres, bubbles, cones, cups, cylinders, tubes and rings become custom
 *  primitives in a second one. An instance acceleration structure (IAS) on
 *  top holds both. Materials, pattern functions and Radiance's own light
 *  source table (after marksources() and markvirtuals()) are copied into
 *  flat device arrays that ox9_radiance.cuh reads.
 *
 *  Not translated yet (the host warns, as the legacy backend did): meshes,
 *  octree instances, textures, patterns other than the gensky/gendaylit sky
 *  functions, and materials other than plastic, metal, trans, glass,
 *  mirror, light, illum, glow and spotlight.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ray.h"
#include "otypes.h"
#include "otspecial.h"
#include "face.h"
#include "cone.h"
#include "source.h"
#include "ambient.h"
#include "random.h"
#include "triangulate.h"
#include "ox9.h"
#include "ox9_scene.h"

#include <optix_stubs.h>

#define OX9_STRANSILLUM	0x10000	/* must match ox9_radiance.cuh */

/* from ambient.c */
extern double avsum;
extern unsigned int navsum;

typedef struct {
	void *data;
	size_t count, cap, elem;
} Ox9Array;

static void arrayInit(Ox9Array *a, size_t elem)
{
	a->data = NULL;
	a->count = a->cap = 0;
	a->elem = elem;
}

static void *arrayAdd(Ox9Array *a)
{
	if (a->count == a->cap) {
		a->cap = a->cap ? a->cap * 2 : 64;
		a->data = realloc(a->data, a->cap * a->elem);
		if (!a->data)
			error(SYSTEM, "out of memory in ox9 scene translation");
	}
	return (char *)a->data + a->elem * a->count++;
}

static void arrayFree(Ox9Array *a)
{
	free(a->data);
	arrayInit(a, a->elem);
}

typedef struct {
	Ox9Array vertices;		/* float3 */
	Ox9Array indices;		/* uint3 */
	Ox9Array tri_obj;		/* int */
	Ox9Array aabbs;			/* OptixAabb */
	Ox9Array custom_obj;	/* int */
	Ox9Array objects;		/* Ox9Object */
	Ox9Array materials;		/* Ox9Material */
	Ox9Array functions;		/* Ox9Function */
	Ox9Array sources;		/* Ox9Source */
	int *mat_of;			/* OBJECT -> material index (-3 = not done) */
	int *func_of;			/* OBJECT -> function index (-3 = not done) */
	int *obj_of;			/* OBJECT -> object index, -1 if none */
	int vertex_base;		/* first vertex of the face being triangulated */
	int object;				/* object index of the face being triangulated */
	int unhandled[NUMOTYPE];
} Ox9SceneBuild;

static void unhandled(Ox9SceneBuild *b, const OBJREC *o)
{
	b->unhandled[o->otype]++;
}

static const char *baseName(const char *path)
{
	const char *s = strrchr(path, '/');
	const char *t = strrchr(path, '\\');
	if (t > s)
		s = t;
	return s ? s + 1 : path;
}

/* ---- Pattern functions ---- */

static int getFunction(Ox9SceneBuild *b, OBJREC *p)
{
	const OBJECT on = objndx(p);
	Ox9Function f;
	XF bxp;
	int i, nf = 0, first_xf;

	if (on >= 0 && on < nobjects && b->func_of[on] != -3)
		return b->func_of[on];
	memset(&f, 0, sizeof(f));
	if (p->otype == PAT_BFUNC && p->oargs.nsargs >= 2) {
		const char *file = baseName(p->oargs.sarg[1]);
		const int skytype = p->oargs.nfargs ? (int)p->oargs.farg[0] : 0;
		/* CIE clear (1) and intermediate (4) skies need the sun; overcast (2) and uniform (3) do not */
		if (!strcmp(p->oargs.sarg[0], "skybr") && !strcmp(file, "skybright.cal") &&
				p->oargs.nfargs >= ((skytype == 1) | (skytype == 4) ? 7 : 3)) {
			f.type = OX9_F_SKYBRIGHT;
			nf = p->oargs.nfargs < 7 ? p->oargs.nfargs : 7;
		} else if (!strcmp(p->oargs.sarg[0], "skybright") && !strcmp(file, "perezlum.cal") && p->oargs.nfargs >= 10) {
			f.type = OX9_F_PEREZLUM;
			nf = 10;
		}
	}
	if (!f.type) {
		if (on >= 0 && on < nobjects)
			b->func_of[on] = -1;
		return -1;
	}
	for (i = 0; i < nf; i++)
		f.arg[i] = (float)p->oargs.farg[i];
					/* inverse transform, as getfunc() in func.c */
	for (first_xf = 0; first_xf < p->oargs.nsargs && p->oargs.sarg[first_xf][0] != '-'; first_xf++)
		;
	if (first_xf < p->oargs.nsargs) {
		if (invxf(&bxp, p->oargs.nsargs - first_xf, p->oargs.sarg + first_xf) != p->oargs.nsargs - first_xf)
			objerror(p, USER, "bad transform");
	} else
		memset(&bxp, 0, sizeof(bxp)), bxp.xfm[0][0] = bxp.xfm[1][1] = bxp.xfm[2][2] = 1.0, bxp.sca = 1.0;
	/* Radiance multiplies row vectors: v' = v * xfm, so row i of our matrix is column i of xfm. */
	for (i = 0; i < 3; i++) {
		f.xform[3 * i + 0] = (float)bxp.xfm[0][i];
		f.xform[3 * i + 1] = (float)bxp.xfm[1][i];
		f.xform[3 * i + 2] = (float)bxp.xfm[2][i];
	}
	*(Ox9Function *)arrayAdd(&b->functions) = f;
	i = (int)b->functions.count - 1;
	if (on >= 0 && on < nobjects)
		b->func_of[on] = i;
	return i;
}

/* ---- Materials ---- */

static int getMaterial(Ox9SceneBuild *b, OBJREC *m);

/* Alternate material named by a mirror or illum string argument. */
static int getAlternate(Ox9SceneBuild *b, OBJREC *m)
{
	OBJECT alt;
	OBJREC *am;
	if (!m->oargs.nsargs)
		return -1;
	if (!strcmp(m->oargs.sarg[0], VOIDID))
		return -2;
	alt = lastmod(objndx(m), m->oargs.sarg[0]);
	if (alt == OVOID || !(am = findmaterial(objptr(alt))))
		return -1;
	return getMaterial(b, am);
}

static int getMaterial(Ox9SceneBuild *b, OBJREC *m)
{
	const OBJECT on = objndx(m);
	Ox9Material x;
	OBJECT mod;
	int index, i, nf;

	if (!m)
		return -1;
	if (on >= 0 && on < nobjects && b->mat_of[on] != -3)
		return b->mat_of[on];

	index = (int)b->materials.count;
	arrayAdd(&b->materials);
	if (on >= 0 && on < nobjects)
		b->mat_of[on] = index;	/* before recursing into alternates */

	memset(&x, 0, sizeof(x));
	x.type = m->otype;
	x.func = -1;
	x.alt = -1;
	if (istransp(m->otype))
		x.flags |= OX9_MF_TRANSP;
	nf = m->oargs.nfargs;
	switch (m->otype) {
	case MAT_PLASTIC:
	case MAT_METAL:
		if (nf != 5)
			objerror(m, USER, "bad number of arguments");
		break;
	case MAT_TRANS:
		if (nf != 7)
			objerror(m, USER, "bad number of arguments");
		break;
	case MAT_GLASS:
		if (nf != 3 && nf != 4)
			objerror(m, USER, "bad arguments");
		break;
	case MAT_MIRROR:
		if (nf != 3 || m->oargs.nsargs > 1)
			objerror(m, USER, "bad number of arguments");
		break;
	case MAT_LIGHT:
	case MAT_ILLUM:
		if (nf != 3)
			objerror(m, USER, "bad # arguments");
		break;
	case MAT_GLOW:
		if (nf != 4)
			objerror(m, USER, "bad # arguments");
		break;
	case MAT_SPOT:
		if (nf != 7)
			objerror(m, USER, "bad # arguments");
		break;
	default:
		x.flags |= OX9_MF_UNHANDLED;
		unhandled(b, m);
		nf = 0;
		break;
	}
	for (i = 0; i < nf && i < 10; i++)
		x.arg[i] = (float)m->oargs.farg[i];
	if (m->otype == MAT_GLASS && nf == 3)
		x.arg[3] = 1.52f;	/* RINDEX in glass.c */
	if (m->otype == MAT_SPOT) {
		SPOT *s = makespot(m);
		if (!s)
			error(SYSTEM, "out of memory in makespot");
		x.arg[4] = (float)s->aim[0];
		x.arg[5] = (float)s->aim[1];
		x.arg[6] = (float)s->aim[2];
		x.arg[7] = s->siz;
		x.arg[8] = s->flen;
	}
	if (m->otype == MAT_MIRROR || m->otype == MAT_ILLUM)
		x.alt = getAlternate(b, m);
	if (m->otype == MAT_ILLUM && x.alt == -2)
		x.alt = -1;	/* void: pass the ray through */

	/* Patterns and textures below the material (raytexture()) */
	for (mod = m->omod; mod != OVOID; ) {
		OBJREC *p = objptr(mod);
		if (p->otype == MOD_ALIAS) {
			mod = p->oargs.nsargs ? lastmod(mod, p->oargs.sarg[0]) : p->omod;
			continue;
		}
		if ((p->otype == PAT_BFUNC || p->otype == PAT_CFUNC) && x.func < 0 && (i = getFunction(b, p)) >= 0)
			x.func = i;
		else
			unhandled(b, p);
		mod = p->omod;
	}
	((Ox9Material *)b->materials.data)[index] = x;
	return index;
}

extern OBJECT ambset[];		/* ambient.c: -ae/-ai modifiers */

int (*ox9TrackedModifier)(int mod) = NULL;

/* ---- Geometry ---- */

static int addObject(Ox9SceneBuild *b, OBJREC *o, int material)
{
	Ox9Object *x = (Ox9Object *)arrayAdd(&b->objects);
	memset(x, 0, sizeof(*x));
	x->otype = o->otype;
	x->material = material;
	x->func = -1;
	if (ambincl != -1 && ambincl != inset(ambset, o->omod))
		x->flags |= OX9_OF_AMBEXCL;
	x->cmod = ox9TrackedModifier && o->omod != OVOID ? ox9TrackedModifier(o->omod) : -1;
	b->obj_of[objndx(o)] = (int)b->objects.count - 1;
	return (int)b->objects.count - 1;
}

static void addTriangleIndices(Ox9SceneBuild *b, int i0, int i1, int i2)
{
	unsigned int *t = (unsigned int *)arrayAdd(&b->indices);
	t[0] = (unsigned int)(b->vertex_base + i0);
	t[1] = (unsigned int)(b->vertex_base + i1);
	t[2] = (unsigned int)(b->vertex_base + i2);
	*(int *)arrayAdd(&b->tri_obj) = b->object;
}

static int triangleCallback(const Vert2_list *tp, int a, int c, int d)
{
	addTriangleIndices((Ox9SceneBuild *)tp->p, a, c, d);
	return 1;
}

static void addFace(Ox9SceneBuild *b, OBJREC *o, int material)
{
	FACE *f = getface(o);
	Ox9Object *x;
	size_t tri0, idx0;
	int i;

	if (f->area == 0.0)
		return;
	b->object = addObject(b, o, material);
	x = (Ox9Object *)b->objects.data + b->object;
	x->normal = make_float3_host(f->norm);
	b->vertex_base = (int)b->vertices.count;
	{
		/* Grow the face by a hair. Radiance tests "inside polygon" in double
		 * precision and counts rays through a boundary edge or corner as hits;
		 * in float those rays can slip past the triangles. Interior edges of
		 * the triangulation are watertight and are not affected. */
		double c[3] = { 0.0, 0.0, 0.0 }, scale = 1.0, eps;
		int k;
		for (i = 0; i < f->nv; i++)
			for (k = 0; k < 3; k++) {
				c[k] += VERTEX(f, i)[k] / f->nv;
				if (fabs(VERTEX(f, i)[k]) > scale)
					scale = fabs(VERTEX(f, i)[k]);
			}
		eps = 2e-6 * scale;
		for (i = 0; i < f->nv; i++) {
			double v[3], d[3], len;
			for (k = 0; k < 3; k++) {
				v[k] = VERTEX(f, i)[k];
				d[k] = v[k] - c[k];
			}
			len = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
			if (len > 0.0)
				for (k = 0; k < 3; k++)
					v[k] += d[k] * (eps / len);
			*(float3 *)arrayAdd(&b->vertices) = make_float3_host(v);
		}
	}
	tri0 = b->tri_obj.count;
	idx0 = b->indices.count;
	if (f->nv == 3)
		addTriangleIndices(b, 0, 1, 2);
	else {	/* triangulate as the legacy backend did (concave faces too) */
		Vert2_list *v2l = polyAlloc(f->nv);
		if (!v2l)
			error(SYSTEM, "out of memory in polyAlloc");
		for (i = 0; i < f->nv; i++) {	/* keep the winding direction */
			if (f->norm[f->ax] > 0) {
				v2l->v[i].mX = VERTEX(f, i)[(f->ax + 1) % 3];
				v2l->v[i].mY = VERTEX(f, i)[(f->ax + 2) % 3];
			} else {
				v2l->v[i].mX = VERTEX(f, i)[(f->ax + 2) % 3];
				v2l->v[i].mY = VERTEX(f, i)[(f->ax + 1) % 3];
			}
		}
		v2l->p = b;
		if (!polyTriangulate(v2l, triangleCallback)) {
			b->tri_obj.count = tri0;
			b->indices.count = idx0;
			objerror(o, WARNING, "triangulation failed");
		}
		polyFree(v2l);
	}
}

static void addBox(Ox9SceneBuild *b, const double lo[3], const double hi[3], int object)
{
	OptixAabb *a = (OptixAabb *)arrayAdd(&b->aabbs);
	const double pad = 1e-5;
	a->minX = (float)(lo[0] - pad * (1.0 + fabs(lo[0])));
	a->minY = (float)(lo[1] - pad * (1.0 + fabs(lo[1])));
	a->minZ = (float)(lo[2] - pad * (1.0 + fabs(lo[2])));
	a->maxX = (float)(hi[0] + pad * (1.0 + fabs(hi[0])));
	a->maxY = (float)(hi[1] + pad * (1.0 + fabs(hi[1])));
	a->maxZ = (float)(hi[2] + pad * (1.0 + fabs(hi[2])));
	*(int *)arrayAdd(&b->custom_obj) = object;
}

/* Extend lo/hi by a disk of radius r centered at c with unit normal n. */
static void diskBox(double lo[3], double hi[3], const double c[3], const double n[3], double r)
{
	int i;
	for (i = 0; i < 3; i++) {
		const double e = r * sqrt(fmax(0.0, 1.0 - n[i] * n[i]));
		if (c[i] - e < lo[i]) lo[i] = c[i] - e;
		if (c[i] + e > hi[i]) hi[i] = c[i] + e;
	}
}

static void addSphere(Ox9SceneBuild *b, OBJREC *o, int material)
{
	double r, lo[3], hi[3];
	Ox9Object *x;
	int i, obj;
	if (o->oargs.nfargs != 4)
		objerror(o, USER, "bad # arguments");
	r = o->oargs.farg[3];
	if (r < -FTINY) {	/* o_sphere() does the same */
		objerror(o, WARNING, "negative radius");
		o->otype = o->otype == OBJ_SPHERE ? OBJ_BUBBLE : OBJ_SPHERE;
		r = o->oargs.farg[3] = -r;
	} else if (r <= FTINY)
		objerror(o, USER, "zero radius");
	obj = addObject(b, o, material);
	x = (Ox9Object *)b->objects.data + obj;
	x->p0 = make_float3_host(o->oargs.farg);
	x->r0 = (float)r;
	for (i = 0; i < 3; i++) {
		lo[i] = o->oargs.farg[i] - r;
		hi[i] = o->oargs.farg[i] + r;
	}
	addBox(b, lo, hi, obj);
}

static void addCone(Ox9SceneBuild *b, OBJREC *o, int material)
{
	CONE *co = getcone(o, 0);	/* may change o->otype for negative radii */
	double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
	Ox9Object *x;
	int obj;
	if (!co)
		return;
	obj = addObject(b, o, material);
	x = (Ox9Object *)b->objects.data + obj;
	x->p0 = make_float3_host(CO_P0(co));
	x->p1 = make_float3_host(CO_P1(co));
	x->normal = make_float3_host(co->ad);
	x->r0 = (float)CO_R0(co);
	x->r1 = (float)CO_R1(co);
	x->length = (float)co->al;
	diskBox(lo, hi, CO_P0(co), co->ad, o->otype == OBJ_RING ? CO_R1(co) : CO_R0(co));
	if (o->otype != OBJ_RING)
		diskBox(lo, hi, CO_P1(co), co->ad, CO_R1(co));
	addBox(b, lo, hi, obj);
}

/* ---- Sources ---- */

static void addSources(Ox9SceneBuild *b)
{
	int sn;
	for (sn = 0; sn < nsources; sn++) {
		const SRCREC *s = &source[sn];
		Ox9Source x;
		OBJREC *m;
		memset(&x, 0, sizeof(x));
		x.sloc = make_float3_host(s->sloc);
		x.ss[0] = make_float3_host(s->ss[0]);
		x.ss[1] = make_float3_host(s->ss[1]);
		x.ss[2] = make_float3_host(s->ss[2]);
		x.srad = s->srad;
		x.ss2 = s->ss2;
		x.prox = s->sl.prox;
		x.sflags = s->sflags;
		x.obj = (s->sflags & SDISTANT) && !(s->sflags & SVIRTUAL) ? -1 : b->obj_of[objndx(s->so)];
		x.otype = s->so->otype;
		x.next = (s->sflags & SVIRTUAL) ? s->sa.sv.sn : -1;
		m = findmaterial(objptr(s->so->omod));
		x.material = m ? getMaterial(b, m) : -1;
		x.weak = m && (m->otype == MAT_ILLUM || m->otype == MAT_GLOW);
		if (!m || (m->otype == MAT_ILLUM && (!m->oargs.nsargs || !strcmp(m->oargs.sarg[0], VOIDID))))
			x.sflags |= OX9_STRANSILLUM;
		if ((s->sflags & SSPOT) && s->sl.s) {
			x.has_spot = 1;
			x.spot_aim = make_float3_host(s->sl.s->aim);
			x.spot_siz = s->sl.s->siz;
			x.spot_flen = s->sl.s->flen;
		}
		x.robj = objndx(s->so);
		x.cmod = ox9TrackedModifier && s->so->omod != OVOID ? ox9TrackedModifier(s->so->omod) : -1;
		if (x.obj < 0 && !((s->sflags & SDISTANT) && !(s->sflags & SVIRTUAL)))
			objerror(s->so, WARNING, "light source surface has no GPU geometry");
		*(Ox9Source *)arrayAdd(&b->sources) = x;
	}
}

/* ---- Acceleration structures ---- */

static OptixTraversableHandle buildAccel(Ox9Context *ctx, const OptixBuildInput *input, CUdeviceptr *out)
{
	OptixAccelBuildOptions options;
	OptixAccelBufferSizes sizes;
	OptixTraversableHandle handle = 0;
	CUdeviceptr temp = 0;

	memset(&options, 0, sizeof(options));
	options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
	options.operation = OPTIX_BUILD_OPERATION_BUILD;
	OX9_CHECK(optixAccelComputeMemoryUsage(ctx->optix, &options, input, 1u, &sizes));
	CUDA_CHECK(cudaMalloc((void **)&temp, sizes.tempSizeInBytes));
	CUDA_CHECK(cudaMalloc((void **)out, sizes.outputSizeInBytes));
	OX9_CHECK(optixAccelBuild(ctx->optix, ctx->stream, &options, input, 1u, temp, sizes.tempSizeInBytes,
		*out, sizes.outputSizeInBytes, &handle, NULL, 0u));
	CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
	CUDA_CHECK(cudaFree((void *)temp));
	return handle;
}

static void uploadArray(Ox9Buffer *buf, const Ox9Array *a)
{
	ox9BufferCreate(buf, a->elem, a->count ? a->count : 1u);
	if (a->count)
		ox9BufferUpload(buf, a->data);
	else
		ox9BufferClear(buf);
}

void ox9SceneBuild(Ox9Context *ctx, Ox9Scene *scene)
{
	Ox9SceneBuild b;
	Ox9Material lamb;
	OptixInstance instances[2];
	unsigned int instance_count = 0u, geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	OBJECT on;
	int i;
	const clock_t start = clock();

	memset(scene, 0, sizeof(*scene));
	memset(&b, 0, sizeof(b));
	arrayInit(&b.vertices, sizeof(float3));
	arrayInit(&b.indices, 3 * sizeof(unsigned int));
	arrayInit(&b.tri_obj, sizeof(int));
	arrayInit(&b.aabbs, sizeof(OptixAabb));
	arrayInit(&b.custom_obj, sizeof(int));
	arrayInit(&b.objects, sizeof(Ox9Object));
	arrayInit(&b.materials, sizeof(Ox9Material));
	arrayInit(&b.functions, sizeof(Ox9Function));
	arrayInit(&b.sources, sizeof(Ox9Source));
	b.mat_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	b.func_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	b.obj_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	if (!b.mat_of || !b.func_of || !b.obj_of)
		error(SYSTEM, "out of memory in ox9 scene translation");
	for (on = 0; on <= nobjects; on++) {
		b.mat_of[on] = b.func_of[on] = -3;
		b.obj_of[on] = -1;
	}

	/* Material 0 is Lambertian (Lamb in raytrace.c), for -i and -I. */
	memset(&lamb, 0, sizeof(lamb));
	lamb.type = MAT_PLASTIC;
	lamb.func = lamb.alt = -1;
	lamb.arg[0] = lamb.arg[1] = lamb.arg[2] = (float)PI;
	*(Ox9Material *)arrayAdd(&b.materials) = lamb;

	for (on = 0; on < nsceneobjs; on++) {
		OBJREC *o = objptr(on);
		OBJREC *m;
		int material;
		if (ismodifier(o->otype))
			continue;
		switch (o->otype) {
		case OBJ_FACE:
		case OBJ_SPHERE:
		case OBJ_BUBBLE:
		case OBJ_CONE:
		case OBJ_CUP:
		case OBJ_CYLINDER:
		case OBJ_TUBE:
		case OBJ_RING:
			break;
		case OBJ_SOURCE:
			continue;	/* in the source table */
		default:
			unhandled(&b, o);
			continue;
		}
		/* Modifiers between the object and its material (rare) are not applied. */
		{
			OBJECT mod = o->omod;
			while (mod != OVOID && !ismaterial(objptr(mod)->otype) && objptr(mod)->otype != MOD_ALIAS) {
				unhandled(&b, objptr(mod));
				mod = objptr(mod)->omod;
			}
		}
		m = o->omod == OVOID ? NULL : findmaterial(o);
		material = m ? getMaterial(&b, m) : -1;
		if (o->otype == OBJ_FACE)
			addFace(&b, o, material);
		else if (o->otype == OBJ_SPHERE || o->otype == OBJ_BUBBLE)
			addSphere(&b, o, material);
		else
			addCone(&b, o, material);
	}
	addSources(&b);

	for (i = 0; i < NUMOTYPE; i++)
		if (b.unhandled[i]) {
			sprintf(errmsg, "no GPU support for %d instance%s of %s", b.unhandled[i],
				b.unhandled[i] != 1 ? "s" : "", ofun[i].funame);
			error(WARNING, errmsg);
		}

	/* Upload */
	uploadArray(&scene->objects, &b.objects);
	uploadArray(&scene->tri_obj, &b.tri_obj);
	uploadArray(&scene->custom_obj, &b.custom_obj);
	uploadArray(&scene->materials, &b.materials);
	uploadArray(&scene->functions, &b.functions);
	uploadArray(&scene->sources, &b.sources);
	scene->source_count = (int)b.sources.count;
	scene->lamb = 0;

	memset(instances, 0, sizeof(instances));
	if (b.indices.count) {
		OptixBuildInput in;
		uploadArray(&scene->vertices, &b.vertices);
		uploadArray(&scene->indices, &b.indices);
		memset(&in, 0, sizeof(in));
		in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
		in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
		in.triangleArray.vertexStrideInBytes = sizeof(float3);
		in.triangleArray.numVertices = (unsigned int)b.vertices.count;
		in.triangleArray.vertexBuffers = &scene->vertices.ptr;
		in.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
		in.triangleArray.indexStrideInBytes = 3 * sizeof(unsigned int);
		in.triangleArray.numIndexTriplets = (unsigned int)b.indices.count;
		in.triangleArray.indexBuffer = scene->indices.ptr;
		in.triangleArray.flags = &geometry_flags;
		in.triangleArray.numSbtRecords = 1u;
		instances[instance_count].traversableHandle = buildAccel(ctx, &in, &scene->gas_triangles);
		instances[instance_count].sbtOffset = 0u;	/* hit group record 0: triangles */
		instances[instance_count].instanceId = 0u;
		instance_count++;
	}
	if (b.aabbs.count) {
		OptixBuildInput in;
		uploadArray(&scene->aabbs, &b.aabbs);
		memset(&in, 0, sizeof(in));
		in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
		in.customPrimitiveArray.aabbBuffers = &scene->aabbs.ptr;
		in.customPrimitiveArray.numPrimitives = (unsigned int)b.aabbs.count;
		in.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
		in.customPrimitiveArray.flags = &geometry_flags;
		in.customPrimitiveArray.numSbtRecords = 1u;
		instances[instance_count].traversableHandle = buildAccel(ctx, &in, &scene->gas_custom);
		instances[instance_count].sbtOffset = 1u;	/* hit group record 1: custom primitives */
		instances[instance_count].instanceId = 1u;
		instance_count++;
	}
	if (instance_count) {
		OptixBuildInput in;
		unsigned int k;
		for (k = 0u; k < instance_count; k++) {
			instances[k].transform[0] = instances[k].transform[5] = instances[k].transform[10] = 1.0f;
			instances[k].visibilityMask = 255u;
			instances[k].flags = OPTIX_INSTANCE_FLAG_NONE;
		}
		ox9BufferCreate(&scene->instances, sizeof(OptixInstance), instance_count);
		ox9BufferUpload(&scene->instances, instances);
		memset(&in, 0, sizeof(in));
		in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
		in.instanceArray.instances = scene->instances.ptr;
		in.instanceArray.numInstances = instance_count;
		scene->top = buildAccel(ctx, &in, &scene->ias);
	}

	if (optix_verbosity > 0) {
		sprintf(errmsg, "GPU scene: %u triangles, %u custom primitives, %u materials, %u sources (%.3f s)\n",
			(unsigned int)b.indices.count, (unsigned int)b.aabbs.count, (unsigned int)b.materials.count,
			(unsigned int)b.sources.count, (double)(clock() - start) / CLOCKS_PER_SEC);
		eputs(errmsg);
	}

	arrayFree(&b.vertices);
	arrayFree(&b.indices);
	arrayFree(&b.tri_obj);
	arrayFree(&b.aabbs);
	arrayFree(&b.custom_obj);
	arrayFree(&b.objects);
	arrayFree(&b.materials);
	arrayFree(&b.functions);
	arrayFree(&b.sources);
	free(b.mat_of);
	free(b.func_of);
	free(b.obj_of);
}

void ox9SceneParams(const Ox9Scene *scene, Ox9LaunchParams *params)
{
	params->top = scene->top;
	params->objects = (const Ox9Object *)scene->objects.ptr;
	params->tri_obj = (const int *)scene->tri_obj.ptr;
	params->custom_obj = (const int *)scene->custom_obj.ptr;
	params->materials = (const Ox9Material *)scene->materials.ptr;
	params->functions = (const Ox9Function *)scene->functions.ptr;
	params->sources = (const Ox9Source *)scene->sources.ptr;
	params->source_count = scene->source_count;
	params->lamb = scene->lamb;
}

/* Radiance settings shared by all launches (from ray.h globals). */
void ox9SettingsParams(Ox9LaunchParams *params)
{
	double l, d;
	params->minweight = (float)minweight;
	params->maxdepth = maxdepth;
	params->backvis = backvis;
	params->directvis = directvis;
	params->do_irrad = do_irrad;
	params->specthresh = (float)specthresh;
	params->specjitter = (float)specjitter;
	params->dstrsrc = (float)dstrsrc;
	params->srcsizerat = (float)srcsizerat;
	/* -u+: new random numbers each run, from the generator Radiance seeded with the time */
	params->seed = rand_samp ? ((unsigned int)random() << 16) ^ (unsigned int)random() ^ 0x9e3779b9u : 0x9e3779b9u;
	params->max_rays = 1u << 20;
	params->ambounce = ambounce;
	params->ambdiv = ambdiv;
	if (ambacc > FTINY && ambounce > 0 && ambdiv > 0) {	/* irradiance cache */
		params->ambacc = (float)ambacc;
		params->minarad = (float)minarad;
		params->maxarad = (float)maxarad;
		params->cusize = (float)thescene.cusize;
	} else
		params->ambacc = 0.0f;
					/* multambient() without an ambient calculation (dumbamb) */
	if ((ambvwt <= 0) | (navsum == 0)) {
		params->ambval.x = colval(ambval, RED);
		params->ambval.y = colval(ambval, GRN);
		params->ambval.z = colval(ambval, BLU);
	} else if ((l = bright(ambval)) > FTINY) {
		d = (log(l) * (double)ambvwt + avsum) / (double)(ambvwt + navsum);
		d = exp(d) / l;
		params->ambval.x = (float)(colval(ambval, RED) * d);
		params->ambval.y = (float)(colval(ambval, GRN) * d);
		params->ambval.z = (float)(colval(ambval, BLU) * d);
	} else {
		d = exp(avsum / (double)navsum);
		params->ambval.x = params->ambval.y = params->ambval.z = (float)d;
	}
}

/* ---- Shared by rtrace and rcontrib ---- */

void ox9CheckSettings(void)
{
	if (ambounce > 0 && ambdiv > 0) {
		if (ambssamp > 0)
			error(WARNING, "the OptiX 9 backend does not super-sample the ambient "
				"hemisphere; results are as with -as 0");
		if (ambacc > FTINY && ambfile != NULL && ambfile[0])
			error(WARNING, "the OptiX 9 backend neither reads nor writes ambient files; -af ignored");
	}
}

void ox9TracePipeline(Ox9Context *ctx, Ox9Pipeline *pipe)
{
	OptixModule module;
	unsigned int hit_groups[3];

	/* One ray type; hit group record 0 for triangles, 1 for custom primitives,
	 * OX9_SBT_AMBIENT for irradiance cache records */
	ox9PipelineInit(pipe, ctx, 0u);
	module = ox9LoadModule(pipe, "ox9_rtrace");
	ox9SetRaygen(pipe, module, "__raygen__rtrace");
	ox9SetException(pipe, module, "__exception__all");
	ox9SetMiss(pipe, OX9_RAY_RADIANCE, module, "__miss__radiance");
	hit_groups[0] = ox9AddHitgroup(pipe, module, "__closesthit__triangle", NULL, NULL, NULL, NULL);
	hit_groups[1] = ox9AddHitgroup(pipe, module, "__closesthit__custom", NULL, NULL, module, "__intersection__custom");
	hit_groups[OX9_SBT_AMBIENT] = ox9AddHitgroup(pipe, NULL, NULL, NULL, NULL, module, "__intersection__ambient");
	ox9PipelineLink(pipe, 1u);	/* ray trees are walked iteratively in ray generation */
	ox9BuildSbt(pipe, 3u, hit_groups, NULL);
}

void ox9SceneFree(Ox9Scene *scene)
{
	ox9BufferFree(&scene->objects);
	ox9BufferFree(&scene->tri_obj);
	ox9BufferFree(&scene->custom_obj);
	ox9BufferFree(&scene->materials);
	ox9BufferFree(&scene->functions);
	ox9BufferFree(&scene->sources);
	ox9BufferFree(&scene->vertices);
	ox9BufferFree(&scene->indices);
	ox9BufferFree(&scene->aabbs);
	ox9BufferFree(&scene->instances);
	if (scene->gas_triangles) CUDA_CHECK(cudaFree((void *)scene->gas_triangles));
	if (scene->gas_custom) CUDA_CHECK(cudaFree((void *)scene->gas_custom));
	if (scene->ias) CUDA_CHECK(cudaFree((void *)scene->ias));
	memset(scene, 0, sizeof(*scene));
}
