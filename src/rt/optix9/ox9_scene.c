/*
 *  ox9_scene.c - translate Radiance's scene for the OptiX 7+ backend.
 *
 *  The objects of the scene, of each instanced octree and of each mesh file
 *  form a geometry set: faces and mesh triangles become triangles in one
 *  geometry acceleration structure (GAS); spheres, bubbles, cones, cups,
 *  cylinders, tubes and rings become custom primitives in a second one. An
 *  instance acceleration structure (IAS) on top places every set: the scene
 *  once, and each octree instance or mesh with its transform. Nested
 *  instances are flattened into the one IAS. Materials, pattern functions
 *  and Radiance's own light source table (after marksources() and
 *  markvirtuals()) are copied into flat device arrays that ox9_radiance.cuh
 *  reads.
 *
 *  Not translated yet (the host warns, as the legacy backend did): textures,
 *  patterns other than the gensky/gendaylit sky functions, and materials
 *  other than plastic, metal, trans, glass, mirror, light, illum, glow and
 *  spotlight.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ray.h"
#include "paths.h"
#include "otypes.h"
#include "otspecial.h"
#include "face.h"
#include "cone.h"
#include "source.h"
#include "ambient.h"
#include "random.h"
#include "triangulate.h"
#include "instance.h"
#include "mesh.h"
#include "ox9.h"
#include "func.h"
#include "ox9_scene.h"
#include "ox9_calc.h"
#include "pmap.h"
#include "data.h"
#include "font.h"
#include "bsdf.h"
#include "ox9_bsdf.h"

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

/* n more elements at once (uninitialized); returns the first. */
static void *arrayGrow(Ox9Array *a, size_t n)
{
	if (a->count + n > a->cap) {
		while (a->count + n > a->cap)
			a->cap = a->cap ? a->cap * 2 : 64;
		a->data = realloc(a->data, a->cap * a->elem);
		if (!a->data)
			error(SYSTEM, "out of memory in ox9 scene translation");
	}
	a->count += n;
	return (char *)a->data + a->elem * (a->count - n);
}

static void arrayFree(Ox9Array *a)
{
	free(a->data);
	arrayInit(a, a->elem);
}

/* The objects of the scene, of one octree file or of one mesh file. */
typedef struct {
	const void *key;		/* SCENE or MESH; NULL for the scene */
	size_t tri_first, tri_count;	/* range of indices and tri_obj */
	size_t cus_first, cus_count;	/* range of aabbs and custom_obj */
	OptixTraversableHandle gas[2];	/* triangles, custom primitives (0 if none) */
} Ox9GeomSet;

/* A placement of a geometry set in the IAS. */
typedef struct {
	int set;
	FULLXF xf;				/* local to world; identity for the scene */
	int identity;
} Ox9Placement;

#define OX9_MAXNEST	16		/* octree instances inside octree instances */

typedef struct {
	const void *key;		/* a data array's values, a FONT or a text OBJREC */
	int off;				/* where they are in words */
} Ox9WordsKey;

typedef struct {
	OBJECT on;
	int src, func, func2, data;
} Ox9SrcKey;

typedef struct {
	Ox9Array vertices;		/* float3 */
	Ox9Array vattr;			/* Ox9VertAttr, parallel to vertices */
	Ox9Array indices;		/* uint3 */
	Ox9Array tri_obj;		/* int */
	Ox9Array aabbs;			/* OptixAabb */
	Ox9Array custom_obj;	/* int */
	Ox9Array objects;		/* Ox9Object */
	Ox9Array hit_ro;		/* OBJREC *: r->ro for a hit on each object (rtrace outputs) */
	Ox9Array materials;		/* Ox9Material */
	Ox9Array functions;		/* Ox9Function */
	Ox9Array mods;			/* Ox9Mod */
	Ox9Code code;			/* compiled functions */
	Ox9Array data;			/* Ox9Data */
	Ox9Array words;			/* unsigned int: data values, pictures, texts, fonts */
	Ox9Array wkeys;			/* Ox9WordsKey: what is already in words */
	Ox9Array srcs;			/* Ox9SrcKey: the values of data and text patterns, per object */
	int generic_sky;		/* compile the sky functions too (ox9_calc.c tests) */
	OBJECT clipmods[32];	/* modifiers antimatter clips: bit i is clipmods[i] */
	int nclip;
	unsigned int *srcmist;	/* per source: bits of the mists that name it (Ox9Source.mist) */
	int nmist;				/* mists with source lists so far */
	Ox9Array sources;		/* Ox9Source */
	Ox9Array sets;			/* Ox9GeomSet */
	Ox9Array places;		/* Ox9Placement */
	Ox9Array instances;		/* Ox9Instance, parallel to places */
	int *mat_of;			/* OBJECT -> shading of its modifier chain (-3 = not done) */
	int *func_of;			/* OBJECT -> function index (-3 = not done) */
	int *obj_of;			/* OBJECT -> object index, -1 if none */
	int vertex_base;		/* first vertex of the face being triangulated */
	int object;				/* object index of the face being triangulated */
	int has_mesh;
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

/* Rows 0-3, columns 0-2 of a Radiance transform (row vectors). */
static void setXf(float *dst, const XF *x)
{
	int i, j;
	for (i = 0; i < 4; i++)
		for (j = 0; j < 3; j++)
			dst[3 * i + j] = (float)x->xfm[i][j];
}

/* A function of the n expressions of mf (getfunc() of p) then calls of the
 * nf functions in fnames with nin inputs (ox9CalcCompileFunc()); brdf makes
 * setbrdfunc()'s variables available and dofwd keeps mf->fxp. Returns its
 * index, or -1 after a warning if the GPU cannot evaluate it. */
static int calcFunction(Ox9SceneBuild *b, OBJREC *p, MFUNC *mf, int n, int brdf, char **fnames, int nf, int nin, int dofwd)
{
	Ox9Function f;
	memset(&f, 0, sizeof(f));
	f.type = OX9_F_CALC;
	f.nout = n + nf;
	f.entry = ox9CalcCompileFunc(&b->code, p, mf->ep, n, brdf, fnames, nf, nin);
	if (f.entry < 0)
		return -1;
	setXf(f.bxf, mf->bxp);
	f.bsca = (float)mf->bxp->sca;
	setXf(f.fxf, dofwd ? mf->fxp : &unitxf);
	f.fsca = (float)(dofwd ? mf->fxp->sca : 1.0);
	*(Ox9Function *)arrayAdd(&b->functions) = f;
	return (int)b->functions.count - 1;
}

/* The function of pattern, texture or mixture p: the sky generators'
 * brightfunc patterns natively, any other .cal expression compiled.
 * Returns -1, after a warning, if the GPU cannot evaluate it. */
static int getFunction(Ox9SceneBuild *b, OBJREC *p)
{
	const OBJECT on = objndx(p);
	Ox9Function f;
	XF bxp;
	int i, nf = 0, first_xf;

	if (on >= 0 && on < nobjects && b->func_of[on] != -3)
		return b->func_of[on];
	memset(&f, 0, sizeof(f));
	if (p->otype == PAT_BFUNC && p->oargs.nsargs >= 2 && !b->generic_sky) {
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
	if (f.type) {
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
	} else {
		/* p_bfunc(), p_cfunc(), t_func() and mx_func() parse these */
		int ff, nexpr, dofwd = 0;
		unsigned int ef;
		MFUNC *mf;
		switch (p->otype) {
		case PAT_BFUNC: ff = 1; ef = 0x1; nexpr = 1; break;
		case PAT_CFUNC: ff = 3; ef = 0x7; nexpr = 3; break;
		case TEX_FUNC: ff = 3; ef = 0x7; nexpr = 3; dofwd = 1; break;
		case MIX_FUNC: ff = 3; ef = 0x4; nexpr = 1; break;
		default:
			unhandled(b, p);
			if (on >= 0 && on < nobjects)
				b->func_of[on] = -1;
			return -1;
		}
		if (p->oargs.nsargs <= ff)
			objerror(p, USER, "bad # arguments");
		mf = getfunc(p, ff, ef, dofwd);
		i = calcFunction(b, p, mf, nexpr, 0, NULL, 0, 0, dofwd);
		if (on >= 0 && on < nobjects)
			b->func_of[on] = i;
		return i;
	}
	*(Ox9Function *)arrayAdd(&b->functions) = f;
	i = (int)b->functions.count - 1;
	if (on >= 0 && on < nobjects)
		b->func_of[on] = i;
	return i;
}

/* ---- Data arrays, pictures and texts (data.c, text.c) ---- */

static int findWords(Ox9SceneBuild *b, const void *key)
{
	size_t i;
	for (i = 0; i < b->wkeys.count; i++)
		if (((Ox9WordsKey *)b->wkeys.data)[i].key == key)
			return ((Ox9WordsKey *)b->wkeys.data)[i].off;
	return -1;
}

static void keepWords(Ox9SceneBuild *b, const void *key, int off)
{
	Ox9WordsKey *k = (Ox9WordsKey *)arrayAdd(&b->wkeys);
	k->key = key;
	k->off = off;
}

/* n words, uninitialized; returns the offset of the first. */
static int addWords(Ox9SceneBuild *b, size_t n)
{
	const size_t off = b->words.count;
	if (off + n > 0x7fffffffu)
		error(USER, "data arrays and pictures too large for the GPU");
	arrayGrow(&b->words, n);
	return (int)off;
}

static unsigned int *wordAt(Ox9SceneBuild *b, int off)
{
	return (unsigned int *)b->words.data + off;
}

static int addFloats(Ox9SceneBuild *b, const DATATYPE *v, size_t n)
{
	const int off = addWords(b, n);
	size_t i;
	for (i = 0; i < n; i++)
		memcpy(wordAt(b, off) + i, v + i, sizeof(float));
	return off;
}

/* A descriptor of data array dp (getdata(), or one channel of getpict());
 * the values are uploaded once however often the array is used. */
static int addData(Ox9SceneBuild *b, DATARRAY *dp)
{
	Ox9Data d;
	size_t n = 1;
	int i;
	const void *key = dp->type == DATATY ? (const void *)dp->arr.d : (const void *)dp->arr.c;
	memset(&d, 0, sizeof(d));
	d.nd = dp->nd;
	d.type = dp->type == DATATY ? 0 : dp->type == RED ? 1 : dp->type == GRN ? 2 : 3;
	for (i = 0; i < dp->nd; i++) {
		d.dim[i].org = dp->dim[i].org;
		d.dim[i].siz = dp->dim[i].siz;
		d.dim[i].ne = dp->dim[i].ne;
		d.dim[i].p = dp->dim[i].p ? addFloats(b, dp->dim[i].p, (size_t)dp->dim[i].ne) : -1;
		n *= (size_t)dp->dim[i].ne;
	}
	if ((d.arr = findWords(b, key)) < 0) {
		if (dp->type == DATATY)
			d.arr = addFloats(b, dp->arr.d, n);
		else {
			d.arr = addWords(b, n);
			memcpy(wordAt(b, d.arr), dp->arr.c, n * sizeof(COLR));
		}
		keepWords(b, key, d.arr);
	}
	*(Ox9Data *)arrayAdd(&b->data) = d;
	return (int)b->data.count - 1;
}

/* A font's glyphs (getfont()). */
static int addFont(Ox9SceneBuild *b, FONT *f)
{
	int off = findWords(b, f), g;
	if (off >= 0)
		return off;
	off = addWords(b, 256);
	keepWords(b, f, off);
	for (g = 0; g < 256; g++) {
		const GLYPH *gl = f->fg[g];
		int go, k;
		if (gl == NULL) {
			*wordAt(b, off + g) = 0u;
			continue;
		}
		go = addWords(b, 5 + 2 * (size_t)gl->nverts);
		*wordAt(b, off + g) = (unsigned int)go;
		*wordAt(b, go) = (unsigned int)gl->nverts;
		*wordAt(b, go + 1) = gl->left;
		*wordAt(b, go + 2) = gl->right;
		*wordAt(b, go + 3) = gl->top;
		*wordAt(b, go + 4) = gl->bottom;
		for (k = 0; k < 2 * gl->nverts; k++)
			*wordAt(b, go + 5 + k) = gvlist(gl)[k];
	}
	return off;
}

static void putFloat(Ox9SceneBuild *b, int off, double v)
{
	const float f = (float)v;
	memcpy(wordAt(b, off), &f, sizeof(f));
}

#define txfndx(m)	((m)->otype == MIX_TEXT ? 2 : 0)
#define txtndx(m)	((m)->otype == MIX_TEXT ? 3 : 1)
#define txsndx(m)	((m)->otype == PAT_BTEXT ? 11 : (m)->otype == PAT_CTEXT ? 15 : 9)

/* The text of pattern or mixture tm, as gettext() in text.c makes it. */
/* A BSDF (ox9_bsdf.c), once per loaded file */
static int addBsdf(Ox9SceneBuild *b, SDData *sd)
{
	size_t n;
	unsigned int *w;
	int off;
	if ((off = findWords(b, sd)) >= 0)
		return off;
	w = ox9BsdfBlock(sd, &n);
	off = addWords(b, n);
	memcpy(wordAt(b, off), w, n * sizeof(unsigned int));
	free(w);
	keepWords(b, sd, off);
	return off;
}

static int addText(Ox9SceneBuild *b, OBJREC *tm)
{
#define  R	(tm->oargs.farg+3)
#define  D	(tm->oargs.farg+6)
	FVECT DxR, right, down;
	double d, scale;
	char linbuf[512], *s, **lines = NULL;
	int nlines = 0, i, j, off, spacing;
	FONT *f;
	int off_font;

	if ((off = findWords(b, tm)) >= 0)
		return off;
	if (tm->oargs.nsargs - txtndx(tm) < 1 || tm->oargs.nfargs < txsndx(tm))
		objerror(tm, USER, "bad # arguments");
	fcross(DxR, D, R);
	fcross(right, DxR, D);
	d = DOT(right, right);
	if (d <= FTINY*FTINY*FTINY*FTINY)
		objerror(tm, USER, "illegal motion vector");
	d = DOT(D, D) / d;
	for (i = 0; i < 3; i++)
		right[i] *= d;
	fcross(down, R, DxR);
	d = DOT(R, R) / DOT(down, down);
	for (i = 0; i < 3; i++)
		down[i] *= d;
	if (tm->oargs.nsargs - txtndx(tm) > 1) {	/* single line */
		s = linbuf;
		for (i = txtndx(tm) + 1; i < tm->oargs.nsargs; i++) {
			strcpy(s, tm->oargs.sarg[i]);
			s += strlen(s);
			*s++ = ' ';
		}
		*--s = '\0';
		lines = (char **)malloc(sizeof(char *));
		if (!lines || !(lines[0] = savqstr(linbuf)))
			error(SYSTEM, "out of memory in ox9 text translation");
		nlines = 1;
	} else {				/* text file */
		FILE *fp;
		if ((s = getpath(tm->oargs.sarg[txtndx(tm)], getrlibpath(), R_OK)) == NULL) {
			sprintf(errmsg, "cannot find text file \"%s\"", tm->oargs.sarg[txtndx(tm)]);
			error(SYSTEM, errmsg);
		}
		if ((fp = fopen(s, "r")) == NULL) {
			sprintf(errmsg, "cannot open text file \"%s\"", s);
			error(SYSTEM, errmsg);
		}
		while (fgets(linbuf, sizeof(linbuf), fp) != NULL) {
			s = linbuf + strlen(linbuf) - 1;
			if (*s == '\n')
				*s = '\0';
			lines = (char **)realloc(lines, sizeof(char *) * (nlines + 1));
			if (!lines || !(lines[nlines] = savqstr(linbuf)))
				error(SYSTEM, "out of memory in ox9 text translation");
			nlines++;
		}
		fclose(fp);
	}
	f = getfont(tm->oargs.sarg[txfndx(tm)]);
	i = txsndx(tm);
	d = i < tm->oargs.nfargs ? tm->oargs.farg[i] : 0.0;
	spacing = (int)(d * 255.0);
	scale = i < tm->oargs.nfargs ? f->mwidth + 255. * fabs(tm->oargs.farg[i]) : 255.;
	off_font = addFont(b, f);

	off = addWords(b, OX9_TEXT_LINES);
	keepWords(b, tm, off);
	for (i = 0; i < 3; i++) {
		putFloat(b, off + i, tm->oargs.farg[i]);
		putFloat(b, off + 3 + i, right[i]);
		putFloat(b, off + 6 + i, down[i]);
	}
	putFloat(b, off + 9, scale);
	for (i = 0; i < 3; i++) {	/* foreground and background values */
		double fv, bv;
		if (tm->otype == PAT_BTEXT)
			fv = tm->oargs.farg[9], bv = tm->oargs.farg[10];
		else if (tm->otype == PAT_CTEXT)
			fv = tm->oargs.farg[9 + i], bv = tm->oargs.farg[12 + i];
		else
			fv = 1.0, bv = 0.0;
		putFloat(b, off + 10 + i, fv);
		putFloat(b, off + 13 + i, bv);
	}
	*wordAt(b, off + OX9_TEXT_NLINES) = (unsigned int)nlines;
	*wordAt(b, off + OX9_TEXT_FONT) = (unsigned int)off_font;
	for (j = 0; j < nlines; j++) {
		const int len = (int)strlen(lines[j]);
		short *spc = (short *)malloc(sizeof(short) * (len + 1));
		int width, lo;
		if (!spc)
			error(SYSTEM, "out of memory in ox9 text translation");
		if (spacing < 0)
			width = squeeztext(spc, lines[j], f, -spacing);
		else if (spacing > 0)
			width = proptext(spc, lines[j], f, spacing, 3);
		else
			width = uniftext(spc, lines[j], f);
		lo = addWords(b, 2 + 2 * (size_t)len);
		*wordAt(b, lo) = (unsigned int)width;
		*wordAt(b, lo + 1) = (unsigned int)len;
		for (i = 0; i < len; i++) {
			*wordAt(b, lo + 2 + i) = (unsigned int)(int)spc[i];
			*wordAt(b, lo + 2 + len + i) = (unsigned int)(lines[j][i] & 0xff);
		}
		free(spc);
		freeqstr(lines[j]);
	}
	free(lines);
	return off;
#undef  R
#undef  D
}

/* Where the values of pattern, texture or mixture p come from (see
 * Ox9Mod). Returns 0, or -1 after counting p as unhandled. */
static int getSource(Ox9SceneBuild *b, OBJREC *p, int *src, int *func, int *func2, int *data)
{
	const OBJECT on = objndx(p);
	Ox9SrcKey k;
	size_t i;
	for (i = 0; i < b->srcs.count; i++) {
		const Ox9SrcKey *c = (const Ox9SrcKey *)b->srcs.data + i;
		if (c->on == on) {
			*src = c->src, *func = c->func, *func2 = c->func2, *data = c->data;
			return c->src < 0 ? -1 : 0;
		}
	}
	k.on = on;
	k.src = OX9_SRC_FUNC;
	k.func = k.func2 = k.data = -1;
	switch (p->otype) {
	case PAT_BFUNC:
	case PAT_CFUNC:
	case TEX_FUNC:
	case MIX_FUNC:
		if ((k.func = getFunction(b, p)) < 0)
			k.src = -1;
		break;
	case PAT_BDATA:		/* p_bdata() */
	case PAT_CDATA:		/* p_cdata() */
	case TEX_DATA:		/* t_data() */
	case MIX_DATA: {	/* mx_data() */
		const int nc = p->otype == PAT_BDATA || p->otype == MIX_DATA ? 1 : 3;
		const int fi = p->otype == PAT_BDATA ? 2 : p->otype == MIX_DATA ? 4 : 6;
		const int di = p->otype == PAT_BDATA ? 1 : 3;
		DATARRAY *dp;
		MFUNC *mf;
		if (p->oargs.nsargs < (p->otype == PAT_BDATA ? 4 : p->otype == MIX_DATA ? 6 : 8))
			objerror(p, USER, "bad # arguments");
		dp = getdata(p->oargs.sarg[di]);
		mf = getfunc(p, fi, ((1u << dp->nd) - 1) << (fi + 1), p->otype == TEX_DATA);
		k.src = OX9_SRC_DATA;
		k.func = calcFunction(b, p, mf, dp->nd, 0, NULL, 0, 0, p->otype == TEX_DATA);
		k.func2 = calcFunction(b, p, mf, 0, 0, p->oargs.sarg + (p->otype == MIX_DATA ? 2 : 0), nc,
			p->otype == PAT_CDATA ? -1 : nc, 0);
		k.data = addData(b, dp);
		for (i = 1; i < (size_t)nc; i++) {
			DATARRAY *d2 = getdata(p->oargs.sarg[di + i]);
			if (d2->nd != dp->nd)
				objerror(p, USER, "dimension error");
			addData(b, d2);
		}
		if ((k.func < 0) | (k.func2 < 0))
			k.src = -1;
		break;
	}
	case PAT_CPICT:		/* p_pdata() */
	case MIX_PICT: {	/* mx_pdata() */
		DATARRAY *pp;
		MFUNC *mf;
		if (p->oargs.nsargs < 7)
			objerror(p, USER, "bad # arguments");
		mf = getfunc(p, 4, 0x3 << 5, 0);
		pp = getpict(p->oargs.sarg[3]);
		k.src = OX9_SRC_PICT;
		k.func = calcFunction(b, p, mf, 2, 0, NULL, 0, 0, 0);
		if (p->otype == PAT_CPICT)
			k.func2 = calcFunction(b, p, mf, 0, 0, p->oargs.sarg, 3, -1, 0);
		else
			k.func2 = calcFunction(b, p, mf, 0, 0, p->oargs.sarg + 2, 1, 3, 0);
		k.data = addData(b, pp);
		addData(b, pp + 1);
		addData(b, pp + 2);
		if ((k.func < 0) | (k.func2 < 0))
			k.src = -1;
		break;
	}
	case PAT_BTEXT:
	case PAT_CTEXT:
	case MIX_TEXT:
		k.src = OX9_SRC_TEXT;
		k.data = addText(b, p);
		break;
	default:
		k.src = -1;
		break;
	}
	if (k.src < 0)
		unhandled(b, p);
	*(Ox9SrcKey *)arrayAdd(&b->srcs) = k;
	*src = k.src, *func = k.func, *func2 = k.func2, *data = k.data;
	return k.src < 0 ? -1 : 0;
}

/* ---- Modifier chains (rayshade(), raytexture(), raymixture()) ---- */

static int getMaterial(Ox9SceneBuild *b, OBJREC *m);
static int getShader(Ox9SceneBuild *b, OBJECT mod);
static unsigned int clipBit(Ox9SceneBuild *b, OBJECT mod);

/* The modifier that shades at mod, and in *below the modifier after it.
 * An alias without a string argument just passes on to its modifier; one
 * with an argument shades as its target with the alias's own modifier
 * (m_alias()). */
static OBJECT resolveMod(OBJECT mod, OBJECT *below)
{
	OBJREC *p;
	OBJECT a;
	int guard = 0;
	while (mod != OVOID && (p = objptr(mod))->otype == MOD_ALIAS && !p->oargs.nsargs && guard++ < 64)
		mod = p->omod;
	if (mod == OVOID) {
		*below = OVOID;
		return OVOID;
	}
	p = objptr(mod);
	*below = p->omod;
	if (p->otype != MOD_ALIAS)
		return mod;
	a = mod;
	do {			/* follow the entire alias trail */
		OBJREC *ap = objptr(a);
		a = ap->oargs.nsargs ? lastmod(a, ap->oargs.sarg[0]) : ap->omod;
		if (a < 0)
			objerror(ap, USER, "bad reference");
	} while (objptr(a)->otype == MOD_ALIAS && guard++ < 64);
	return a;
}

/* Foreground (0) or background (1) of mixture p. */
static OBJECT mixSide(OBJREC *p, int i)
{
	OBJECT mod;
	if (p->oargs.nsargs < 4)
		objerror(p, USER, "bad # arguments");
	if (!strcmp(p->oargs.sarg[i], VOIDID))
		return OVOID;
	if ((mod = lastmod(objndx(p), p->oargs.sarg[i])) == OVOID) {
		sprintf(errmsg, "undefined modifier \"%s\"", p->oargs.sarg[i]);
		objerror(p, USER, errmsg);
	}
	return mod;
}

static int chainHasMaterial(OBJECT mod, int depth);

/* Does mixture p shade (raymixture() returns 1)? */
static int mixHasMaterial(OBJREC *p, int depth)
{
	return depth < 16 && (chainHasMaterial(mixSide(p, 0), depth + 1) || chainHasMaterial(mixSide(p, 1), depth + 1));
}

/* Does rayshade() from mod reach a material? */
static int chainHasMaterial(OBJECT mod, int depth)
{
	OBJECT m, below;
	int guard;
	for (guard = 0, m = resolveMod(mod, &below); m != OVOID && guard < 256; guard++, m = resolveMod(below, &below)) {
		OBJREC *p = objptr(m);
		if (ismaterial(p->otype) || (ismixture(p->otype) && mixHasMaterial(p, depth)))
			return 1;
	}
	return 0;
}

static int addMod(Ox9SceneBuild *b, int kind, int src, int func, int func2, int data)
{
	Ox9Mod *x = (Ox9Mod *)arrayAdd(&b->mods);
	memset(x, 0, sizeof(*x));
	x->kind = kind;
	x->src = src;
	x->func = func;
	x->func2 = func2;
	x->data = data;
	x->next = x->fore = x->back = -1;
	return (int)b->mods.count - 1;
}

#define OX9_MAXMODS	64

/* The patterns, textures and pattern mixtures from mod down to the first
 * material or mixture of materials, which *stop gets (OVOID at the end of
 * the chain) and *below the modifier after it, as a list followed by tail. */
static int buildMods(Ox9SceneBuild *b, OBJECT mod, int allowmix, OBJECT *stop, OBJECT *below, int tail)
{
	int nodes[OX9_MAXMODS], n = 0, i, f, f2, dt, src, guard;
	OBJECT next;
	for (guard = 0, mod = resolveMod(mod, &next); mod != OVOID && guard < 256; guard++, mod = resolveMod(next, &next)) {
		OBJREC *p = objptr(mod);
		if (ismaterial(p->otype) || (ismixture(p->otype) && mixHasMaterial(p, 0)))
			break;
		switch (p->otype) {
		case PAT_BFUNC:
		case PAT_CFUNC:
		case TEX_FUNC:
		case PAT_BDATA:
		case PAT_CDATA:
		case PAT_CPICT:
		case TEX_DATA:
		case PAT_BTEXT:
		case PAT_CTEXT:
			if (getSource(b, p, &src, &f, &f2, &dt) == 0 && n < OX9_MAXMODS)
				nodes[n++] = addMod(b, p->otype == PAT_BFUNC || p->otype == PAT_BDATA ? OX9_MOD_BRIGHT :
					p->otype == TEX_FUNC || p->otype == TEX_DATA ? OX9_MOD_TEXTURE : OX9_MOD_COLOR,
					src, f, f2, dt);
			break;
		case MIX_FUNC:		/* a mixture of patterns */
		case MIX_DATA:
		case MIX_PICT:
		case MIX_TEXT:
			if (allowmix && getSource(b, p, &src, &f, &f2, &dt) == 0 && n < OX9_MAXMODS) {
				OBJECT end, after;
				const int k = addMod(b, OX9_MOD_MIX, src, f, f2, dt);
				const int fore = buildMods(b, mixSide(p, 0), 0, &end, &after, -1);
				const int back = buildMods(b, mixSide(p, 1), 0, &end, &after, -1);
				((Ox9Mod *)b->mods.data)[k].fore = fore;
				((Ox9Mod *)b->mods.data)[k].back = back;
				nodes[n++] = k;
			} else if (!allowmix)
				unhandled(b, p);	/* mixtures in mixtures */
			break;
		default:
			unhandled(b, p);
			break;
		}
	}
	*stop = mod;
	*below = mod != OVOID ? next : OVOID;
	for (i = 0; i < n; i++)
		((Ox9Mod *)b->mods.data)[nodes[i]].next = i + 1 < n ? nodes[i + 1] : tail;
	return n ? nodes[0] : tail;
}

/* ---- Materials ---- */

/* Alternate material named by a mirror or illum string argument. */
static int getAlternate(Ox9SceneBuild *b, OBJREC *m)
{
	if (!m->oargs.nsargs)
		return -1;
	if (!strcmp(m->oargs.sarg[0], VOIDID))
		return -2;
	return getShader(b, lastmod(objndx(m), m->oargs.sarg[0]));
}

/* srcmatch() in m_mist.c: does id name source sp (relays as a>b)? */
static int mistSourceMatch(const SRCREC *sp, const char *id)
{
	const char *cp;
	while ((cp = strchr(id, '>')) != NULL) {
		if (!(sp->sflags & SVIRTUAL) || sp->so == NULL)
			return 0;
		if (strncmp(id, sp->so->oname, cp - id) || sp->so->oname[cp - id])
			return 0;
		id = cp + 1;
		sp = source + sp->sa.sv.sn;
	}
	if (sp->sflags & SVIRTUAL || sp->so == NULL)
		return 0;
	return !strcmp(id, sp->so->oname);
}

/* m_mist()'s source list: a bit for the mist, set in the sources it names. */
static unsigned int mistBit(Ox9SceneBuild *b, OBJREC *m)
{
	unsigned int bit = 0u;
	int i, j;
	for (j = 0; j < m->oargs.nsargs; j++) {
		i = nsources;		/* look up each source id */
		while (i--)
			if (mistSourceMatch(source + i, m->oargs.sarg[j]))
				break;
		if (i < 0) {
			sprintf(errmsg, "unknown source \"%s\"", m->oargs.sarg[j]);
			objerror(m, WARNING, errmsg);
			continue;
		}
		if (!bit) {
			if (b->nmist == 32) {
				objerror(m, WARNING, "more than 32 mists with source lists on the GPU; "
					"no source scattering in this one");
				return 0u;
			}
			bit = 1u << b->nmist++;
		}
		if (b->srcmist[i] & bit) {
			sprintf(errmsg, "duplicate source \"%s\"", m->oargs.sarg[j]);
			objerror(m, WARNING, errmsg);
		}
		b->srcmist[i] |= bit;
	}
	return bit;
}

static int getMaterial(Ox9SceneBuild *b, OBJREC *m)
{
	const OBJECT on = objndx(m);
	Ox9Material x;
	OBJECT stop, below;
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
	x.func = x.func2 = x.func3 = -1;
	x.data = -1;
	x.alt = x.alt2 = -1;
	x.mods = -1;
	if (istransp(m->otype) || isBSDFproxy(m))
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
	case MAT_PFUNC:		/* m_brdf2(): func is the BRDF called by dirbrdf() */
	case MAT_MFUNC:
	case MAT_TFUNC:
		if ((m->oargs.nsargs < 2) | (nf < (m->otype == MAT_TFUNC ? 6 : 4)))
			objerror(m, USER, "bad # arguments");
		x.func = calcFunction(b, m, getfunc(m, 1, 0, 0), 0, 1, m->oargs.sarg, 1, 4, 0);
		if (x.func < 0)
			x.flags |= OX9_MF_UNHANDLED;
		break;
	case MAT_PDATA:		/* m_brdf2() with data: func the coordinates, func2 the BRDF of the value */
	case MAT_MDATA:
	case MAT_TDATA:
		if ((m->oargs.nsargs < 4) | (nf < (m->otype == MAT_TDATA ? 6 : 4)))
			objerror(m, USER, "bad # arguments");
		{
			DATARRAY *dp = getdata(m->oargs.sarg[1]);
			MFUNC *mf = getfunc(m, 2, 0, 0);
			if (m->oargs.nsargs < 3 + dp->nd)
				objerror(m, USER, "bad # arguments");
			x.data = addData(b, dp);
			x.func = calcFunction(b, m, mf, 0, 1, m->oargs.sarg + 3, dp->nd, 4, 0);
			x.func2 = calcFunction(b, m, mf, 0, 1, m->oargs.sarg, 1, 5, 0);
		}
		if ((x.func < 0) | (x.func2 < 0))
			x.flags |= OX9_MF_UNHANDLED;
		break;
	case MAT_BRTDF:		/* m_brdf(): func reflection, func2 transmission, func3 the BRTD */
		if ((m->oargs.nsargs < 10) | (nf < 9))
			objerror(m, USER, "bad # arguments");
		{
			MFUNC *mf = getfunc(m, 9, 0x3f, 0);
			MFUNC trans = *mf;
			trans.ep[0] = mf->ep[3];
			trans.ep[1] = mf->ep[4];
			trans.ep[2] = mf->ep[5];
			x.func = calcFunction(b, m, mf, 3, 1, NULL, 0, 0, 0);
			x.func2 = calcFunction(b, m, &trans, 3, 1, NULL, 0, 0, 0);
			x.func3 = calcFunction(b, m, mf, 0, 1, m->oargs.sarg + 6, 3, 4, 0);
			if (strcmp(m->oargs.sarg[6], "0"))
				x.flags |= OX9_MF_BRTDIR;	/* direct() even without diffuse */
		}
		if ((x.func < 0) | (x.func2 < 0) | (x.func3 < 0))
			x.flags |= OX9_MF_UNHANDLED;
		break;
	case MAT_DIELECTRIC:
		if (nf != 5)
			objerror(m, USER, "bad arguments");
		break;
	case MAT_INTERFACE:
		if (nf != 8)
			objerror(m, USER, "bad arguments");
		break;
	case MAT_MIST:		/* m_mist(): func2 its bit for source lists, func3 the number of reals */
		if (nf > 7)
			objerror(m, USER, "bad arguments");
		x.func2 = (int)mistBit(b, m);
		x.func3 = nf;
		break;
	case MAT_CLIP:		/* m_clip(): the bits of the modifiers it clips */
		{
			OBJECT mod;
			x.func2 = 0;
			for (i = 0; i < m->oargs.nsargs; i++)
				if (strcmp(m->oargs.sarg[i], VOIDID) && (mod = lastmod(on, m->oargs.sarg[i])) != OVOID)
					x.func2 |= (int)clipBit(b, mod);
		}
		nf = 0;
		break;
	case MAT_BSDF:		/* m_bsdf(): func the thickness (BSDF only) and up vector, data the BSDF */
	case MAT_ABSDF:
		{
			const int hasthick = (m->otype == MAT_BSDF);
			if ((m->oargs.nsargs < hasthick + 5) | (nf > 9) | (nf % 3))
				objerror(m, USER, "bad # arguments");
			x.func = calcFunction(b, m, hasthick ? getfunc(m, 5, 0x1d, 1) : getfunc(m, 4, 0xe, 1),
				3 + hasthick, 0, NULL, 0, 0, 1);
			x.data = addBsdf(b, loadBSDF(m->oargs.sarg[hasthick]));
		}
		if (x.func < 0)
			x.flags |= OX9_MF_UNHANDLED;
		break;
	case MAT_DIRECT1:	/* m_direct(): func gives coefficient and direction per projection */
	case MAT_DIRECT2:
		{
			const int np = m->otype == MAT_DIRECT1 ? 1 : 2;
			x.func = calcFunction(b, m, np == 1 ? getfunc(m, 4, 0xf, 1) : getfunc(m, 8, 0xff, 1),
				4 * np, 2, NULL, 0, 0, 1);
		}
		if (x.func < 0)
			x.flags |= OX9_MF_UNHANDLED;
		nf = 0;
		break;
	case MAT_ASHIKHMIN:	/* m_ashikhmin(): func is the orientation vector */
		if (nf != 8)
			objerror(m, USER, "bad number of real arguments");
		x.func = calcFunction(b, m, getfunc(m, 3, 0x7, 1), 3, 0, NULL, 0, 0, 1);
		if (x.func < 0)
			x.flags |= OX9_MF_UNHANDLED;
		break;
	case MAT_PLASTIC2:	/* m_aniso(): func is the orientation vector */
	case MAT_METAL2:
	case MAT_TRANS2:
		if (nf != (m->otype == MAT_TRANS2 ? 8 : 6))
			objerror(m, USER, "bad number of real arguments");
		if ((m->oargs.farg[4] <= FTINY) | (m->oargs.farg[5] <= FTINY))
			objerror(m, USER, "roughness too small");
		if (m->oargs.nsargs < 4)
			objerror(m, USER, "bad # arguments");
		x.func = calcFunction(b, m, getfunc(m, 3, 0x7, 1), 3, 0, NULL, 0, 0, 1);
		if (x.func < 0)
			x.flags |= OX9_MF_UNHANDLED;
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

	/* Patterns and textures below the material (raytexture()); a material
	 * there is the CPU's "conflicting material" error, ignored here. */
	x.mods = buildMods(b, m->omod, 1, &stop, &below, -1);
	((Ox9Material *)b->materials.data)[index] = x;
	return index;
}

/* What rayshade() does from modifier mod: the patterns and textures down to
 * the material, then the material (with its own patterns, or those of the
 * alias that named it), or a mixture of materials. -1 when no material is
 * reached (the ray passes through). */
static int getShader(Ox9SceneBuild *b, OBJECT mod)
{
	OBJECT stop, below, end, after;
	OBJREC *sp;
	Ox9Material x;
	int index, prefix;

	if (mod == OVOID)
		return -1;
	if (b->mat_of[mod] != -3)
		return b->mat_of[mod];
	if (ismaterial(objptr(mod)->otype))
		return getMaterial(b, objptr(mod));	/* which caches mat_of[mod] */
	b->mat_of[mod] = -1;		/* while it is being made */
	prefix = buildMods(b, mod, 1, &stop, &below, -1);
	if (stop == OVOID)
		return -1;
	sp = objptr(stop);
	memset(&x, 0, sizeof(x));
	if (ismixture(sp->otype)) {	/* mx_func(), mx_data(), mx_pdata(), do_text() with materials */
		int src, f, f2, dt;
		const int ok = getSource(b, sp, &src, &f, &f2, &dt);
		index = (int)b->materials.count;
		arrayAdd(&b->materials);
		b->mat_of[mod] = index;
		x.type = OX9_MAT_MIX;
		x.src = src;
		x.func = f;
		x.func2 = f2;
		x.data = dt;
		if (ok < 0)
			x.flags |= OX9_MF_UNHANDLED;
		x.alt = getShader(b, mixSide(sp, 0));
		x.alt2 = getShader(b, mixSide(sp, 1));
		x.mods = prefix;
	} else {
		const int base = getMaterial(b, sp);
		if (prefix < 0 && below == sp->omod) {	/* the material itself */
			b->mat_of[mod] = base;
			return base;
		}
		x = ((Ox9Material *)b->materials.data)[base];
		if (below != sp->omod)		/* an alias's modifier replaces the material's */
			x.mods = buildMods(b, below, 1, &end, &after, -1);
		if (prefix >= 0) {		/* the prefix list goes first: append */
			int k = prefix;
			while (((Ox9Mod *)b->mods.data)[k].next >= 0)
				k = ((Ox9Mod *)b->mods.data)[k].next;
			((Ox9Mod *)b->mods.data)[k].next = x.mods;
			x.mods = prefix;
		}
		index = (int)b->materials.count;
		arrayAdd(&b->materials);
		b->mat_of[mod] = index;
	}
	((Ox9Material *)b->materials.data)[index] = x;
	return index;
}

extern OBJECT ambset[];		/* ambient.c: -ae/-ai modifiers */

int (*ox9TrackedModifier)(int mod) = NULL;

/* ---- Geometry ---- */

/* An object of type otype with modifier omod; on is its Radiance object, or
 * OVOID for a mesh pseudo object. */
/* The bit of modifier mod in the ray clip sets (r->clipset), 0 if no
 * antimatter clips it. */
static unsigned int clipBit(Ox9SceneBuild *b, OBJECT mod)
{
	int i;
	for (i = 0; i < b->nclip; i++)
		if (b->clipmods[i] == mod)
			return 1u << i;
	return 0u;
}

/* m_clip() initialization for every antimatter: the modifiers it names. */
static void findClipped(Ox9SceneBuild *b)
{
	OBJECT on, mod;
	int i, j;
	for (on = 0; on < nobjects; on++) {
		OBJREC *m = objptr(on);
		if (m->otype != MAT_CLIP)
			continue;
		if (m->oargs.nsargs < 1 || m->oargs.nsargs > MAXSET)
			objerror(m, USER, "bad # arguments");
		for (i = 0; i < m->oargs.nsargs; i++) {
			if (!strcmp(m->oargs.sarg[i], VOIDID) || (mod = lastmod(on, m->oargs.sarg[i])) == OVOID)
				continue;	/* m_clip() warns about unknown ones */
			for (j = 0; j < b->nclip && b->clipmods[j] != mod; j++)
				;
			if (j < b->nclip)
				continue;
			if (b->nclip == 32) {
				objerror(m, WARNING, "more than 32 modifiers clipped by antimatter: not clipped on the GPU");
				continue;
			}
			b->clipmods[b->nclip++] = mod;
		}
	}
}

static int addObjectRec(Ox9SceneBuild *b, int otype, OBJECT omod, int material, OBJECT on)
{
	Ox9Object *x = (Ox9Object *)arrayAdd(&b->objects);
	memset(x, 0, sizeof(*x));
	x->otype = otype;
	x->material = material;
	x->func = -1;
	if (ambincl != -1 && ambincl != inset(ambset, omod))
		x->flags |= OX9_OF_AMBEXCL;
	x->cmod = ox9TrackedModifier && omod != OVOID ? ox9TrackedModifier(omod) : -1;
	x->clip = clipBit(b, omod);
	*(OBJREC **)arrayAdd(&b->hit_ro) = on != OVOID ? objptr(on) : NULL;
	if (on != OVOID)
		b->obj_of[on] = (int)b->objects.count - 1;
	return (int)b->objects.count - 1;
}

static int addObject(Ox9SceneBuild *b, OBJREC *o, int material)
{
	return addObjectRec(b, o->otype, o->omod, material, objndx(o));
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
			memset(arrayAdd(&b->vattr), 0, sizeof(Ox9VertAttr));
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

/* ---- Geometry sets and placements ---- */

static void xfIdentity(FULLXF *x)
{
	setident4(x->f.xfm);
	setident4(x->b.xfm);
	x->f.sca = x->b.sca = 1.0;
}

/* out = inner seen through outer (o_instance(): f = inner.f outer.f, b = outer.b inner.b) */
static void xfCompose(FULLXF *out, const FULLXF *inner, const FULLXF *outer)
{
	FULLXF t;
	multmat4(t.f.xfm, (double (*)[4])inner->f.xfm, (double (*)[4])outer->f.xfm);
	t.f.sca = inner->f.sca * outer->f.sca;
	multmat4(t.b.xfm, (double (*)[4])outer->b.xfm, (double (*)[4])inner->b.xfm);
	t.b.sca = outer->b.sca * inner->b.sca;
	*out = t;
}

static int findSet(Ox9SceneBuild *b, const void *key)
{
	size_t i;
	for (i = 0; i < b->sets.count; i++)
		if (((Ox9GeomSet *)b->sets.data)[i].key == key)
			return (int)i;
	return -1;
}

static int beginSet(Ox9SceneBuild *b, const void *key)
{
	Ox9GeomSet *s = (Ox9GeomSet *)arrayAdd(&b->sets);
	memset(s, 0, sizeof(*s));
	s->key = key;
	s->tri_first = b->tri_obj.count;
	s->cus_first = b->custom_obj.count;
	return (int)b->sets.count - 1;
}

static void endSet(Ox9SceneBuild *b, int set)
{
	Ox9GeomSet *s = (Ox9GeomSet *)b->sets.data + set;
	s->tri_count = b->tri_obj.count - s->tri_first;
	s->cus_count = b->custom_obj.count - s->cus_first;
}

/* The surfaces among objects first .. first+count-1 (instances and meshes
 * are placed separately). */
static int rangeSet(Ox9SceneBuild *b, const void *key, OBJECT first, OBJECT count)
{
	const int set = beginSet(b, key);
	OBJECT on;
	for (on = first; on < first + count; on++) {
		OBJREC *o = objptr(on);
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
		case OBJ_SOURCE:	/* in the source table */
		case OBJ_INSTANCE:	/* placed */
		case OBJ_MESH:
			continue;
		default:
			unhandled(b, o);
			continue;
		}
		material = getShader(b, o->omod);	/* rayshade() from the object's modifier */
		if (o->otype == OBJ_FACE)
			addFace(b, o, material);
		else if (o->otype == OBJ_SPHERE || o->otype == OBJ_BUBBLE)
			addSphere(b, o, material);
		else
			addCone(b, o, material);
	}
	endSet(b, set);
	return set;
}

/* The triangles of a mesh file. Each triangle material (or none) gets an
 * object, like getmeshpseudo(). */
static int meshSet(Ox9SceneBuild *b, MESH *msh)
{
	int set = findSet(b, msh);
	int *vmap, *pseudo, i;
	OBJECT ti = OVOID;
	if (set >= 0)
		return set;
	set = beginSet(b, msh);
	b->has_mesh = 1;
	vmap = (int *)malloc(sizeof(int) * (size_t)(msh->npatches > 0 ? msh->npatches : 1) * 256u);
	pseudo = (int *)malloc(sizeof(int) * (size_t)(msh->nmats + 1));
	if (!vmap || !pseudo)
		error(SYSTEM, "out of memory in ox9 mesh translation");
	for (i = 0; i < msh->npatches * 256; i++)
		vmap[i] = -1;
	for (i = 0; i <= msh->nmats; i++)
		pseudo[i] = -1;
	while (nextmeshtri(&ti, msh)) {
		int32 tvid[3];
		OBJECT mo;
		unsigned int *t;
		int k, slot;
		if (!getmeshtrivid(tvid, &mo, msh, ti))
			continue;
		for (k = 0; k < 3; k++)
			if (vmap[tvid[k]] < 0) {
				MESHVERT mv;
				Ox9VertAttr *a;
				if (!(getmeshvert(&mv, msh, tvid[k], MT_ALL) & MT_V))
					error(INTERNAL, "missing mesh vertex in ox9 mesh translation");
				vmap[tvid[k]] = (int)b->vertices.count;
				*(float3 *)arrayAdd(&b->vertices) = make_float3_host(mv.v);
				a = (Ox9VertAttr *)arrayAdd(&b->vattr);
				memset(a, 0, sizeof(*a));
				a->fl = mv.fl;
				if (mv.fl & MT_N)
					a->n = make_float3_host(mv.n);
				if (mv.fl & MT_UV) {
					a->u = (float)mv.uv[0];
					a->v = (float)mv.uv[1];
				}
			}
		slot = mo == OVOID ? msh->nmats : mo - msh->mat0;
		if (pseudo[slot] < 0) {
			if (mo == OVOID)	/* the mesh object itself, without a modifier: nothing to shade */
				pseudo[slot] = addObjectRec(b, OBJ_MESH, OVOID, -1, OVOID);
			else
			{
				pseudo[slot] = addObjectRec(b, OBJ_FACE, mo, getShader(b, mo), OVOID);
				((OBJREC **)b->hit_ro.data)[pseudo[slot]] = getmeshpseudo(msh, mo);	/* "M-Tri" */
			}
			((Ox9Object *)b->objects.data)[pseudo[slot]].flags |= OX9_OF_MESH;
		}
		t = (unsigned int *)arrayAdd(&b->indices);
		for (k = 0; k < 3; k++)
			t[k] = (unsigned int)vmap[tvid[k]];
		*(int *)arrayAdd(&b->tri_obj) = pseudo[slot];
	}
	free(vmap);
	free(pseudo);
	endSet(b, set);
	return set;
}

static void addPlacement(Ox9SceneBuild *b, int set, const FULLXF *world, int identity, int ovr, const FULLXF *rox)
{
	Ox9Placement *p = (Ox9Placement *)arrayAdd(&b->places);
	Ox9Instance *x = (Ox9Instance *)arrayAdd(&b->instances);
	int i, j;
	p->set = set;
	p->xf = *world;
	p->identity = identity;
	memset(x, 0, sizeof(*x));
	x->obj = ovr;
	x->has_xf = rox != NULL;
	x->placed = !identity;
	x->bsca = x->fsca = 1.0f;
	if (rox) {
		for (i = 0; i < 4; i++)
			for (j = 0; j < 3; j++) {
				x->bxf[3 * i + j] = (float)rox->b.xfm[i][j];
				x->fxf[3 * i + j] = (float)rox->f.xfm[i][j];
			}
		x->bsca = (float)rox->b.sca;
		x->fsca = (float)rox->f.sca;
	}
}

static void placeRange(Ox9SceneBuild *b, const void *key, OBJECT first, OBJECT count,
	const FULLXF *world, int identity, int ovr, const FULLXF *rox, int depth);

/* Place an octree instance or a mesh seen through world (its parent's local
 * to world transform). ovr is the object an outer instance shades with (-1
 * for none) and rox the transform functions see (NULL for world). */
static void placeObject(Ox9SceneBuild *b, OBJREC *o, const FULLXF *above, int ovr, const FULLXF *rox, int depth)
{
	FULLXF world;
	if (depth >= OX9_MAXNEST) {
		objerror(o, WARNING, "instances nested too deeply for the GPU");
		return;
	}
	if (o->otype == OBJ_INSTANCE)
		xfCompose(&world, &getinstance(o, IO_SCENE)->x, above);
	else
		xfCompose(&world, &getmeshinst(o, IO_SCENE | IO_BOUNDS)->x, above);
	if (ovr < 0 && o->omod != OVOID) {
		/* r->ro = o, r->rox = NULL at this level: everything below is shaded
		 * with this object's modifier, in the coordinates above it */
		const OBJECT on = objndx(o);
		if (b->obj_of[on] < 0)
			addObjectRec(b, o->otype, o->omod, getShader(b, o->omod), on);
		ovr = b->obj_of[on];
	} else if (ovr < 0)
		rox = &world;		/* functions see this level's coordinates */
	if (o->otype == OBJ_INSTANCE) {
		INSTANCE *ins = getinstance(o, IO_SCENE);
		placeRange(b, ins->obj, ins->obj->firstobj, ins->obj->nobjs, &world, 0, ovr, rox, depth + 1);
	} else
		addPlacement(b, meshSet(b, getmeshinst(o, IO_SCENE | IO_BOUNDS)->msh), &world, 0, ovr, rox);
}

static void placeRange(Ox9SceneBuild *b, const void *key, OBJECT first, OBJECT count,
	const FULLXF *world, int identity, int ovr, const FULLXF *rox, int depth)
{
	int set = findSet(b, key);
	OBJECT on;
	if (set < 0)
		set = rangeSet(b, key, first, count);
	addPlacement(b, set, world, identity, ovr, rox);
	for (on = first; on < first + count; on++) {
		OBJREC *o = objptr(on);
		if (o->otype == OBJ_INSTANCE || o->otype == OBJ_MESH)
			placeObject(b, o, world, ovr, rox, depth);
	}
}

/* Load every octree instance and mesh (recursively) before translating, so
 * that the object list does not grow during translation. */
static void loadInstances(OBJECT first, OBJECT count, int depth)
{
	OBJECT on;
	if (depth >= OX9_MAXNEST)
		return;
	for (on = first; on < first + count; on++) {
		OBJREC *o = objptr(on);
		if (o->otype == OBJ_INSTANCE) {
			INSTANCE *ins = getinstance(o, IO_SCENE);
			loadInstances(ins->obj->firstobj, ins->obj->nobjs, depth + 1);
		} else if (o->otype == OBJ_MESH)
			getmeshinst(o, IO_SCENE | IO_BOUNDS);
	}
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
		x.material = getShader(b, s->so->omod);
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
		x.mist = b->srcmist[sn];
		x.pn = (s->sflags & SVIRTUAL) ? s->sa.sv.pn : 0;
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

/* ---- Photon maps ---- */

/* Copy the kd-tree of photon map pm (as loaded, in heap order) to the GPU. */
static void uploadPhotonMap(Ox9Buffer *buf, Ox9PhotonMap *x, const PhotonMap *pm, int type)
{
	Ox9Photon *h;
	unsigned long i, n;

	memset(x, 0, sizeof(*x));
	if (!pm || !(n = pm->numPhotons))
		return;
	h = (Ox9Photon *)malloc(n * sizeof(Ox9Photon));
	if (!h)
		error(SYSTEM, "out of memory for photon map on the GPU");
	for (i = 0; i < n; i++) {
		const Photon *p = (const Photon *)pm->store.nodes + i;
		COLOR c;
		getPhotonFlux(p, c);
		h[i].pos.x = p->pos[0];
		h[i].pos.y = p->pos[1];
		h[i].pos.z = p->pos[2];
		h[i].flux.x = colval(c, RED);
		h[i].flux.y = colval(c, GRN);
		h[i].flux.z = colval(c, BLU);
		h[i].bits = (unsigned int)(unsigned char)p->norm[0] | (unsigned int)(unsigned char)p->norm[1] << 8 |
			(unsigned int)(unsigned char)p->norm[2] << 16 | (unsigned int)(p->discr & 3) << 24 |
			(unsigned int)(p->caustic & 1) << 26;
	}
	ox9BufferCreate(buf, sizeof(Ox9Photon), n);
	ox9BufferUpload(buf, h);
	free(h);
	x->photons = (const Ox9Photon *)buf->ptr;
	x->count = (unsigned int)n;
	x->type = type;
	if (type == OX9_PMAP_DENSITY) {	/* findPhotons()'s first search radius */
		const unsigned int len = pm->maxGather + 1;
		x->qlen = len > OX9_PMAP_QMAX ? OX9_PMAP_QMAX : (int)len;
		if (len > OX9_PMAP_QMAX) {
			sprintf(errmsg, "photon map bandwidth reduced to %d on the GPU", OX9_PMAP_QMAX - 1);
			error(WARNING, errmsg);
		}
		if (pm->minGather != pm->maxGather)
			error(WARNING, "no photon map bias compensation on the GPU; "
				"using the larger bandwidth");
		x->maxdist2 = maxDistFix > 0 ? (float)(maxDistFix * maxDistFix) :
			(float)(100.0 * len * pm->CoGdist / pm->numPhotons);	/* PMAP_MAXDIST_COEFF */
	}
}

/* ambPmap() uses the precomputed or else the global map, ambPmapCaustic()
 * the caustic one; the other kinds are not handled. */
static void uploadPhotonMaps(Ox9Scene *scene)
{
	const PhotonMap *amb = preCompPmap ? preCompPmap : globalPmap;
	if (contribPmap || volumePmap || directPmap)
		error(WARNING, "the OptiX 9 backend does not use contribution, volume or "
			"direct photon maps; use -g- for them");
	if (contribPmap) {		/* it would take precedence over the others */
		memset(scene->pmaps, 0, sizeof(scene->pmaps));
		scene->pmap_on = scene->pmap_srcskip = 0;
		return;
	}
	uploadPhotonMap(&scene->pmap_photons[0], &scene->pmaps[0], amb,
		amb == preCompPmap ? OX9_PMAP_PRECOMP : OX9_PMAP_DENSITY);
	uploadPhotonMap(&scene->pmap_photons[1], &scene->pmaps[1], causticPmap, OX9_PMAP_DENSITY);
	scene->pmap_on = photonMapping;
	scene->pmap_srcskip = (globalPmap && ambounce < 0) || causticPmap;
}

void ox9SceneBuild(Ox9Context *ctx, Ox9Scene *scene)
{
	Ox9SceneBuild b;
	Ox9Material lamb;
	OptixInstance *instances;
	unsigned int instance_count = 0u, geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	FULLXF ident;
	OBJECT on;
	size_t k;
	int i;
	const clock_t start = clock();

	memset(scene, 0, sizeof(*scene));
	memset(&b, 0, sizeof(b));
	arrayInit(&b.vertices, sizeof(float3));
	arrayInit(&b.vattr, sizeof(Ox9VertAttr));
	arrayInit(&b.indices, 3 * sizeof(unsigned int));
	arrayInit(&b.tri_obj, sizeof(int));
	arrayInit(&b.aabbs, sizeof(OptixAabb));
	arrayInit(&b.custom_obj, sizeof(int));
	arrayInit(&b.objects, sizeof(Ox9Object));
	arrayInit(&b.hit_ro, sizeof(OBJREC *));
	arrayInit(&b.data, sizeof(Ox9Data));
	arrayInit(&b.words, sizeof(unsigned int));
	arrayInit(&b.wkeys, sizeof(Ox9WordsKey));
	arrayInit(&b.srcs, sizeof(Ox9SrcKey));
	arrayInit(&b.materials, sizeof(Ox9Material));
	arrayInit(&b.functions, sizeof(Ox9Function));
	arrayInit(&b.mods, sizeof(Ox9Mod));
	memset(&b.code, 0, sizeof(b.code));
	b.generic_sky = getenv("OX9_GENERIC_SKY") != NULL;	/* test the compiled path on the sky functions */
	arrayInit(&b.sources, sizeof(Ox9Source));
	arrayInit(&b.sets, sizeof(Ox9GeomSet));
	arrayInit(&b.places, sizeof(Ox9Placement));
	arrayInit(&b.instances, sizeof(Ox9Instance));
	loadInstances(0, nsceneobjs, 0);	/* adds objects: before the tables below */
	findClipped(&b);
	b.srcmist = (unsigned int *)calloc(nsources + 1, sizeof(unsigned int));
	b.mat_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	b.func_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	b.obj_of = (int *)malloc(sizeof(int) * (nobjects + 1));
	if (!b.mat_of || !b.func_of || !b.obj_of || !b.srcmist)
		error(SYSTEM, "out of memory in ox9 scene translation");
	for (on = 0; on <= nobjects; on++) {
		b.mat_of[on] = b.func_of[on] = -3;
		b.obj_of[on] = -1;
	}

	/* Material 0 is Lambertian (Lamb in raytrace.c), for -i and -I. */
	memset(&lamb, 0, sizeof(lamb));
	lamb.type = MAT_PLASTIC;
	lamb.func = lamb.alt = lamb.alt2 = lamb.mods = -1;
	lamb.arg[0] = lamb.arg[1] = lamb.arg[2] = (float)PI;
	*(Ox9Material *)arrayAdd(&b.materials) = lamb;

	xfIdentity(&ident);
	placeRange(&b, NULL, 0, nsceneobjs, &ident, 1, -1, NULL, 0);	/* placement 0: the scene */
	addSources(&b);
	{				/* srcscatter() runs as a material */
		Ox9Material *x = (Ox9Material *)arrayAdd(&b.materials);
		memset(x, 0, sizeof(*x));
		x->type = OX9_MAT_SCATTER;
		x->func = x->func2 = x->func3 = x->data = x->alt = x->alt2 = x->mods = -1;
		scene->scatter_mat = (int)b.materials.count - 1;
	}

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
	uploadArray(&scene->mods, &b.mods);
	uploadArray(&scene->data, &b.data);
	uploadArray(&scene->words, &b.words);
	{
		Ox9Array code;
		code.data = b.code.op;
		code.count = b.code.count;
		code.cap = b.code.cap;
		code.elem = sizeof(Ox9Op);
		uploadArray(&scene->func_code, &code);
	}
	uploadArray(&scene->sources, &b.sources);
	scene->source_count = (int)b.sources.count;
	scene->lamb = 0;
	uploadArray(&scene->vertices, &b.vertices);
	uploadArray(&scene->indices, &b.indices);
	uploadArray(&scene->aabbs, &b.aabbs);
	uploadArray(&scene->placements, &b.instances);
	if (b.has_mesh)
		uploadArray(&scene->vattr, &b.vattr);

	/* One GAS per geometry set and kind; primitive indices are global. */
	scene->gas_bufs = (CUdeviceptr *)calloc(2 * b.sets.count + 1, sizeof(CUdeviceptr));
	if (!scene->gas_bufs)
		error(SYSTEM, "out of memory in ox9 scene translation");
	for (k = 0; k < b.sets.count; k++) {
		Ox9GeomSet *s = (Ox9GeomSet *)b.sets.data + k;
		if (s->tri_count) {
			OptixBuildInput in;
			memset(&in, 0, sizeof(in));
			in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
			in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
			in.triangleArray.vertexStrideInBytes = sizeof(float3);
			in.triangleArray.numVertices = (unsigned int)b.vertices.count;
			in.triangleArray.vertexBuffers = &scene->vertices.ptr;
			in.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
			in.triangleArray.indexStrideInBytes = 3 * sizeof(unsigned int);
			in.triangleArray.numIndexTriplets = (unsigned int)s->tri_count;
			in.triangleArray.indexBuffer = scene->indices.ptr + s->tri_first * 3 * sizeof(unsigned int);
			in.triangleArray.primitiveIndexOffset = (unsigned int)s->tri_first;
			in.triangleArray.flags = &geometry_flags;
			in.triangleArray.numSbtRecords = 1u;
			s->gas[0] = buildAccel(ctx, &in, &scene->gas_bufs[scene->gas_count++]);
		}
		if (s->cus_count) {
			OptixBuildInput in;
			CUdeviceptr aabbs = scene->aabbs.ptr + s->cus_first * sizeof(OptixAabb);
			memset(&in, 0, sizeof(in));
			in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
			in.customPrimitiveArray.aabbBuffers = &aabbs;
			in.customPrimitiveArray.numPrimitives = (unsigned int)s->cus_count;
			in.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
			in.customPrimitiveArray.primitiveIndexOffset = (unsigned int)s->cus_first;
			in.customPrimitiveArray.flags = &geometry_flags;
			in.customPrimitiveArray.numSbtRecords = 1u;
			s->gas[1] = buildAccel(ctx, &in, &scene->gas_bufs[scene->gas_count++]);
		}
	}

	/* The IAS: each placement of each set; the instance ID indexes the placements. */
	instances = (OptixInstance *)calloc(2 * b.places.count + 1, sizeof(OptixInstance));
	if (!instances)
		error(SYSTEM, "out of memory in ox9 scene translation");
	for (k = 0; k < b.places.count; k++) {
		const Ox9Placement *p = (const Ox9Placement *)b.places.data + k;
		const Ox9GeomSet *s = (const Ox9GeomSet *)b.sets.data + p->set;
		unsigned int g;
		for (g = 0u; g < 2u; g++) {
			OptixInstance *x;
			int r;
			if (!s->gas[g])
				continue;
			x = &instances[instance_count++];
			for (r = 0; r < 3; r++) {	/* column vectors: row r = column r of Radiance's f.xfm */
				x->transform[4 * r + 0] = (float)p->xf.f.xfm[0][r];
				x->transform[4 * r + 1] = (float)p->xf.f.xfm[1][r];
				x->transform[4 * r + 2] = (float)p->xf.f.xfm[2][r];
				x->transform[4 * r + 3] = (float)p->xf.f.xfm[3][r];
			}
			x->instanceId = (unsigned int)k;
			x->sbtOffset = g;	/* hit group record 0: triangles, 1: custom primitives */
			x->visibilityMask = 255u;
			x->flags = OPTIX_INSTANCE_FLAG_NONE;
			x->traversableHandle = s->gas[g];
		}
	}
	if (instance_count) {
		OptixBuildInput in;
		ox9BufferCreate(&scene->instances, sizeof(OptixInstance), instance_count);
		ox9BufferUpload(&scene->instances, instances);
		memset(&in, 0, sizeof(in));
		in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
		in.instanceArray.instances = scene->instances.ptr;
		in.instanceArray.numInstances = instance_count;
		scene->top = buildAccel(ctx, &in, &scene->ias);
	}
	free(instances);

	if (optix_verbosity > 0) {
		sprintf(errmsg, "GPU scene: %u triangles, %u custom primitives, %u placements, %u materials, %u sources (%.3f s)\n",
			(unsigned int)b.indices.count, (unsigned int)b.aabbs.count, (unsigned int)b.places.count,
			(unsigned int)b.materials.count, (unsigned int)b.sources.count, (double)(clock() - start) / CLOCKS_PER_SEC);
		eputs(errmsg);
	}

	arrayFree(&b.vertices);
	arrayFree(&b.vattr);
	arrayFree(&b.sets);
	arrayFree(&b.places);
	arrayFree(&b.instances);
	arrayFree(&b.indices);
	arrayFree(&b.tri_obj);
	arrayFree(&b.aabbs);
	arrayFree(&b.custom_obj);
	arrayFree(&b.objects);
	scene->hit_ro = (void **)b.hit_ro.data;	/* kept for the rtrace outputs */
	scene->hit_ro_count = b.hit_ro.count;
	arrayFree(&b.materials);
	arrayFree(&b.functions);
	arrayFree(&b.mods);
	arrayFree(&b.data);
	arrayFree(&b.words);
	arrayFree(&b.wkeys);
	arrayFree(&b.srcs);
	free(b.code.op);
	arrayFree(&b.sources);
	free(b.mat_of);
	free(b.func_of);
	free(b.obj_of);
	free(b.srcmist);
	uploadPhotonMaps(scene);
}

void ox9SceneParams(const Ox9Scene *scene, Ox9LaunchParams *params)
{
	params->pmap_amb = scene->pmaps[0];
	params->pmap_caustic = scene->pmaps[1];
	params->pmap_on = scene->pmap_on;
	params->pmap_srcskip = scene->pmap_srcskip;
	params->pmap_cusize = (float)thescene.cusize;
	params->top = scene->top;
	params->objects = (const Ox9Object *)scene->objects.ptr;
	params->tri_obj = (const int *)scene->tri_obj.ptr;
	params->custom_obj = (const int *)scene->custom_obj.ptr;
	params->instances = (const Ox9Instance *)scene->placements.ptr;
	params->vertices = (const float3 *)scene->vertices.ptr;
	params->indices = (const uint3 *)scene->indices.ptr;
	params->vattr = (const Ox9VertAttr *)scene->vattr.ptr;
	params->materials = (const Ox9Material *)scene->materials.ptr;
	params->functions = (const Ox9Function *)scene->functions.ptr;
	params->mods = (const Ox9Mod *)scene->mods.ptr;
	params->func_code = (const Ox9Op *)scene->func_code.ptr;
	params->data = (const Ox9Data *)scene->data.ptr;
	params->words = (const unsigned int *)scene->words.ptr;
	params->sources = (const Ox9Source *)scene->sources.ptr;
	params->source_count = scene->source_count;
	params->lamb = scene->lamb;
	params->scatter_mat = scene->scatter_mat;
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
	params->cext.x = colval(cextinction, RED);	/* the participating medium (-me, -ma, -mg, -ms) */
	params->cext.y = colval(cextinction, GRN);
	params->cext.z = colval(cextinction, BLU);
	params->albedo.x = colval(salbedo, RED);
	params->albedo.y = colval(salbedo, GRN);
	params->albedo.z = colval(salbedo, BLU);
	params->gecc = (float)seccg;
	params->ssampdist = (float)ssampdist;
	params->mist_amb.x = colval(ambval, RED);
	params->mist_amb.y = colval(ambval, GRN);
	params->mist_amb.z = colval(ambval, BLU);
	/* -u+: new random numbers each run, from the generator Radiance seeded with the time */
	params->seed = rand_samp ? ((unsigned int)random() << 16) ^ (unsigned int)random() ^ 0x9e3779b9u : 0x9e3779b9u;
	params->max_rays = 1u << 20;
	params->ambounce = ambounce;
	params->ambdiv = ambdiv;
	params->ambssamp = ambacc > FTINY ? ambssamp : 0;	/* super-sampling of cache records only */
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
		if (ambssamp > 0 && ambacc <= FTINY)
			error(WARNING, "the OptiX 9 backend super-samples only irradiance cache "
				"records (-aa > 0); with -aa 0 results are as with -as 0");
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
	ox9BufferFree(&scene->mods);
	ox9BufferFree(&scene->data);
	ox9BufferFree(&scene->words);
	ox9BufferFree(&scene->func_code);
	ox9BufferFree(&scene->sources);
	ox9BufferFree(&scene->vertices);
	ox9BufferFree(&scene->indices);
	ox9BufferFree(&scene->aabbs);
	ox9BufferFree(&scene->instances);
	ox9BufferFree(&scene->placements);
	ox9BufferFree(&scene->vattr);
	ox9BufferFree(&scene->pmap_photons[0]);
	ox9BufferFree(&scene->pmap_photons[1]);
	free(scene->hit_ro);
	scene->hit_ro = NULL;
	if (scene->gas_bufs) {
		int i;
		for (i = 0; i < scene->gas_count; i++)
			if (scene->gas_bufs[i]) CUDA_CHECK(cudaFree((void *)scene->gas_bufs[i]));
		free(scene->gas_bufs);
	}
	if (scene->ias) CUDA_CHECK(cudaFree((void *)scene->ias));
	memset(scene, 0, sizeof(*scene));
}
