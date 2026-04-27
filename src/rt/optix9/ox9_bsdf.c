/*
 *  ox9_bsdf.c - BSDF data (libbsdf) for the OptiX 9 backend.
 *
 *  A loaded SDData is packed into one block of 32-bit words that the
 *  device reads (layout in ox9_params.h, OX9_BSDF_*):
 *
 *  - Klems matrices (bsdf_m.c) keep their angle bases, their values (one
 *    or three channels per entry, mBSDF_color() done here) and every
 *    cumulative distribution SDgetMtxCDist() could make: one per incident
 *    patch, and the reversed ones used for reciprocity, made exactly as
 *    make_cdist() makes them. Sampling on the device then matches the CPU.
 *  - Tensor trees (bsdf_t.c) keep their (Y,u,v) trees for lookups. Their
 *    distributions depend on the incident direction at the tree's own
 *    resolution and are made on demand on the CPU; here they are made by
 *    libbsdf itself at a grid of incident directions (OX9_BSDF_GRID), and
 *    the device samples the nearest one, weighting a sample by the ratio
 *    of the BSDF for the actual and the grid direction (unbiased; equal to
 *    the CPU's weight when both directions fall in the same tree cell).
 *
 *  Colors: libbsdf mixes component colors linearly in XYZ (c_cmix()), so
 *  each color channel becomes its XYZ per unit Y here, the device sums
 *  coefficient times XYZ and converts as ccy2rgb() does (cie_rgb(), with
 *  its clipping of negative values).
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ray.h"
#include "color.h"
#include "bsdf.h"
#include "bsdf_m.h"
#include "bsdf_t.h"
#include "ox9.h"
#include "ox9_bsdf.h"

typedef struct {
	unsigned int *w;
	size_t count, cap;
} Block;

static size_t grow(Block *b, size_t n)
{
	const size_t off = b->count;
	if (b->count + n > b->cap) {
		while (b->count + n > b->cap)
			b->cap = b->cap ? 2 * b->cap : 1024;
		b->w = (unsigned int *)realloc(b->w, b->cap * sizeof(unsigned int));
		if (!b->w)
			error(SYSTEM, "out of memory packing a BSDF for the GPU");
	}
	memset(b->w + off, 0, n * sizeof(unsigned int));
	b->count += n;
	return off;
}

static void putf(Block *b, size_t at, double v)
{
	const float f = (float)v;
	memcpy(b->w + at, &f, sizeof(f));
}

static void putu(Block *b, size_t at, unsigned int v)
{
	b->w[at] = v;
}

/* CIE XYZ per unit Y of a color (c_cmix() mixes colors linearly in XYZ) */
static void xyzPerY(C_COLOR *c, float xyz[3])
{
	c_ccvt(c, C_CSXY);
	xyz[0] = (float)(c->cx / c->cy);
	xyz[1] = 1.0f;
	xyz[2] = (float)((1. - c->cx - c->cy) / c->cy);
}

/* A diffuse value: XYZ and Y */
static void putValue(Block *b, size_t at, SDValue *sv)
{
	float xyz[3];
	xyzPerY(&sv->spec, xyz);
	putf(b, at, xyz[0] * sv->cieY);
	putf(b, at + 1, sv->cieY);
	putf(b, at + 2, xyz[2] * sv->cieY);
	putf(b, at + 3, sv->cieY);
}

/* ---- Klems matrices ---- */

typedef struct {
	const ANGLE_BASIS *ab;
	size_t off;
} BasisKey;

static size_t putBasis(Block *b, BasisKey *keys, int *nkeys, const ANGLE_BASIS *ab)
{
	int i, nlat;
	size_t off;
	for (i = 0; i < *nkeys; i++)
		if (keys[i].ab == ab)
			return keys[i].off;
	for (nlat = 0; nlat <= MAXLATS && ab->lat[nlat].nphis; nlat++)
		;
	off = grow(b, 2 + 2 * (size_t)(nlat + 1));
	putu(b, off, (unsigned int)ab->nangles);
	putu(b, off + 1, (unsigned int)nlat);
	for (i = 0; i <= nlat && i <= MAXLATS; i++) {
		putf(b, off + 2 + 2 * i, ab->lat[i].tmin);
		putu(b, off + 3 + 2 * i, (unsigned int)ab->lat[i].nphis);
	}
	if (nlat > MAXLATS)		/* no terminating latitude: as if 90 degrees */
		putf(b, off + 2 + 2 * nlat, 90.0);
	keys[*nkeys].ab = ab;
	keys[(*nkeys)++].off = off;
	return off;
}

/* Which of the Klems vector functions: fo, fi, bo or bi (OX9_KLEMS_*) */
static unsigned int basisKind(b_ndxf *f)
{
	if (f == fo_getndx) return OX9_KLEMS_FO;
	if (f == fi_getndx) return OX9_KLEMS_FI;
	if (f == bo_getndx) return OX9_KLEMS_BO;
	if (f == bi_getndx) return OX9_KLEMS_BI;
	error(USER, "BSDF matrix with an angle basis the GPU does not know");
	return 0;
}

/* make_cdist() for incident index indx (rev: over the incident basis) */
static void putCdist(Block *b, size_t at, size_t tot_at, const SDMat *dp, int indx, int rev)
{
	const unsigned int maxval = ~0u;
	const int calen = rev ? dp->ninc : dp->nout;
	double *cmtab = (double *)malloc((calen + 1) * sizeof(double)), scale;
	int o;
	if (!cmtab)
		error(SYSTEM, "out of memory packing a BSDF for the GPU");
	cmtab[0] = .0;
	for (o = 0; o < calen; o++) {
		if (rev)
			cmtab[o + 1] = mBSDF_value(dp, indx, o) * (*dp->ib_ohm)(o, dp->ib_priv);
		else
			cmtab[o + 1] = mBSDF_value(dp, o, indx) * (*dp->ob_ohm)(o, dp->ob_priv);
		cmtab[o + 1] += cmtab[o];
	}
	putf(b, tot_at, cmtab[calen]);
	scale = cmtab[calen] > 0 ? (double)maxval / cmtab[calen] : 0.0;
	putu(b, at, 0u);
	for (o = 1; o < calen; o++)
		putu(b, at + o, (unsigned int)(scale * cmtab[o] + .5));
	putu(b, at + calen, maxval);
	free(cmtab);
}

static size_t putMatrix(Block *b, BasisKey *keys, int *nkeys, const SDMat *dp, int *nch)
{
	const size_t n = (size_t)dp->ninc * dp->nout;
	size_t off, k;
	int i, o;
	*nch = dp->chroma != NULL ? 3 : 1;
	off = grow(b, OX9_KLEMS_SIZE);
	putu(b, off + OX9_KLEMS_NINC, (unsigned int)dp->ninc);
	putu(b, off + OX9_KLEMS_NOUT, (unsigned int)dp->nout);
	putu(b, off + OX9_KLEMS_IKIND, basisKind(dp->ib_ndx));
	putu(b, off + OX9_KLEMS_OKIND, basisKind(dp->ob_ndx));
	putu(b, off + OX9_KLEMS_IBASIS, (unsigned int)putBasis(b, keys, nkeys, (const ANGLE_BASIS *)dp->ib_priv));
	putu(b, off + OX9_KLEMS_OBASIS, (unsigned int)putBasis(b, keys, nkeys, (const ANGLE_BASIS *)dp->ob_priv));
	k = grow(b, n * *nch);		/* values, [o][i][channel] */
	putu(b, off + OX9_KLEMS_VALUES, (unsigned int)k);
	for (o = 0; o < dp->nout; o++)
		for (i = 0; i < dp->ninc; i++) {
			float coef[3];
			const int nc = mBSDF_color(coef, dp, i, o);
			int c;
			for (c = 0; c < *nch; c++)
				putf(b, k + ((size_t)o * dp->ninc + i) * *nch + c, c < nc ? coef[c] : 0.0);
		}
	k = grow(b, (size_t)dp->ninc * (dp->nout + 1));	/* forward distributions */
	putu(b, off + OX9_KLEMS_CDF, (unsigned int)k);
	putu(b, off + OX9_KLEMS_CTOT, (unsigned int)grow(b, (size_t)dp->ninc));
	for (i = 0; i < dp->ninc; i++)
		putCdist(b, k + (size_t)i * (dp->nout + 1), b->w[off + OX9_KLEMS_CTOT] + i, dp, i, 0);
	k = grow(b, (size_t)dp->nout * (dp->ninc + 1));	/* reversed ones */
	putu(b, off + OX9_KLEMS_RCDF, (unsigned int)k);
	putu(b, off + OX9_KLEMS_RCTOT, (unsigned int)grow(b, (size_t)dp->nout));
	for (o = 0; o < dp->nout; o++)
		putCdist(b, k + (size_t)o * (dp->ninc + 1), b->w[off + OX9_KLEMS_RCTOT] + o, dp, o, 1);
	return off;
}

/* ---- Tensor trees ---- */

static size_t putNode(Block *b, const SDNode *st)
{
	size_t off;
	int n;
	if (st == NULL)
		return 0;
	if (st->log2GR < 0) {
		const int nk = 1 << st->ndim;
		off = grow(b, 1 + (size_t)nk);
		putu(b, off, (unsigned int)(st->ndim | (0xff << 8)));	/* log2GR < 0: a branch */
		for (n = 0; n < nk; n++) {
			const size_t k = putNode(b, st->u.t[n]);
			putu(b, off + 1 + n, (unsigned int)k);
		}
	} else {
		const size_t nv = (size_t)1 << (st->ndim * st->log2GR);
		size_t i;
		off = grow(b, 1 + nv);
		putu(b, off, (unsigned int)(st->ndim | (st->log2GR << 8)));
		for (i = 0; i < nv; i++)
			putf(b, off + 1 + i, st->u.v[i]);
	}
	return off;
}

/* The distribution libbsdf makes for incident direction inVec, or 0 */
static size_t putTreeCdist(Block *b, const SDTreCDst *cd)
{
	size_t off;
	int i;
	if (cd == NULL || cd == (const SDTreCDst *)&SDemptyCD || cd->calen <= 0)
		return 0;
	off = grow(b, OX9_TCD_SIZE + 2 * ((size_t)cd->calen + 1));
	putf(b, off + OX9_TCD_TOTAL, cd->cTotal);
	putu(b, off + OX9_TCD_CALEN, (unsigned int)cd->calen);
	putu(b, off + OX9_TCD_SIDEF, (unsigned int)cd->sidef);
	putu(b, off + OX9_TCD_ISO, (unsigned int)cd->isodist);
	putf(b, off + OX9_TCD_PSAMIN, PI * (cd->clim[0][1] - cd->clim[0][0]) * (cd->clim[1][1] - cd->clim[1][0]));
	putf(b, off + OX9_TCD_PSAMAX, cd->max_psa);
	for (i = 0; i <= cd->calen; i++) {
		putu(b, off + OX9_TCD_SIZE + 2 * i, cd->carr[i].hndx);
		putu(b, off + OX9_TCD_SIZE + 2 * i + 1, cd->carr[i].cuml);
	}
	return off;
}

/* The incident direction whose grid coordinates (as SDgetTreCDist()
 * computes them) are g, on the front (z > 0) or back; rev for a reversed
 * (reciprocal) query. */
static void gridVector(FVECT v, const double *g, int ndim, int rev, int front)
{
	if (ndim == 3) {	/* g[0] = (.5-FTINY) - .5*sqrt(x*x + y*y) */
		double r = 2. * ((.5 - FTINY) - g[0]);
		if (r < 0) r = 0;
		if (r > 1) r = 1;
		v[0] = r;
		v[1] = 0;
	} else {			/* (-x,-y) or, reversed, (x,y) maps to g */
		double d[2];
		SDsquare2disk(d, g[0], g[1]);
		v[0] = rev ? d[0] : -d[0];
		v[1] = rev ? d[1] : -d[1];
	}
	v[2] = 1. - v[0] * v[0] - v[1] * v[1];
	v[2] = sqrt(v[2] * (v[2] > 0));
	if (v[2] < 1e-6)
		v[2] = 1e-6;
	if (!front)
		v[2] = -v[2];
	normalize(v);
}

/* Grid of distributions for incident directions on one side (front: z > 0):
 * per cell, the distribution's offset and the incident direction it was
 * made for (for an isotropic tree: its sine and z, the azimuth is free). */
static size_t putTreeGrid(Block *b, SDComponent *sdc, const SDTre *sdt, int front)
{
	const double quantum = 1. / 256.;	/* as SDgetTreCDist() */
	const int ndim = sdt->stc[0]->ndim;
	const int ng = ndim == 3 ? OX9_BSDF_GRID3 : OX9_BSDF_GRID4;
	const int ncell = ndim == 3 ? ng : ng * ng;
	int mode = sdt->sidef, rev, c, i;
	size_t off;
	if (mode == SD_FXMIT && !front)
		mode = SD_BXMIT;
	else if (mode == SD_BXMIT && front)
		mode = SD_FXMIT;
	if ((mode == SD_FREFL && !front) | (mode == SD_BREFL && front))
		return 0;
	rev = mode != sdt->sidef;
	if (ndim == 3 && rev)
		return 0;		/* no reciprocity for isotropic trees (as libbsdf) */
	off = grow(b, 4 * (size_t)ncell);
	for (c = 0; c < ncell; c++) {
		double g[2];
		FVECT v;
		const SDCDst *cd;
		g[0] = ((ndim == 3 ? c : c % ng) + .5) / ng;
		g[1] = ndim == 3 ? 0 : (c / ng + .5) / ng;
		for (i = ndim - 2; i--; )	/* the quantized coordinates libbsdf will use */
			g[i] = floor(g[i] / quantum) * quantum + .5 * quantum;
		gridVector(v, g, ndim, rev, front);
		cd = (*sdc->func->getCDist)(v, sdc);
		putu(b, off + 4 * c, (unsigned int)putTreeCdist(b, (const SDTreCDst *)cd));
		putf(b, off + 4 * c + 1, v[0]);
		putf(b, off + 4 * c + 2, v[1]);
		putf(b, off + 4 * c + 3, v[2]);
	}
	return off;
}

static size_t putTree(Block *b, SDComponent *sdc, int *nch)
{
	const SDTre *sdt = (const SDTre *)sdc->dist;
	size_t off = grow(b, OX9_TREE_SIZE);
	*nch = (sdt->stc[1] != NULL && sdt->stc[2] != NULL) ? 3 : 1;
	putu(b, off + OX9_TREE_SIDEF, (unsigned int)sdt->sidef);
	putu(b, off + OX9_TREE_NDIM, (unsigned int)sdt->stc[0]->ndim);
	putu(b, off + OX9_TREE_Y, (unsigned int)putNode(b, sdt->stc[0]));
	if (*nch == 3) {
		putu(b, off + OX9_TREE_U, (unsigned int)putNode(b, sdt->stc[1]));
		putu(b, off + OX9_TREE_V, (unsigned int)putNode(b, sdt->stc[2]));
	}
	putu(b, off + OX9_TREE_GRIDF, (unsigned int)putTreeGrid(b, sdc, sdt, 1));
	putu(b, off + OX9_TREE_GRIDB, (unsigned int)putTreeGrid(b, sdc, sdt, 0));
	return off;
}

/* ---- Components ---- */

static size_t putDF(Block *b, BasisKey *keys, int *nkeys, SDSpectralDF *df)
{
	size_t off;
	int i;
	if (df == NULL)
		return 0;
	off = grow(b, 3 + (size_t)df->ncomp);
	putf(b, off, df->minProjSA);
	putf(b, off + 1, df->maxHemi);
	putu(b, off + 2, (unsigned int)df->ncomp);
	for (i = 0; i < df->ncomp; i++) {
		SDComponent *sdc = &df->comp[i];
		const size_t c = grow(b, OX9_COMP_SIZE);
		size_t data;
		int nch, k;
		putu(b, off + 3 + i, (unsigned int)c);
		if (sdc->func == &SDhandleMtx) {
			putu(b, c + OX9_COMP_TYPE, OX9_COMP_KLEMS);
			data = putMatrix(b, keys, nkeys, (const SDMat *)sdc->dist, &nch);
		} else if (sdc->func == &SDhandleTre) {
			putu(b, c + OX9_COMP_TYPE, OX9_COMP_TREE);
			data = putTree(b, sdc, &nch);
		} else {
			error(USER, "BSDF component of a kind the GPU does not know");
			return 0;
		}
		putu(b, c + OX9_COMP_DATA, (unsigned int)data);
		putu(b, c + OX9_COMP_NCH, (unsigned int)nch);
		for (k = 0; k < nch; k++) {
			float xyz[3];
			xyzPerY(&sdc->cspec[k], xyz);
			putf(b, c + OX9_COMP_XYZ + 3 * k, xyz[0]);
			putf(b, c + OX9_COMP_XYZ + 3 * k + 1, xyz[1]);
			putf(b, c + OX9_COMP_XYZ + 3 * k + 2, xyz[2]);
		}
	}
	return off;
}

unsigned int *ox9BsdfBlock(SDData *sd, size_t *nwords)
{
	Block b;
	BasisKey keys[4 * MAXABASES];
	int nkeys = 0;
	size_t df;

	memset(&b, 0, sizeof(b));
	grow(&b, OX9_BSDF_SIZE);
	putu(&b, OX9_BSDF_MAGIC, OX9_BSDF_MAGICV);
	putValue(&b, OX9_BSDF_RLF, &sd->rLambFront);
	putValue(&b, OX9_BSDF_RLB, &sd->rLambBack);
	putValue(&b, OX9_BSDF_TL, &sd->tLamb);
	{			/* cie_rgb()'s matrix */
		int i, j;
		for (i = 0; i < 3; i++)
			for (j = 0; j < 3; j++)
				putf(&b, OX9_BSDF_XYZ2RGB + 3 * i + j, xyz2rgbmat[i][j]);
	}
	df = putDF(&b, keys, &nkeys, sd->rf);
	putu(&b, OX9_BSDF_RF, (unsigned int)df);
	df = putDF(&b, keys, &nkeys, sd->rb);
	putu(&b, OX9_BSDF_RB, (unsigned int)df);
	df = putDF(&b, keys, &nkeys, sd->tf);
	putu(&b, OX9_BSDF_TF, (unsigned int)df);
	df = putDF(&b, keys, &nkeys, sd->tb);
	putu(&b, OX9_BSDF_TB, (unsigned int)df);
	*nwords = b.count;
	return b.w;
}
