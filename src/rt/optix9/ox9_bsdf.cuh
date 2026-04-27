/*
 *  ox9_bsdf.cuh - device port of libbsdf's queries (bsdf.c, bsdf_m.c,
 *  bsdf_t.c, hilbert.c, disk2square.c) on the data ox9_bsdf.c packs.
 *  Included by ox9_radiance.cuh. Vectors are double[3], as in libbsdf.
 */

#define OX9_SD_FREFL	1
#define OX9_SD_BREFL	2
#define OX9_SD_FXMIT	3
#define OX9_SD_BXMIT	4

#define OX9_SDsampR		0x1
#define OX9_SDsampT		0x2
#define OX9_SDsampSp	0x4
#define OX9_SDsampDf	0x8
#define OX9_SDsampSpR	0x5
#define OX9_SDsampSpT	0x6
#define OX9_SDqueryMin	0x1
#define OX9_SDqueryMax	0x2

/* SDValue: Y and its CIE XYZ */
struct Ox9SDValue {
	double Y;
	float3 xyz;
};

static __forceinline__ __device__ float ox9Wf(const unsigned int *W, unsigned int i) { return __uint_as_float(W[i]); }

static __forceinline__ __device__ double ox9Normalize3(double *v)
{
	const double l = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (l <= 0.0)
		return 0.0;
	v[0] /= l; v[1] /= l; v[2] /= l;
	return l;
}

/* ---- hilbert.c (hilbert_i2c() and its bitTranspose()) ---- */

typedef unsigned long long ox9Bitmask;
typedef unsigned int ox9Halfmask;	/* unsigned long on Windows */
#define OX9_ONES(T, k)	((((T)2) << ((k) - 1)) - 1)

static __device__ ox9Bitmask ox9BitTranspose(unsigned nDims, unsigned nBits, ox9Bitmask inCoords)
{
	unsigned const nDims1 = nDims - 1;
	unsigned inB = nBits;
	unsigned utB;
	ox9Bitmask inFieldEnds = 1;
	ox9Bitmask inMask = OX9_ONES(ox9Bitmask, inB);
	ox9Bitmask coords = 0;
	while ((utB = inB >> 1)) {
		unsigned const shiftAmt = nDims1 * utB;
		ox9Bitmask const utFieldEnds = inFieldEnds | (inFieldEnds << (shiftAmt + utB));
		ox9Bitmask const utMask = (utFieldEnds << utB) - utFieldEnds;
		ox9Bitmask utCoords = 0;
		unsigned d;
		if (inB & 1) {
			ox9Bitmask const inFieldStarts = inFieldEnds << (inB - 1);
			unsigned oddShift = 2 * shiftAmt;
			for (d = 0; d < nDims; ++d) {
				ox9Bitmask in = inCoords & inMask;
				inCoords >>= inB;
				coords |= (in & inFieldStarts) << oddShift++;
				in &= ~inFieldStarts;
				in = (in | (in << shiftAmt)) & utMask;
				utCoords |= in << (d * utB);
			}
		} else {
			for (d = 0; d < nDims; ++d) {
				ox9Bitmask in = inCoords & inMask;
				inCoords >>= inB;
				in = (in | (in << shiftAmt)) & utMask;
				utCoords |= in << (d * utB);
			}
		}
		inCoords = utCoords;
		inB = utB;
		inFieldEnds = utFieldEnds;
		inMask = utMask;
	}
	coords |= inCoords;
	return coords;
}

/* hilbert_i2c() for two dimensions */
static __device__ void ox9HilbertI2c2(unsigned nBits, ox9Bitmask index, ox9Bitmask coord[2])
{
	const unsigned nDims = 2;
	ox9Bitmask coords;
	ox9Halfmask const nbOnes = OX9_ONES(ox9Halfmask, nBits);
	if (nBits > 1) {
		unsigned const nDimsBits = nDims * nBits;
		ox9Halfmask const ndOnes = OX9_ONES(ox9Halfmask, nDims);
		ox9Halfmask const nd1Ones = ndOnes >> 1;
		unsigned b = nDimsBits;
		unsigned rotation = 0;
		ox9Halfmask flipBit = 0;
		ox9Bitmask const nthbits = OX9_ONES(ox9Bitmask, nDimsBits) / ndOnes;
		index ^= (index ^ nthbits) >> 1;
		coords = 0;
		do {
			ox9Halfmask bits = (ox9Halfmask)((index >> (b -= nDims)) & ndOnes);
			coords <<= nDims;
			coords |= ((((ox9Bitmask)bits << rotation) | ((ox9Bitmask)bits >> (nDims - rotation))) &
				OX9_ONES(ox9Bitmask, nDims)) ^ flipBit;	/* rotateLeft() */
			flipBit = (ox9Halfmask)1 << rotation;
			bits &= -bits & nd1Ones;		/* adjust_rotation() */
			while (bits)
				bits >>= 1, ++rotation;
			if (++rotation >= nDims)
				rotation -= nDims;
		} while (b);
		for (b = nDims; b < nDimsBits; b *= 2)
			coords ^= coords >> b;
		coords = ox9BitTranspose(nBits, nDims, coords);
	} else
		coords = index ^ (index >> 1);
	for (unsigned d = 0; d < nDims; ++d) {
		coord[d] = coords & nbOnes;
		coords >>= nBits;
	}
}

static __forceinline__ __device__ double ox9Frand(Ox9Rng &rng)
{
	return (rng.next() >> 1) * (1.0 / 2147483648.0);	/* rand()*(1./(RAND_MAX+.5)) */
}

/* SDmultiSamp() for two dimensions */
static __device__ void ox9SDmultiSamp2(double t[2], double randX, Ox9Rng &rng)
{
	if (randX < 0) randX = 0;
	else if (randX >= 1.) randX = 0.999999999999999;
	const unsigned nBits = (8 * sizeof(ox9Bitmask) - 1) / 2;
	const ox9Bitmask ndx = (ox9Bitmask)(randX * (double)((ox9Bitmask)1 << (nBits * 2)));
	ox9Bitmask coord[2];
	ox9HilbertI2c2(nBits, ndx, coord);
	const double scale = 1. / (double)((ox9Bitmask)1 << nBits);
	t[1] = scale * ((double)coord[1] + ox9Frand(rng));
	t[0] = scale * ((double)coord[0] + ox9Frand(rng));
}

/* ---- disk2square.c ---- */

static __device__ void ox9SquareToDisk(double ds[2], double seedx, double seedy)
{
	double phi, r;
	const double a = 2. * seedx - 1;
	const double b = 2. * seedy - 1;
	if (a > -b) {
		if (a > b) {
			r = a;
			phi = 0.25 * (b / a);		/* in units of pi */
		} else {
			r = b;
			phi = 0.25 * (2. - (a / b));
		}
	} else {
		if (a < b) {
			r = -a;
			phi = 0.25 * (4. + (b / a));
		} else {
			r = -b;
			phi = b != 0. ? 0.25 * (6. - (a / b)) : 0.;
		}
	}
	r *= 0.9999999999999;
	ds[0] = r * cospi(phi);
	ds[1] = r * sinpi(phi);
}

static __device__ void ox9DiskToSquare(double sq[2], double diskx, double disky)
{
	const double r = sqrt(diskx * diskx + disky * disky);
	double phi = atan2(disky, diskx);
	double a, b;
	if (phi < -OX9_PI_D / 4) phi += 2 * OX9_PI_D;
	if (phi < OX9_PI_D / 4) {
		a = r;
		b = phi * a / (OX9_PI_D / 4);
	} else if (phi < 3 * OX9_PI_D / 4) {
		b = r;
		a = -(phi - OX9_PI_D / 2) * b / (OX9_PI_D / 4);
	} else if (phi < 5 * OX9_PI_D / 4) {
		a = -r;
		b = (phi - OX9_PI_D) * a / (OX9_PI_D / 4);
	} else {
		b = -r;
		a = -(phi - 3 * OX9_PI_D / 2) * b / (OX9_PI_D / 4);
	}
	sq[0] = a * (0.5 / 0.9999999999999) + 0.5;
	sq[1] = b * (0.5 / 0.9999999999999) + 0.5;
}

/* ---- Klems matrices (bsdf_m.c) ---- */

/* fo_getvec() and its fi, bo, bi variants; basis at Wb */
static __device__ __noinline__ bool ox9KlemsVec(double v[3], double ndxr, const unsigned int *Wb, int kind, Ox9Rng &rng)
{
	int ndx = (int)ndxr;
	const double randX = ndxr - ndx;
	if ((ndxr < 0) | (ndx >= (int)Wb[0]))
		return false;
	int li;
	for (li = 0; ndx >= (int)Wb[3 + 2 * li]; li++)
		ndx -= (int)Wb[3 + 2 * li];
	double rx[2];
	ox9SDmultiSamp2(rx, randX, rng);
	const double c0 = cospi(ox9Wf(Wb, 2 + 2 * li) / 180.), c1 = cospi(ox9Wf(Wb, 2 + 2 * (li + 1)) / 180.);
	double d = (1. - rx[0]) * c0 * c0 + rx[0] * c1 * c1;
	v[2] = d = sqrt(d);
	const double azi = 2. * (ndx + rx[1] - .5) / (int)Wb[3 + 2 * li];	/* in units of pi */
	d = sqrt(1. - d * d);
	v[0] = cospi(azi) * d;
	v[1] = sinpi(azi) * d;
	switch (kind) {
	case OX9_KLEMS_BI: v[0] = -v[0]; v[1] = -v[1]; v[2] = -v[2]; break;
	case OX9_KLEMS_BO: v[2] = -v[2]; break;
	case OX9_KLEMS_FI: v[0] = -v[0]; v[1] = -v[1]; break;
	}
	return true;
}

/* fo_getndx() and its variants */
static __device__ int ox9KlemsNdx(const double *vin, const unsigned int *Wb, int kind)
{
	double v[3] = { vin[0], vin[1], vin[2] };
	switch (kind) {
	case OX9_KLEMS_BI: v[0] = -v[0]; v[1] = -v[1]; v[2] = -v[2]; break;
	case OX9_KLEMS_BO: v[2] = -v[2]; break;
	case OX9_KLEMS_FI: v[0] = -v[0]; v[1] = -v[1]; break;
	}
	if ((v[2] < 0) | (v[2] > 1.))
		return -1;
	const double pol = 180.0 / OX9_PI_D * (v[2] >= 1. ? 0. : acos(v[2]));
	double azi = 180.0 / OX9_PI_D * atan2(v[1], v[0]);
	if (azi < 0.0) azi += 360.0;
	int li;
	for (li = 1; ox9Wf(Wb, 2 + 2 * li) <= pol; li++)
		if (!Wb[3 + 2 * li])
			return -1;
	--li;
	const int nphis = (int)Wb[3 + 2 * li];
	int ndx = (int)((1. / 360.) * azi * nphis + 0.5);
	if (ndx >= nphis) ndx = 0;
	while (li--)
		ndx += (int)Wb[3 + 2 * li];
	return ndx;
}

/* io_getohm() */
static __device__ double ox9KlemsOhm(int ndx, const unsigned int *Wb)
{
	if ((ndx < 0) | (ndx >= (int)Wb[0]))
		return -1.;
	int li;
	for (li = 0; ndx >= (int)Wb[3 + 2 * li]; li++)
		ndx -= (int)Wb[3 + 2 * li];
	const double c0 = cospi(ox9Wf(Wb, 2 + 2 * li) / 180.), c1 = cospi(ox9Wf(Wb, 2 + 2 * (li + 1)) / 180.);
	return OX9_PI_D * (c0 * c0 - c1 * c1) / (double)(int)Wb[3 + 2 * li];
}

/* ---- Tensor trees (bsdf_t.c) ---- */

/* SDlookupTre(); hcube[ndim+1] if not NULL */
static __device__ float ox9TreeLookup(const unsigned int *W, unsigned int node, const double *pos0, double *hcube)
{
	double spos[4], pos[4];
	const int ndim = (int)(W[node] & 0xff);
	for (int i = 0; i < ndim; i++)
		pos[i] = pos0[i];
	if (hcube) {
		hcube[ndim] = 1.;
		for (int i = 0; i < ndim; i++)
			hcube[i] = .0;
	}
	for (int guard = 0; node && ((W[node] >> 8) & 0xff) == 0xff && guard < 64; guard++) {
		int n = 0;
		if (hcube) hcube[ndim] *= .5;
		for (int i = ndim; i--; ) {
			spos[i] = 2. * pos[i];
			const int t = (spos[i] >= 1.);
			n |= t << i;
			spos[i] -= (double)t;
			if (hcube) hcube[i] += (double)t * hcube[ndim];
		}
		node = W[node + 1 + n];
		for (int i = 0; i < ndim; i++)
			pos[i] = spos[i];
	}
	if (!node)
		return .0f;
	const int lg = (int)((W[node] >> 8) & 0xff);
	if (lg == 0)
		return ox9Wf(W, node + 1);
	int n = 0, t = 0;
	for (int i = ndim; i--; ) {
		n += (int)((1 << lg) * pos[i]) << t;
		t += lg;
	}
	if (hcube) {
		hcube[ndim] /= (double)(1 << lg);
		for (int i = ndim; i--; )
			hcube[i] += floor((1 << lg) * pos[i]) * hcube[ndim];
	}
	return ox9Wf(W, node + 1 + n);
}

/* CIE XYZ of (Y,u',v') (SDyuv2rgb(), mixed as c_cmix() mixes) */
static __device__ float3 ox9YuvToXyz(double Y, double up, double vp)
{
	const double dfact = 1. / (6. * up - 16. * vp + 12.);
	const double cx = 9. * up * dfact, cy = 4. * vp * dfact;
	if (cy <= 0.0)
		return f3(0.0f);
	return f3((float)(cx / cy * Y), (float)Y, (float)((1. - cx - cy) / cy * Y));
}

/* cvt_sdcolor(): ccy2rgb(), i.e. cie_rgb() with clipgamut(CGAMUT_LOWER) */
static __device__ float3 ox9SDrgb(const unsigned int *W, const Ox9SDValue &sv)
{
	const double Y = sv.Y;
	if (Y < 0.0)
		return f3(0.0f);
	double xyz[3] = { sv.xyz.x, sv.xyz.y, sv.xyz.z };
	if (sv.xyz.y != 0.0f) {		/* the chromaticity of xyz at luminance Y */
		const double k = Y / sv.xyz.y;
		xyz[0] *= k; xyz[1] = Y; xyz[2] *= k;
	}
	double rgb[3];
	for (int i = 0; i < 3; i++)
		rgb[i] = ox9Wf(W, OX9_BSDF_XYZ2RGB + 3 * i) * xyz[0] + ox9Wf(W, OX9_BSDF_XYZ2RGB + 3 * i + 1) * xyz[1] +
			ox9Wf(W, OX9_BSDF_XYZ2RGB + 3 * i + 2) * xyz[2];
	double vv = 1.;
	bool clip = false;
	for (int i = 0; i < 3; i++)
		if (rgb[i] < 0.0) {
			const double v = (0.0 - Y) / (rgb[i] - Y);
			if (v < vv) vv = v;
			clip = true;
		}
	if (clip)
		for (int i = 0; i < 3; i++)
			rgb[i] = vv * rgb[i] + (1. - vv) * Y;
	return f3((float)rgb[0], (float)rgb[1], (float)rgb[2]);
}

/* SDqueryTre(): the Y value (*y) and XYZ (*xyz, may be NULL; NULL also for
 * a tree without color) for the vectors, or false. hc as for ox9TreeLookup(). */
static __device__ __noinline__ bool ox9TreeQuery(const unsigned int *W, unsigned int tree, const double *outVec, const double *inVec,
	double *y, float3 *xyz, double *hc)
{
	const int sidef = (int)W[tree + OX9_TREE_SIDEF];
	const int ndim = (int)W[tree + OX9_TREE_NDIM];
	const double *ov = outVec, *iv = inVec;
	switch (sidef) {
	case OX9_SD_FREFL:
		if ((ov[2] < 0) | (iv[2] < 0)) return false;
		break;
	case OX9_SD_BREFL:
		if ((ov[2] > 0) | (iv[2] > 0)) return false;
		break;
	case OX9_SD_FXMIT:
		if (ov[2] > 0) {
			if (iv[2] > 0) return false;
			const double *t = ov; ov = iv; iv = t;
		} else if (iv[2] < 0)
			return false;
		break;
	case OX9_SD_BXMIT:
		if (iv[2] > 0) {
			if (ov[2] > 0) return false;
			const double *t = ov; ov = iv; iv = t;
		} else if (ov[2] < 0)
			return false;
		break;
	default:
		return false;
	}
	double gridPos[4];
	if (ndim == 3) {	/* spinvector(rOutVec, outVec, zvec, -atan2(-inVec[1],-inVec[0])) */
		const double rho = sqrt(iv[0] * iv[0] + iv[1] * iv[1]);
		double c = -1.0, s = 0.0;	/* atan2(-0,-0) = -pi */
		if (rho > 0.0) {
			c = -iv[0] / rho;
			s = iv[1] / rho;
		}
		const double rx = ov[0] * c - ov[1] * s, ry = ov[0] * s + ov[1] * c;
		gridPos[0] = (.5 - OX9_FTINY) - .5 * rho;
		ox9DiskToSquare(gridPos + 1, rx, ry);
	} else if (ndim == 4) {
		ox9DiskToSquare(gridPos, -iv[0], -iv[1]);
		ox9DiskToSquare(gridPos + 2, ov[0], ov[1]);
	} else
		return false;
	const double yval = ox9TreeLookup(W, W[tree + OX9_TREE_Y], gridPos, hc);
	*y = yval;
	if (xyz && W[tree + OX9_TREE_U] && W[tree + OX9_TREE_V])
		*xyz = ox9YuvToXyz(yval, ox9TreeLookup(W, W[tree + OX9_TREE_U], gridPos, NULL),
			ox9TreeLookup(W, W[tree + OX9_TREE_V], gridPos, NULL));
	return true;
}

/* ---- Components (SDFunc methods) ---- */

static __forceinline__ __device__ float3 ox9CompXyz(const unsigned int *W, unsigned int comp, int k)
{
	return f3(ox9Wf(W, comp + OX9_COMP_XYZ + 3 * k), ox9Wf(W, comp + OX9_COMP_XYZ + 3 * k + 1),
		ox9Wf(W, comp + OX9_COMP_XYZ + 3 * k + 2));
}

/* getBSDFs(): the component's Y and XYZ for the vectors; false for none */
static __device__ bool ox9CompValue(const unsigned int *W, unsigned int comp, const double *outVec, const double *inVec,
	double *y, float3 *xyz)
{
	const unsigned int data = W[comp + OX9_COMP_DATA];
	if (W[comp + OX9_COMP_TYPE] == OX9_COMP_TREE) {
		float3 c = f3(0.0f);
		if (!ox9TreeQuery(W, data, outVec, inVec, y, &c, NULL))
			return false;
		*xyz = W[comp + OX9_COMP_NCH] == 3 ? c : (float)*y * ox9CompXyz(W, comp, 0);
		return true;
	}
	const unsigned int *Wi = W + W[data + OX9_KLEMS_IBASIS], *Wo = W + W[data + OX9_KLEMS_OBASIS];
	const int ik = (int)W[data + OX9_KLEMS_IKIND], ok = (int)W[data + OX9_KLEMS_OKIND];
	int i_ndx = ox9KlemsNdx(inVec, Wi, ik);
	int o_ndx = ox9KlemsNdx(outVec, Wo, ok);
	if ((i_ndx < 0) & (o_ndx < 0)) {	/* try reciprocity */
		i_ndx = ox9KlemsNdx(outVec, Wi, ik);
		o_ndx = ox9KlemsNdx(inVec, Wo, ok);
	}
	if ((i_ndx < 0) | (o_ndx < 0))
		return false;
	const int nch = (int)W[comp + OX9_COMP_NCH];
	const unsigned int at = W[data + OX9_KLEMS_VALUES] + ((unsigned int)o_ndx * W[data + OX9_KLEMS_NINC] + (unsigned int)i_ndx) * nch;
	double ys = 0.0;
	float3 c = f3(0.0f);
	for (int k = 0; k < nch; k++) {
		const float v = ox9Wf(W, at + k);
		ys += v;
		c += v * ox9CompXyz(W, comp, k);
	}
	*y = ys;
	*xyz = c;
	return true;
}

/* A cumulative distribution (getCDist()) */
struct Ox9SDCdist {
	int type;				/* 0 none, OX9_COMP_KLEMS or OX9_COMP_TREE */
	double cTotal;
	unsigned int carr;		/* Klems: calen+1 unsigned; tree: the distribution */
	int calen;
	unsigned int basis;		/* Klems: basis of the sampled vectors, and its kind */
	int kind;
	double gridIn[3];		/* tree: the incident direction the distribution is for */
};

static __device__ __noinline__ void ox9CompCdist(const unsigned int *W, unsigned int comp, const double *inVec, Ox9SDCdist &cd)
{
	const unsigned int data = W[comp + OX9_COMP_DATA];
	cd.type = 0;
	cd.cTotal = 0.0;
	if (W[comp + OX9_COMP_TYPE] == OX9_COMP_KLEMS) {	/* SDgetMtxCDist() */
		int indx = ox9KlemsNdx(inVec, W + W[data + OX9_KLEMS_IBASIS], (int)W[data + OX9_KLEMS_IKIND]);
		if (indx >= 0) {
			cd.calen = (int)W[data + OX9_KLEMS_NOUT];
			cd.carr = W[data + OX9_KLEMS_CDF] + (unsigned int)indx * (cd.calen + 1);
			cd.cTotal = ox9Wf(W, W[data + OX9_KLEMS_CTOT] + indx);
			cd.basis = W[data + OX9_KLEMS_OBASIS];
			cd.kind = (int)W[data + OX9_KLEMS_OKIND];
		} else {
			indx = ox9KlemsNdx(inVec, W + W[data + OX9_KLEMS_OBASIS], (int)W[data + OX9_KLEMS_OKIND]);
			if (indx < 0)
				return;
			cd.calen = (int)W[data + OX9_KLEMS_NINC];
			cd.carr = W[data + OX9_KLEMS_RCDF] + (unsigned int)indx * (cd.calen + 1);
			cd.cTotal = ox9Wf(W, W[data + OX9_KLEMS_RCTOT] + indx);
			cd.basis = W[data + OX9_KLEMS_IBASIS];
			cd.kind = (int)W[data + OX9_KLEMS_IKIND];
		}
		cd.type = OX9_COMP_KLEMS;
		return;
	}
	/* SDgetTreCDist(), with the distribution of the nearest grid direction */
	const int sidef = (int)W[data + OX9_TREE_SIDEF], ndim = (int)W[data + OX9_TREE_NDIM];
	int mode = sidef;
	switch (sidef) {
	case OX9_SD_FREFL: if (inVec[2] < 0) return; break;
	case OX9_SD_BREFL: if (inVec[2] > 0) return; break;
	case OX9_SD_FXMIT: if (inVec[2] < 0) mode = OX9_SD_BXMIT; break;
	case OX9_SD_BXMIT: if (inVec[2] > 0) mode = OX9_SD_FXMIT; break;
	default: return;
	}
	const unsigned int grid = W[data + (inVec[2] > 0 ? OX9_TREE_GRIDF : OX9_TREE_GRIDB)];
	if (!grid)
		return;
	double g[2];
	int cell;
	const double rho = sqrt(inVec[0] * inVec[0] + inVec[1] * inVec[1]);
	if (ndim == 3) {
		g[0] = (.5 - OX9_FTINY) - .5 * rho;
		cell = (int)(g[0] * OX9_BSDF_GRID3);
		cell = cell < 0 ? 0 : cell >= OX9_BSDF_GRID3 ? OX9_BSDF_GRID3 - 1 : cell;
	} else {
		if (mode != sidef)
			ox9DiskToSquare(g, inVec[0], inVec[1]);
		else
			ox9DiskToSquare(g, -inVec[0], -inVec[1]);
		int cx = (int)(g[0] * OX9_BSDF_GRID4), cy = (int)(g[1] * OX9_BSDF_GRID4);
		cx = cx < 0 ? 0 : cx >= OX9_BSDF_GRID4 ? OX9_BSDF_GRID4 - 1 : cx;
		cy = cy < 0 ? 0 : cy >= OX9_BSDF_GRID4 ? OX9_BSDF_GRID4 - 1 : cy;
		cell = cy * OX9_BSDF_GRID4 + cx;
	}
	const unsigned int at = grid + 4 * (unsigned int)cell;
	if (!W[at])
		return;
	cd.carr = W[at];
	cd.calen = (int)W[cd.carr + OX9_TCD_CALEN];
	cd.cTotal = ox9Wf(W, cd.carr + OX9_TCD_TOTAL);
	if (ndim == 3) {	/* same azimuth as inVec */
		const double r = ox9Wf(W, at + 1);
		double c = 1.0, s = 0.0;
		if (rho > 0.0) {
			c = inVec[0] / rho;
			s = inVec[1] / rho;
		}
		cd.gridIn[0] = r * c;
		cd.gridIn[1] = r * s;
	} else {
		cd.gridIn[0] = ox9Wf(W, at + 1);
		cd.gridIn[1] = ox9Wf(W, at + 2);
	}
	cd.gridIn[2] = ox9Wf(W, at + 3);
	cd.type = OX9_COMP_TREE;
}

/* sampCDist(): ioVec gets the sampled direction */
static __device__ bool ox9CompSample(const unsigned int *W, const Ox9SDCdist &cd, double *ioVec, double randX, Ox9Rng &rng)
{
	if (cd.type == OX9_COMP_KLEMS) {	/* SDsampMtxCDist() */
		const unsigned int maxval = ~0u;
		const unsigned int target = (unsigned int)(randX * maxval);
		const unsigned int *carr = W + cd.carr;
		int i, iupper, ilower;
		ilower = 0; iupper = cd.calen;
		while ((i = (iupper + ilower) >> 1) != ilower)
			if (target >= carr[i])
				ilower = i;
			else
				iupper = i;
		randX = (randX * maxval - carr[ilower]) / (double)(carr[iupper] - carr[ilower]);
		return ox9KlemsVec(ioVec, i + randX, W + cd.basis, cd.kind, rng);
	}
	/* SDsampTreCDist() */
	const unsigned int cumlmax = ~0u;
	const unsigned int target = (unsigned int)(randX * cumlmax);
	const unsigned int *carr = W + cd.carr + OX9_TCD_SIZE;
	const int sidef = (int)W[cd.carr + OX9_TCD_SIDEF];
	if (ioVec[2] > 0) {
		if ((sidef != OX9_SD_FREFL) & (sidef != OX9_SD_FXMIT))
			return false;
	} else if ((sidef != OX9_SD_BREFL) & (sidef != OX9_SD_BXMIT))
		return false;
	int i, iupper, ilower;
	ilower = 0; iupper = cd.calen;
	while ((i = (iupper + ilower) >> 1) != ilower)
		if (target >= carr[2 * i + 1])
			ilower = i;
		else
			iupper = i;
	randX = (randX * cumlmax - carr[2 * ilower + 1]) / (double)(carr[2 * iupper + 1] - carr[2 * ilower + 1]);
	const ox9Bitmask hndx = (ox9Bitmask)((randX * carr[2 * iupper] + (1. - randX) * carr[2 * ilower]) *
		(double)((ox9Bitmask)1 << 32));
	ox9Bitmask hcoord[2];
	ox9HilbertI2c2(32, hndx, hcoord);
	double gpos[3];
	for (int k = 2; k--; )
		gpos[k] = ((double)hcoord[k] + ox9Frand(rng)) / (double)((ox9Bitmask)1 << 32);
	ox9SquareToDisk(gpos, gpos[0], gpos[1]);
	gpos[2] = 1. - gpos[0] * gpos[0] - gpos[1] * gpos[1];
	gpos[2] = sqrt(gpos[2] * (gpos[2] > 0));
	if ((sidef == OX9_SD_BREFL) | (sidef == OX9_SD_FXMIT))
		gpos[2] = -gpos[2];
	if (W[cd.carr + OX9_TCD_ISO]) {	/* spinvector(ioVec, gpos, zvec, atan2(-ioVec[1],-ioVec[0])) */
		const double rho = sqrt(ioVec[0] * ioVec[0] + ioVec[1] * ioVec[1]);
		double c = -1.0, s = 0.0;
		if (rho > 0.0) {
			c = -ioVec[0] / rho;
			s = -ioVec[1] / rho;
		}
		ioVec[0] = gpos[0] * c - gpos[1] * s;
		ioVec[1] = gpos[0] * s + gpos[1] * c;
		ioVec[2] = gpos[2];
	} else {
		ioVec[0] = gpos[0];
		ioVec[1] = gpos[1];
		ioVec[2] = gpos[2];
	}
	return true;
}

/* queryProjSA() */
static __device__ __noinline__ bool ox9CompProjSA(const unsigned int *W, unsigned int comp, double *psa, const double *v1, const double *v2,
	int qflags)
{
	const unsigned int data = W[comp + OX9_COMP_DATA];
	double myPSA[2];
	if (W[comp + OX9_COMP_TYPE] == OX9_COMP_KLEMS) {	/* SDqueryMtxProjSA() */
		const unsigned int *Wi = W + W[data + OX9_KLEMS_IBASIS], *Wo = W + W[data + OX9_KLEMS_OBASIS];
		const int ik = (int)W[data + OX9_KLEMS_IKIND], ok = (int)W[data + OX9_KLEMS_OKIND];
		const bool same = v2 == NULL;
		if (same)
			v2 = v1;
		double out_psa = ox9KlemsOhm(ox9KlemsNdx(v1, Wo, ok), Wo);
		double inc_psa = ox9KlemsOhm(ox9KlemsNdx(v2, Wi, ik), Wi);
		if (!same & (out_psa <= 0) & (inc_psa <= 0)) {
			inc_psa = ox9KlemsOhm(ox9KlemsNdx(v2, Wo, ok), Wo);
			out_psa = ox9KlemsOhm(ox9KlemsNdx(v1, Wi, ik), Wi);
		}
		switch (qflags) {
		case OX9_SDqueryMax:
			if (inc_psa > psa[0]) psa[0] = inc_psa;
			if (out_psa > psa[0]) psa[0] = out_psa;
			break;
		case OX9_SDqueryMin + OX9_SDqueryMax:
			if (inc_psa > psa[1]) psa[1] = inc_psa;
			if (out_psa > psa[1]) psa[1] = out_psa;
			/* fall through */
		case OX9_SDqueryMin:
			if ((inc_psa > 0) & (inc_psa < psa[0])) psa[0] = inc_psa;
			if ((out_psa > 0) & (out_psa < psa[0])) psa[0] = out_psa;
			break;
		}
		return psa[0] > 0;
	}
	if (v2 != NULL) {	/* SDqueryTreProjSA() */
		double hcube[5], y;
		if (!ox9TreeQuery(W, data, v1, v2, &y, NULL, hcube))
			return false;
		const int ndim = (int)W[data + OX9_TREE_NDIM];
		myPSA[0] = hcube[ndim];
		myPSA[1] = myPSA[0] *= myPSA[0] * OX9_PI_D;
	} else {
		Ox9SDCdist cd;
		ox9CompCdist(W, comp, v1, cd);
		if (cd.type != OX9_COMP_TREE)
			myPSA[0] = myPSA[1] = 0;
		else {
			myPSA[0] = ox9Wf(W, cd.carr + OX9_TCD_PSAMIN);
			myPSA[1] = ox9Wf(W, cd.carr + OX9_TCD_PSAMAX);
		}
	}
	switch (qflags) {
	case OX9_SDqueryMax:
		if (myPSA[1] > *psa) *psa = myPSA[1];
		break;
	case OX9_SDqueryMin + OX9_SDqueryMax:
		if (myPSA[1] > psa[1]) psa[1] = myPSA[1];
		/* fall through */
	case OX9_SDqueryMin:
		if ((myPSA[0] > 0) & (myPSA[0] < psa[0])) psa[0] = myPSA[0];
		break;
	}
	return true;
}

/* ---- The BSDF (bsdf.c) ---- */

static __forceinline__ __device__ Ox9SDValue ox9SDLamb(const unsigned int *W, unsigned int at)
{
	Ox9SDValue v;
	v.xyz = f3(ox9Wf(W, at), ox9Wf(W, at + 1), ox9Wf(W, at + 2));
	v.Y = ox9Wf(W, at + 3);
	return v;
}

/* The distribution for the side vectors are on (front: rf or tf) */
static __forceinline__ __device__ unsigned int ox9SDtdf(const unsigned int *W, bool front)
{
	return front ? (W[OX9_BSDF_TF] ? W[OX9_BSDF_TF] : W[OX9_BSDF_TB]) : (W[OX9_BSDF_TB] ? W[OX9_BSDF_TB] : W[OX9_BSDF_TF]);
}

/* SDevalBSDF() */
static __device__ __noinline__ Ox9SDValue ox9SDeval(const unsigned int *W, const double *outVec, const double *inVec)
{
	const bool inFront = inVec[2] > 0, outFront = outVec[2] > 0;
	Ox9SDValue sv;
	unsigned int sdf;
	if (inFront & outFront) {
		sv = ox9SDLamb(W, OX9_BSDF_RLF);
		sdf = W[OX9_BSDF_RF];
	} else if (!(inFront | outFront)) {
		sv = ox9SDLamb(W, OX9_BSDF_RLB);
		sdf = W[OX9_BSDF_RB];
	} else {
		sv = ox9SDLamb(W, OX9_BSDF_TL);
		sdf = ox9SDtdf(W, inFront);
	}
	sv.Y *= 1. / OX9_PI_D;
	sv.xyz = sv.xyz * (float)(1. / OX9_PI_D);
	const int nc = sdf ? (int)W[sdf + 2] : 0;
	for (int i = nc; i-- > 0; ) {
		double y;
		float3 c;
		if (ox9CompValue(W, W[sdf + 3 + i], outVec, inVec, &y, &c)) {
			sv.Y += y;
			sv.xyz += c;
		}
	}
	return sv;
}

/* SDsizeBSDF(); false for an error */
static __device__ __noinline__ bool ox9SDsize(const unsigned int *W, double *projSA, const double *v1, const double *v2, int qflags)
{
	switch (qflags) {
	case OX9_SDqueryMax: projSA[0] = .0; break;
	case OX9_SDqueryMin + OX9_SDqueryMax: projSA[1] = .0; /* fall through */
	case OX9_SDqueryMin: projSA[0] = 10.; break;
	}
	unsigned int rdf, tdf;
	if (v1[2] > 0) {
		rdf = W[OX9_BSDF_RF];
		tdf = ox9SDtdf(W, true);
	} else {
		rdf = W[OX9_BSDF_RB];
		tdf = ox9SDtdf(W, false);
	}
	if (v2 != NULL) {
		if ((v1[2] > 0) ^ (v2[2] > 0))
			rdf = 0;
		else
			tdf = 0;
	}
	bool any = false;
	for (int i = rdf ? (int)W[rdf + 2] : 0; i--; ) {
		if (!ox9CompProjSA(W, W[rdf + 3 + i], projSA, v1, v2, qflags))
			return false;
		any = true;
	}
	for (int i = tdf ? (int)W[tdf + 2] : 0; i--; ) {
		if (!ox9CompProjSA(W, W[tdf + 3 + i], projSA, v1, v2, qflags))
			return false;
		any = true;
	}
	if (!any) {
		projSA[0] = OX9_PI_D;
		if (qflags == OX9_SDqueryMin + OX9_SDqueryMax)
			projSA[1] = OX9_PI_D;
	} else if (qflags == OX9_SDqueryMin + OX9_SDqueryMax && projSA[0] > projSA[1])
		projSA[0] = projSA[1];
	return true;
}

/* SDdirectHemi() */
static __device__ __noinline__ double ox9SDdirectHemi(const unsigned int *W, const double *inVec, int sflags)
{
	double hsum;
	unsigned int rdf, tdf;
	if (inVec[2] > 0) {
		hsum = ox9Wf(W, OX9_BSDF_RLF + 3);
		rdf = W[OX9_BSDF_RF];
		tdf = ox9SDtdf(W, true);
	} else {
		hsum = ox9Wf(W, OX9_BSDF_RLB + 3);
		rdf = W[OX9_BSDF_RB];
		tdf = ox9SDtdf(W, false);
	}
	if ((sflags & (OX9_SDsampDf + OX9_SDsampR)) != OX9_SDsampDf + OX9_SDsampR)
		hsum = .0;
	if ((sflags & (OX9_SDsampDf + OX9_SDsampT)) == OX9_SDsampDf + OX9_SDsampT)
		hsum += ox9Wf(W, OX9_BSDF_TL + 3);
	if (((sflags & (OX9_SDsampSp + OX9_SDsampR)) == OX9_SDsampSp + OX9_SDsampR) & (rdf != 0))
		for (int i = (int)W[rdf + 2]; i-- > 0; ) {
			Ox9SDCdist cd;
			ox9CompCdist(W, W[rdf + 3 + i], inVec, cd);
			hsum += cd.cTotal;
		}
	if (((sflags & (OX9_SDsampSp + OX9_SDsampT)) == OX9_SDsampSp + OX9_SDsampT) & (tdf != 0))
		for (int i = (int)W[tdf + 2]; i-- > 0; ) {
			Ox9SDCdist cd;
			ox9CompCdist(W, W[tdf + 3 + i], inVec, cd);
			hsum += cd.cTotal;
		}
	return hsum;
}

/* SDsampComponent(): ioVec in, sampled direction out. sv.Y 0 with ioVec
 * zeroed: nothing to sample; sv.Y 0 with a direction: a sample of weight 0
 * (a tensor tree sampled for a grid direction, where the BSDF for the
 * actual direction is 0). */
static __device__ __noinline__ Ox9SDValue ox9SDsampComp(const unsigned int *W, unsigned int comp, double *ioVec, double randX, Ox9Rng &rng)
{
	Ox9SDValue sv;
	sv.Y = 0.0;
	sv.xyz = f3(0.0f);
	const double inVec[3] = { ioVec[0], ioVec[1], ioVec[2] };
	Ox9SDCdist cd;
	ox9CompCdist(W, comp, inVec, cd);
	if (cd.type == 0 || cd.cTotal <= 1e-6) {
		ioVec[0] = ioVec[1] = ioVec[2] = 0.0;
		return sv;
	}
	if (!ox9CompSample(W, cd, ioVec, randX, rng)) {
		ioVec[0] = ioVec[1] = ioVec[2] = 0.0;
		return sv;
	}
	double y;
	float3 c;
	if (!ox9CompValue(W, comp, ioVec, inVec, &y, &c) || y <= 0.0)
		return sv;		/* weight 0 */
	sv.Y = cd.cTotal;
	if (cd.type == OX9_COMP_TREE) {		/* sampled from the grid direction's distribution */
		double yg;
		float3 cg;
		if (ox9CompValue(W, comp, ioVec, cd.gridIn, &yg, &cg) && yg > 0.0)
			sv.Y *= y / yg;
	}
	sv.xyz = c * (float)(sv.Y / y);
	return sv;
}

/* SDcompXform(); false if illegal */
static __device__ bool ox9SDcompXform(double m[3][3], const double *sNrm, const double *uVec)
{
	for (int i = 0; i < 3; i++)
		m[2][i] = sNrm[i];
	if (ox9Normalize3(m[2]) == 0)
		return false;
	m[0][0] = uVec[1] * m[2][2] - uVec[2] * m[2][1];	/* fcross(m[0], uVec, m[2]) */
	m[0][1] = uVec[2] * m[2][0] - uVec[0] * m[2][2];
	m[0][2] = uVec[0] * m[2][1] - uVec[1] * m[2][0];
	if (ox9Normalize3(m[0]) == 0)
		return false;
	m[1][0] = m[2][1] * m[0][2] - m[2][2] * m[0][1];	/* fcross(m[1], m[2], m[0]) */
	m[1][1] = m[2][2] * m[0][0] - m[2][0] * m[0][2];
	m[1][2] = m[2][0] * m[0][1] - m[2][1] * m[0][0];
	return true;
}

/* SDinvXform() */
static __device__ bool ox9SDinvXform(double im[3][3], const double v[3][3])
{
	double t[3][3];
	t[0][0] = v[2][2] * v[1][1] - v[2][1] * v[1][2];
	t[0][1] = v[2][1] * v[0][2] - v[2][2] * v[0][1];
	t[0][2] = v[1][2] * v[0][1] - v[1][1] * v[0][2];
	double d = v[0][0] * t[0][0] + v[1][0] * t[0][1] + v[2][0] * t[0][2];
	if (d == 0)
		return false;
	d = 1. / d;
	t[0][0] *= d; t[0][1] *= d; t[0][2] *= d;
	t[1][0] = d * (v[2][0] * v[1][2] - v[2][2] * v[1][0]);
	t[1][1] = d * (v[2][2] * v[0][0] - v[2][0] * v[0][2]);
	t[1][2] = d * (v[1][0] * v[0][2] - v[1][2] * v[0][0]);
	t[2][0] = d * (v[2][1] * v[1][0] - v[2][0] * v[1][1]);
	t[2][1] = d * (v[2][0] * v[0][1] - v[2][1] * v[0][0]);
	t[2][2] = d * (v[1][1] * v[0][0] - v[1][0] * v[0][1]);
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			im[i][j] = t[i][j];
	return true;
}

/* SDmapDir(); false if the result is zero */
static __device__ bool ox9SDmapDir(double *res, const double m[3][3], const double *in)
{
	double t[3];
	for (int i = 0; i < 3; i++)
		t[i] = m[i][0] * in[0] + m[i][1] * in[1] + m[i][2] * in[2];
	if (ox9Normalize3(t) == 0)
		return false;
	res[0] = t[0]; res[1] = t[1]; res[2] = t[2];
	return true;
}
