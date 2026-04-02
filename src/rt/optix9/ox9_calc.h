/*
 *  ox9_calc.h - compile Radiance calc expressions for the GPU: rcontrib bin
 *  expressions (-b) and the .cal functions of patterns, textures, mixtures
 *  and materials.
 */

#pragma once

#include "ox9_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A growing program (the instructions of many expressions). */
typedef struct {
	Ox9Op *op;
	size_t count, cap;
} Ox9Code;

/* Compile rcontrib bin expression ep of modifier what (world context,
 * nothing on failure: a USER error suggests -g-). Returns the entry point;
 * *nvars gets the variable slots used. Needs ray.h. */
int ox9CalcCompileBin(Ox9Code *code, const char *what, EPNODE *ep, int *nvars);

/* Compile n expressions of modifier m (parsed by getfunc(), in m's
 * function context) into one program that returns their values in order
 * (OX9_OP_OUT 0 .. n-1). arg(n) reads m's real arguments; with brdf set,
 * NxP, NyP, NzP, RdotP, CrP, CgP and CbP are available. Calls of the nf
 * functions named in fnames (looked up in the current context, "0" for
 * zero as in m_brdf()) with nin inputs (OX9_OP_IN) follow as outputs n ..
 * n+nf-1. With nin < 0, function j gets input j alone, or inputs 0 to 2 if
 * it takes three or more arguments (p_cdata()). Returns the entry point, or -1 after a warning if the GPU cannot
 * evaluate them. */
int ox9CalcCompileFunc(Ox9Code *code, OBJREC *m, EPNODE **ep, int n, int brdf, char **fnames, int nf, int nin);

#ifdef __cplusplus
}
#endif
