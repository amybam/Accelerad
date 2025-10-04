/*
 *  ox9_calc.h - compile rcontrib bin expressions (-b) for the GPU.
 */

#pragma once

#include "ox9_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fill mods[i] for each of the count modifier names (rcontrib's modname[]
 * order) and compile their bin expressions into *code (malloc'ed, *ncode
 * instructions). Stops with a USER error for expressions the GPU cannot
 * evaluate. Needs ray.h, lookup.h and rcontrib.h. */
void ox9CalcCompile(LUTAB *modifiers, const char **names, int count, Ox9Modifier *mods, Ox9Op **code, size_t *ncode);

#ifdef __cplusplus
}
#endif
