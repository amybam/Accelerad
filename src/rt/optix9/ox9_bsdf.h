/*
 *  ox9_bsdf.h - BSDF data (libbsdf) for the OptiX 9 backend.
 */
#ifndef OX9_BSDF_H
#define OX9_BSDF_H

#include "ox9_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pack loaded BSDF sd into a block of *nwords 32-bit words (malloc'ed) laid
 * out as OX9_BSDF_* describes; offsets in it are relative to its start. */
unsigned int *ox9BsdfBlock(SDData *sd, size_t *nwords);

#ifdef __cplusplus
}
#endif

#endif
