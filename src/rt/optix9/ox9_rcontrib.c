/*
 *  ox9_rcontrib.c - rcontrib entry point for the OptiX 7+ backend (not yet ported).
 */

#include "accelerad_copyright.h"

#include "ray.h"
#include "lookup.h"
#include "ox9.h"

void contribOptix(const size_t width, const size_t height, const size_t ray_count, const unsigned int imm_irrad,
	const unsigned int lim_dist, const unsigned int contrib, const unsigned int bins, double *rays, LUTAB *modifiers)
{
	error(USER, "rcontrib is not yet ported to the OptiX 9 GPU backend (port phase 4); use -g- to run on the CPU");
}
