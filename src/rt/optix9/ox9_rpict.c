/*
 *  ox9_rpict.c - rpict entry points for the OptiX 7+ backend (not yet ported).
 */

#include "accelerad_copyright.h"

#include "ray.h"
#include "view.h"
#include "ox9.h"

void renderOptix(const VIEW *view, const size_t width, const size_t height, const double dstrpix,
	const double mblur, const double dblur, COLOR *colors, float *depths, void (*freport)(double))
{
	error(USER, "rpict is not yet ported to the OptiX 9 GPU backend (port phase 5); use -g- to run on the CPU");
}

void endOptix()
{
}
