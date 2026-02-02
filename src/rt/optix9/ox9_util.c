/*
 *  ox9_util.c - helpers shared by all tools of the OptiX 7+ backend.
 */

#include "accelerad_copyright.h"

#include <stdio.h>
#include <time.h>
#define __STDC_FORMAT_MACROS
#include <inttypes.h>

#include "rterror.h"
#include "ox9.h"

/* Print the elapsed time for ray tracing (same format as the legacy backend). */
void printRayTracingTime(const clock_t clock)
{
	if (erract[WARNING].pf) {
		const uint64_t ms = (uint64_t)clock * 1000u / CLOCKS_PER_SEC;
		snprintf(errmsg, 512, "Ray tracing total: %" PRIu64 ".%03" PRIu64 " seconds.\n", ms / 1000u, ms % 1000u);
		(*erract[WARNING].pf)(errmsg);
	}
}

/* Wall-clock time in seconds, for -gv timing reports. */
double ox9Seconds(void)
{
	struct timespec ts;
	timespec_get(&ts, TIME_UTC);
	return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

float3 make_float3_host(const double *v)
{
	float3 f;
	f.x = v ? (float)v[0] : 0.0f;
	f.y = v ? (float)v[1] : 0.0f;
	f.z = v ? (float)v[2] : 0.0f;
	return f;
}

unsigned int ox9TraceDepth(const Ox9Context *ctx, int lr)
{
	if (lr == 0)
		return ctx->max_trace_depth;
	return (unsigned int)(lr < 0 ? -lr : lr) + 1u;
}
