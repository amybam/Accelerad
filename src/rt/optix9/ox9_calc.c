/*
 *  ox9_calc.c - compile Radiance calc expressions for the GPU.
 *
 *  Radiance evaluates rcontrib bin expressions, and the .cal functions of
 *  patterns, textures, mixtures and *func materials, with its calc
 *  interpreter (calexpr.c, caldefn.c, calfunc.c). Here the expression trees
 *  the CPU parsed, with every variable and function they use, become a
 *  small stack program (Ox9Op) that the device runs (ox9_radiance.cuh,
 *  ox9CalcRun). The semantics follow the CPU:
 *  - variables are evaluated at most once per evaluation and then cached;
 *  - if() and select() evaluate only the argument they return;
 *  - library functions return 0 where the CPU reports a domain or range
 *    error, and so does division by zero;
 *  - functions can be passed as arguments (dot(D,N) in rayinit.cal);
 *  - arg(n) and A1, A2 ... read the modifier's real arguments, baked into
 *    the program, which is compiled per modifier;
 *  - noise3(), noise3x/y/z() and fnoise3() are ports of noise3.c.
 *  One difference: arguments of user-defined functions are evaluated when
 *  the function is called rather than when first used. That only matters
 *  for an argument that is never used and fails, or never ends.
 *
 *  rcontrib's programs (ox9_rcontrib.c) are compiled per modifier, after
 *  its -p parameters are set, so parameters are baked in as constants. Expressions the GPU
 *  cannot evaluate (library functions passed as arguments when they take
 *  a variable number of arguments, and the prism functions) stop rcontrib
 *  with an error that suggests -g-; for a pattern or material they make the
 *  host warn and leave the modifier out.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>
#include <setjmp.h>

#include "ray.h"
#include "calcomp.h"
#include "otypes.h"
#include "func.h"
#include "ox9.h"
#include "ox9_calc.h"

#define MAXDEFS	512			/* variables and functions in one program */
#define NLIBS	(OX9_LIB_FNOISE3 + 1)

typedef struct {
	const char *what;		/* the modifier, for messages */
	Ox9Code *code;
	OBJREC *fobj;			/* arg(n) reads its real arguments; NULL in rcontrib's world context */
	int brdf;				/* 1: NxP ... CbP are channels (m_brdf()); 2: DxA, DyA, DzA (m_direct()) */
	jmp_buf *fail;			/* warn and return here instead of stopping, if set */
	VARDEF *def[MAXDEFS];	/* variables and functions used */
	int is_func[MAXDEFS];
	int entry[MAXDEFS];		/* code address, -1 until compiled */
	int ndefs;
	int nvars;				/* variable slots used */
	int slot[MAXDEFS];		/* variable slot */
	int infunc;				/* compiling a function body (ARG allowed) */
	int stub[NLIBS];		/* library functions passed as arguments: stub address, -1 if none */
} Compiler;

static int emit(Ox9Code *c, int op, int a, int b, double f)
{
	if (c->count == c->cap) {
		c->cap = c->cap ? 2 * c->cap : 256;
		c->op = (Ox9Op *)realloc(c->op, c->cap * sizeof(Ox9Op));
		if (!c->op)
			error(SYSTEM, "out of memory compiling expressions");
	}
	c->op[c->count].op = op;
	c->op[c->count].a = a;
	c->op[c->count].b = b;
	c->op[c->count].pad = 0;
	c->op[c->count].f = f;
	return (int)c->count++;
}

static void unsupported(Compiler *k, const char *what)
{
	if (k->fail) {
		sprintf(errmsg, "%s uses %s, which the OptiX 9 backend cannot evaluate; "
			"the GPU leaves it out (use -g- to run on the CPU)", k->what, what);
		error(WARNING, errmsg);
		longjmp(*k->fail, 1);
	}
	sprintf(errmsg, "bin expression for modifier '%s' uses %s, which the OptiX 9 backend "
		"cannot evaluate; use -g- to run on the CPU", k->what, what);
	error(USER, errmsg);
}

/* Index of a variable or function definition, added on first use. */
static int defIndex(Compiler *k, VARDEF *dp, int is_func)
{
	int i;
	for (i = 0; i < k->ndefs; i++)
		if (k->def[i] == dp)
			return i;
	if (k->ndefs >= MAXDEFS)
		unsupported(k, "too many variables and functions");
	k->def[i] = dp;
	k->is_func[i] = is_func;
	k->entry[i] = -1;
	k->slot[i] = is_func ? -1 : k->nvars++;
	if (k->nvars > OX9_CALC_VARS)
		unsupported(k, "too many variables");
	k->ndefs++;
	return i;
}

static const struct { const char *name; int lib; int nargs; } library[] = {
	{ "sqrt", OX9_LIB_SQRT, 1 }, { "sin", OX9_LIB_SIN, 1 }, { "cos", OX9_LIB_COS, 1 },
	{ "tan", OX9_LIB_TAN, 1 }, { "asin", OX9_LIB_ASIN, 1 }, { "acos", OX9_LIB_ACOS, 1 },
	{ "atan", OX9_LIB_ATAN, 1 }, { "atan2", OX9_LIB_ATAN2, 2 }, { "exp", OX9_LIB_EXP, 1 },
	{ "log", OX9_LIB_LOG, 1 }, { "log10", OX9_LIB_LOG10, 1 }, { "floor", OX9_LIB_FLOOR, 1 },
	{ "ceil", OX9_LIB_CEIL, 1 }, { "rand", OX9_LIB_RAND, 1 }, { "erf", OX9_LIB_ERF, 1 },
	{ "erfc", OX9_LIB_ERFC, 1 }, { "min", OX9_LIB_MIN, -1 }, { "max", OX9_LIB_MAX, -1 },
	{ "noise3", OX9_LIB_NOISE3, 3 }, { "noise3x", OX9_LIB_NOISE3X, 3 },
	{ "noise3y", OX9_LIB_NOISE3Y, 3 }, { "noise3z", OX9_LIB_NOISE3Z, 3 },
	{ "fnoise3", OX9_LIB_FNOISE3, 3 },
};
#define NLIBRARY	((int)(sizeof(library) / sizeof(library[0])))

static int findLibrary(const char *name)
{
	int i;
	for (i = 0; i < NLIBRARY; i++)
		if (!strcmp(name, library[i].name))
			return i;
	return -1;
}

/* The channel of a variable m_brdf.c sets (setbrdfunc(), mode 1) or
 * m_direct.c sets (redirect(), mode 2), or 0. */
static int brdfChannel(const char *name, int mode)
{
	static const struct { const char *name; int chan, mode; } vars[] = {
		{ "NxP", OX9_CHAN_NXP, 1 }, { "NyP", OX9_CHAN_NYP, 1 }, { "NzP", OX9_CHAN_NZP, 1 },
		{ "RdotP", OX9_CHAN_RDOTP, 1 }, { "CrP", OX9_CHAN_CRP, 1 }, { "CgP", OX9_CHAN_CGP, 1 },
		{ "CbP", OX9_CHAN_CBP, 1 },
		{ "DxA", OX9_CHAN_DXA, 2 }, { "DyA", OX9_CHAN_DYA, 2 }, { "DzA", OX9_CHAN_DZA, 2 },
	};
	size_t n = strcspn(name, "`");	/* the name without its context */
	int i;
	for (i = 0; i < (int)(sizeof(vars) / sizeof(vars[0])); i++)
		if (vars[i].mode == mode && strlen(vars[i].name) == n && !strncmp(name, vars[i].name, n))
			return vars[i].chan;
	return 0;
}

static void compileExpr(Compiler *k, EPNODE *ep);

/* arg(n), as l_arg() in func.c */
static void compileArg(Compiler *k, EPNODE *nexp)
{
	OBJREC *m = k->fobj;
	int i;
	if (!m)
		unsupported(k, "arg() outside a modifier");
	if (nexp->type == NUM) {
		const int n = (int)(nexp->v.num + .5);
		if (n < 1)
			emit(k->code, OX9_OP_NUM, 0, 0, (double)m->oargs.nfargs);
		else if (n > m->oargs.nfargs)
			emit(k->code, OX9_OP_UNDEF, 0, 0, 0.0);	/* "missing real argument": fatal if evaluated */
		else
			emit(k->code, OX9_OP_NUM, 0, 0, m->oargs.farg[n - 1]);
		return;
	}
	compileExpr(k, nexp);
	emit(k->code, OX9_OP_ARGTAB, m->oargs.nfargs, 0, 0.0);
	for (i = 0; i < m->oargs.nfargs; i++)
		emit(k->code, OX9_OP_NUM, 0, 0, m->oargs.farg[i]);
}

static void compileCall(Compiler *k, EPNODE *ep)
{
	EPNODE *fn = ep->v.kid, *arg;
	VARDEF *dp;
	const char *name;
	int nargs = 0, i;

	for (arg = fn->sibling; arg; arg = arg->sibling)
		nargs++;
	if (fn->type == ARG) {	/* a function passed as an argument */
		if (!k->infunc)
			unsupported(k, "a function argument outside a function");
		for (arg = fn->sibling; arg; arg = arg->sibling)
			compileExpr(k, arg);
		emit(k->code, OX9_OP_CALLARG, nargs, fn->v.chan, 0.0);
		return;
	}
	if (fn->type != VAR)
		unsupported(k, "an unknown kind of function call");
	dp = fn->v.ln;

	if (dp->def != NULL && dp->def->v.kid->type == FUNC) {	/* user-defined */
		const int d = defIndex(k, dp, 1);
		for (arg = fn->sibling; arg; arg = arg->sibling)
			compileExpr(k, arg);
		emit(k->code, OX9_OP_CALL, nargs, d, 0.0);	/* b patched to the entry later */
		return;
	}
	if (dp->def == NULL && dp->lib == NULL) {	/* undefined: fatal if evaluated */
		emit(k->code, OX9_OP_UNDEF, 0, 0, 0.0);
		return;
	}
	name = dp->lib ? dp->lib->fname : dp->name;
	if (!strcmp(name, "if")) {
		int jelse, jend;
		if (nargs != 3)
			unsupported(k, "if() without three arguments");
		compileExpr(k, fn->sibling);
		jelse = emit(k->code, OX9_OP_JLE0, 0, 0, 0.0);
		compileExpr(k, fn->sibling->sibling);
		jend = emit(k->code, OX9_OP_JMP, 0, 0, 0.0);
		k->code->op[jelse].a = (int)k->code->count;
		compileExpr(k, fn->sibling->sibling->sibling);
		k->code->op[jend].a = (int)k->code->count;
		return;
	}
	if (!strcmp(name, "select")) {
		int table, n;
		if (nargs < 2)
			unsupported(k, "select() with fewer than two arguments");
		compileExpr(k, fn->sibling);
		emit(k->code, OX9_OP_SELECT, nargs, 0, 0.0);
		table = (int)k->code->count;
		for (n = 0; n < nargs; n++)		/* entries for index 1 .. nargs-1, then the end */
			emit(k->code, OX9_OP_JTAB, 0, 0, 0.0);
		for (n = 1, arg = fn->sibling->sibling; arg; n++, arg = arg->sibling) {
			k->code->op[table + n - 1].a = (int)k->code->count;
			compileExpr(k, arg);
			emit(k->code, OX9_OP_JMP, -1, 0, 0.0);	/* to the end, patched below */
		}
		for (i = table + nargs; i < (int)k->code->count; i++)
			if (k->code->op[i].op == OX9_OP_JMP && k->code->op[i].a == -1)
				k->code->op[i].a = (int)k->code->count;
		k->code->op[table + nargs - 1].a = (int)k->code->count;
		return;
	}
	if (!strcmp(name, "arg")) {
		if (nargs != 1)
			unsupported(k, "arg() without one argument");
		compileArg(k, fn->sibling);
		return;
	}
	if ((i = findLibrary(name)) >= 0) {
		if (library[i].nargs > 0 ? nargs != library[i].nargs : nargs < 1) {
			char what[128];
			sprintf(what, "%.64s() with %d arguments", name, nargs);
			unsupported(k, what);
		}
		for (arg = fn->sibling; arg; arg = arg->sibling)
			compileExpr(k, arg);
		emit(k->code, OX9_OP_LIB, nargs, library[i].lib, 0.0);
		return;
	}
	{
		char what[128];
		sprintf(what, "the function %.64s()", name);
		unsupported(k, what);
	}
}

static void compileExpr(Compiler *k, EPNODE *ep)
{
	switch (ep->type) {
	case NUM:
		emit(k->code, OX9_OP_NUM, 0, 0, ep->v.num);
		return;
	case CHAN:
		if (ep->v.chan < 1 || ep->v.chan > 27)
			unsupported(k, "an unknown ray channel");
		emit(k->code, OX9_OP_CHAN, ep->v.chan, 0, 0.0);
		return;
	case ARG:
		if (!k->infunc)
			unsupported(k, "a function argument outside a function");
		emit(k->code, OX9_OP_ARG, ep->v.chan, 0, 0.0);
		return;
	case UMINUS:
		compileExpr(k, ep->v.kid);
		emit(k->code, OX9_OP_NEG, 0, 0, 0.0);
		return;
	case VAR: {
		VARDEF *dp = ep->v.ln;
		EPNODE *rhs;
		int ch;
		if (k->brdf && (ch = brdfChannel(dp->name, k->brdf)) > 0) {
			emit(k->code, OX9_OP_CHAN, ch, 0, 0.0);
			return;
		}
		if (dp->def == NULL) {
			int lib;
			if (dp->lib != NULL && (lib = findLibrary(dp->lib->fname)) >= 0 && library[lib].nargs > 0) {
				emit(k->code, OX9_OP_FADDR, 1, lib, 0.0);	/* a library function passed as an argument */
				return;
			}
			if (dp->lib != NULL)
				unsupported(k, "a library function passed as an argument");
			/* The CPU stops only if the variable is evaluated, so do the same. */
			emit(k->code, OX9_OP_UNDEF, 0, 0, 0.0);
			return;
		}
		if (dp->def->v.kid->type == FUNC) {	/* a function passed as an argument */
			emit(k->code, OX9_OP_FADDR, 0, defIndex(k, dp, 1), 0.0);
			return;
		}
		if (dp->def->v.kid->type != SYM) {
			emit(k->code, OX9_OP_UNDEF, 0, 0, 0.0);
			return;
		}
		rhs = dp->def->v.kid->sibling;
		if (rhs->type == NUM)		/* constant, including -p parameters */
			emit(k->code, OX9_OP_NUM, 0, 0, rhs->v.num);
		else {
			const int d = defIndex(k, dp, 0);
			emit(k->code, OX9_OP_VAR, k->slot[d], d, 0.0);	/* b patched to the entry later */
		}
		return;
	}
	case FUNC:
		compileCall(k, ep);
		return;
	case '+': case '-': case '*': case '/': case '^':
		compileExpr(k, ep->v.kid);
		compileExpr(k, ep->v.kid->sibling);
		emit(k->code, ep->type == '+' ? OX9_OP_ADD : ep->type == '-' ? OX9_OP_SUB :
			ep->type == '*' ? OX9_OP_MUL : ep->type == '/' ? OX9_OP_DIV : OX9_OP_POW, 0, 0, 0.0);
		return;
	default:
		unsupported(k, "an unknown operator");
	}
}

static void initCompiler(Compiler *k, Ox9Code *code, const char *what, OBJREC *fobj, int brdf)
{
	int i;
	memset(k, 0, sizeof(*k));
	k->what = what;
	k->code = code;
	k->fobj = fobj;
	k->brdf = brdf;
	for (i = 0; i < NLIBS; i++)
		k->stub[i] = -1;
}

/* Compile the bodies of the variables and functions used, the stubs of
 * library functions passed as arguments, and resolve addresses from first. */
static void finish(Compiler *k, int first)
{
	int d, i, done;
	do {
		done = 1;
		for (d = 0; d < k->ndefs; d++) {
			EPNODE *def;
			if (k->entry[d] >= 0)
				continue;
			done = 0;
			def = k->def[d]->def;
			k->entry[d] = (int)k->code->count;
			k->infunc = k->is_func[d];
			compileExpr(k, def->v.kid->sibling);
			emit(k->code, OX9_OP_RET, 0, 0, 0.0);
		}
	} while (!done);
	for (i = first; i < (int)k->code->count; i++)	/* stubs: ARG 1 .. n, LIB, RET */
		if (k->code->op[i].op == OX9_OP_FADDR && k->code->op[i].a == 1 && k->stub[k->code->op[i].b] < 0) {
			const int lib = k->code->op[i].b;
			int j;
			k->stub[lib] = (int)k->code->count;
			for (j = 1; j <= library[lib].nargs; j++)
				emit(k->code, OX9_OP_ARG, j, 0, 0.0);
			emit(k->code, OX9_OP_LIB, library[lib].nargs, library[lib].lib, 0.0);
			emit(k->code, OX9_OP_RET, 0, 0, 0.0);
		}
	for (i = first; i < (int)k->code->count; i++) {	/* resolve calls */
		Ox9Op *op = &k->code->op[i];
		if (op->op == OX9_OP_VAR || op->op == OX9_OP_CALL)
			op->b = k->entry[op->b];
		else if (op->op == OX9_OP_FADDR) {
			op->b = op->a ? k->stub[op->b] : k->entry[op->b];
			op->a = 0;
		}
	}
}

int ox9CalcCompileBin(Ox9Code *code, const char *what, EPNODE *ep, int *nvars)
{
	Compiler k;
	int entry;

	initCompiler(&k, code, what, NULL, 0);
	entry = (int)code->count;
	compileExpr(&k, ep);
	emit(code, OX9_OP_END, 0, 0, 0.0);
	finish(&k, entry);
	*nvars = k.nvars;
	return entry;
}

int ox9CalcCompileFunc(Ox9Code *code, OBJREC *m, EPNODE **ep, int n, int brdf, char **fnames, int nf, int nin)
{
	Compiler k;
	jmp_buf fail;
	char what[256];
	const size_t start = code->count;
	int i, j, entry;

	sprintf(what, "%s \"%.200s\"", ofun[m->otype].funame, m->oname);
	initCompiler(&k, code, what, m, brdf);
	k.fail = &fail;
	if (setjmp(fail)) {
		code->count = start;	/* drop what was compiled */
		return -1;
	}
	if (n + nf > OX9_CALC_OUT)
		unsupported(&k, "too many expressions");
	entry = (int)code->count;
	for (i = 0; i < n; i++) {
		compileExpr(&k, ep[i]);
		emit(code, OX9_OP_OUT, i, 0, 0.0);
	}
	for (j = 0; j < nf; j++) {	/* funvalue(fnames[j], nin, inputs) */
		const char *fname = fnames[j];
		int in0 = 0, na = nin;
		VARDEF *vp;
		if (fname[0] == '0' && !fname[1]) {	/* m_brdf(): "0" is zero */
			emit(code, OX9_OP_NUM, 0, 0, 0.0);
			emit(code, OX9_OP_OUT, n + j, 0, 0.0);
			continue;
		}
		if (nin < 0) {		/* p_cdata(), p_pdata(): one input or all three */
			if (fundefined((char *)fname) < 3)
				in0 = j, na = 1;
			else
				na = 3;
		}
		vp = varlookup((char *)fname);
		if (vp == NULL || vp->def == NULL || vp->def->v.kid->type != FUNC) {
			LIBR *lp = vp != NULL ? vp->lib : liblookup((char *)fname);
			const int lib = lp != NULL ? findLibrary(lp->fname) : -1;
			if (lib < 0 || library[lib].nargs != na) {
				char why[128];
				sprintf(why, "the function %.64s()", fname);
				unsupported(&k, why);
			}
			for (i = 0; i < na; i++)
				emit(code, OX9_OP_IN, in0 + i, 0, 0.0);
			emit(code, OX9_OP_LIB, na, library[lib].lib, 0.0);
		} else {
			for (i = 0; i < na; i++)
				emit(code, OX9_OP_IN, in0 + i, 0, 0.0);
			emit(code, OX9_OP_CALL, na, defIndex(&k, vp, 1), 0.0);
		}
		emit(code, OX9_OP_OUT, n + j, 0, 0.0);
	}
	emit(code, OX9_OP_END, 0, 0, 0.0);
	finish(&k, entry);
	return entry;
}
