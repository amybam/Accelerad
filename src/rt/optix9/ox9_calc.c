/*
 *  ox9_calc.c - compile rcontrib bin expressions (-b) for the GPU.
 *
 *  Radiance evaluates a bin expression with its calc interpreter
 *  (calexpr.c, caldefn.c, calfunc.c) once for each ray that reaches a tracked
 *  modifier. Here each modifier's expression tree, with every variable and
 *  function it uses, becomes a small stack program (Ox9Op) that the device
 *  runs (ox9_radiance.cuh, ox9CalcRun). The semantics follow the CPU:
 *  - variables are evaluated at most once per evaluation and then cached;
 *  - if() and select() evaluate only the argument they return;
 *  - library functions return 0 where the CPU reports a domain or range
 *    error, and so does division by zero.
 *  One difference: arguments of user-defined functions are evaluated when
 *  the function is called rather than when first used. That only matters
 *  for an argument that is never used and fails, or never ends.
 *
 *  Programs are compiled per modifier, after its -p parameters are set, so
 *  parameters are baked in as constants. Expressions the GPU cannot
 *  evaluate (functions passed as arguments, arg(), noise and prism
 *  functions) stop rcontrib with an error that suggests -g-.
 */

#include "accelerad_copyright.h"

#include <stdlib.h>
#include <string.h>

#include "ray.h"
#include "calcomp.h"
#include "func.h"
#include "lookup.h"
#include "rcontrib.h"
#include "ox9.h"
#include "ox9_calc.h"

#define MAXDEFS	256			/* variables and functions in one program */

typedef struct {
	Ox9Op *op;
	size_t count, cap;
} Code;

typedef struct {
	const char *modname;
	Code *code;
	VARDEF *def[MAXDEFS];	/* variables and functions used */
	int is_func[MAXDEFS];
	int entry[MAXDEFS];		/* code address, -1 until compiled */
	int ndefs;
	int nvars;				/* variable slots used */
	int slot[MAXDEFS];		/* variable slot */
	int infunc;				/* compiling a function body (ARG allowed) */
} Compiler;

static int emit(Code *c, int op, int a, int b, double f)
{
	if (c->count == c->cap) {
		c->cap = c->cap ? 2 * c->cap : 256;
		c->op = (Ox9Op *)realloc(c->op, c->cap * sizeof(Ox9Op));
		if (!c->op)
			error(SYSTEM, "out of memory compiling bin expressions");
	}
	c->op[c->count].op = op;
	c->op[c->count].a = a;
	c->op[c->count].b = b;
	c->op[c->count].f = (float)f;
	return (int)c->count++;
}

static void unsupported(Compiler *k, const char *what)
{
	sprintf(errmsg, "bin expression for modifier '%s' uses %s, which the OptiX 9 backend "
		"cannot evaluate; use -g- to run on the CPU", k->modname, what);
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
};

static void compileExpr(Compiler *k, EPNODE *ep);

static void compileCall(Compiler *k, EPNODE *ep)
{
	EPNODE *fn = ep->v.kid, *arg;
	VARDEF *dp;
	const char *name;
	int nargs = 0, i;

	if (fn->type != VAR)
		unsupported(k, "a function passed as an argument");
	dp = fn->v.ln;
	for (arg = fn->sibling; arg; arg = arg->sibling)
		nargs++;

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
	for (i = 0; i < (int)(sizeof(library) / sizeof(library[0])); i++)
		if (!strcmp(name, library[i].name)) {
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
		if (dp->def == NULL || dp->def->v.kid->type != SYM) {
			/* The CPU stops only if the variable is evaluated, so do the same. */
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

/* Compile one modifier's bin expression; returns its entry point. */
static int compileModifier(Code *code, MODCONT *mp, int *nvars)
{
	Compiler k;
	int entry, d, i, done;

	memset(&k, 0, sizeof(k));
	k.modname = mp->modname;
	k.code = code;
	entry = (int)code->count;
	compileExpr(&k, mp->binv);
	emit(code, OX9_OP_END, 0, 0, 0.0);
	do {				/* bodies of the variables and functions used */
		done = 1;
		for (d = 0; d < k.ndefs; d++) {
			EPNODE *def;
			if (k.entry[d] >= 0)
				continue;
			done = 0;
			def = k.def[d]->def;
			k.entry[d] = (int)code->count;
			k.infunc = k.is_func[d];
			compileExpr(&k, def->v.kid->sibling);
			emit(code, OX9_OP_RET, 0, 0, 0.0);
		}
	} while (!done);
	for (i = entry; i < (int)code->count; i++)	/* resolve calls */
		if (code->op[i].op == OX9_OP_VAR || code->op[i].op == OX9_OP_CALL)
			code->op[i].b = k.entry[code->op[i].b];
	*nvars = k.nvars;
	return entry;
}

void ox9CalcCompile(LUTAB *modifiers, const char **names, int count, Ox9Modifier *mods, Ox9Op **code, size_t *ncode)
{
	Code c;
	int i;

	memset(&c, 0, sizeof(c));
	for (i = 0; i < count; i++) {
		MODCONT *mp = (MODCONT *)lu_find(modifiers, names[i])->data;
		mods[i].start_bin = mp->start_bin;
		mods[i].nbins = mp->nbins;
		mods[i].nvars = 0;
		if (mp->binv->type == NUM)
			mods[i].entry = -1;	/* single bin */
		else {
			set_eparams((char *)mp->params);
			mods[i].entry = compileModifier(&c, mp, &mods[i].nvars);
		}
	}
	if (!c.count)
		emit(&c, OX9_OP_END, 0, 0, 0.0);	/* never empty */
	*code = c.op;
	*ncode = c.count;
}
