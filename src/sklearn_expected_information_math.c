/* Original MIT runtime adapter for sklearn's libc scalar EMI calculations. */
#include <math.h>
#ifdef _WIN32
#include <windows.h>
typedef double (__cdecl *scalar_math)(double);
static INIT_ONCE math_once = INIT_ONCE_STATIC_INIT;
static scalar_math source_log, source_exp, source_lgamma;
static BOOL CALLBACK initialize_math(PINIT_ONCE once, PVOID parameter, PVOID *context)
{
    HMODULE runtime = GetModuleHandleA("ucrtbase.dll");
    union { FARPROC generic; scalar_math scalar; } address;
    (void)once; (void)parameter; (void)context;
    if (!runtime) runtime = LoadLibraryA("ucrtbase.dll");
    if (runtime) {
        address.generic = GetProcAddress(runtime, "log"); source_log = address.scalar;
        address.generic = GetProcAddress(runtime, "exp"); source_exp = address.scalar;
        address.generic = GetProcAddress(runtime, "lgamma"); source_lgamma = address.scalar;
    }
    return TRUE;
}
#endif
double fsklearn_emi_log(double x)
{
#ifdef _WIN32
    InitOnceExecuteOnce(&math_once, initialize_math, NULL, NULL);
    if (source_log) return source_log(x);
#endif
    return log(x);
}
double fsklearn_emi_exp(double x)
{
#ifdef _WIN32
    InitOnceExecuteOnce(&math_once, initialize_math, NULL, NULL);
    if (source_exp) return source_exp(x);
#endif
    return exp(x);
}
double fsklearn_emi_lgamma(double x)
{
#ifdef _WIN32
    InitOnceExecuteOnce(&math_once, initialize_math, NULL, NULL);
    if (source_lgamma) return source_lgamma(x);
#endif
    return lgamma(x);
}
