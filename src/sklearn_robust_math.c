/* Original MIT adapter for the scalar pow used by SciPy's quantile kernels. */
#include <math.h>
#ifdef _WIN32
#include <windows.h>
typedef double (__cdecl *binary_math)(double, double);
static INIT_ONCE power_once = INIT_ONCE_STATIC_INIT;
static binary_math source_power;
static BOOL CALLBACK initialize_power(PINIT_ONCE once, PVOID parameter, PVOID *context)
{
    HMODULE runtime = GetModuleHandleA("ucrtbase.dll");
    union { FARPROC generic; binary_math binary; } address;
    (void)once; (void)parameter; (void)context;
    if (!runtime) runtime = LoadLibraryA("ucrtbase.dll");
    if (runtime) {
        address.generic = GetProcAddress(runtime, "pow");
        source_power = address.binary;
    }
    return TRUE;
}
#endif

double fsklearn_robust_pow(double x, double y)
{
#ifdef _WIN32
    InitOnceExecuteOnce(&power_once, initialize_power, NULL, NULL);
    if (source_power) return source_power(x, y);
#endif
    return pow(x, y);
}
