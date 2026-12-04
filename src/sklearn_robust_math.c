/* Original MIT scalar adapter for the fixed-probability robust quantiles.
 * SciPy's Windows GCC 10.3 wheel uses MinGW x87 log/exp/pow with a 53-bit
 * precision control word. Evaluating the compiler's long-double functions
 * at that precision reproduces its intermediate rounding. The control word
 * is thread-local and is restored after every call. Other targets use libm.
 * No SciPy binary or Python runtime is required by the package.
 */
#include <float.h>
#include <math.h>

#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
#define ROBUST_X87_MATH 1
static unsigned short robust_get_control(void)
{
    unsigned short control;
    __asm__ volatile ("fnstcw %0" : "=m" (control) : : "memory");
    return control;
}
static void robust_set_control(unsigned short control)
{
    __asm__ volatile ("fldcw %0" : : "m" (control) : "memory");
}
#endif

double fsklearn_robust_log(double x)
{
#ifdef ROBUST_X87_MATH
    unsigned short saved = robust_get_control();
    volatile long double result;
    long double (*volatile evaluate)(long double) = logl;
    robust_set_control((unsigned short)((saved & ~0x300u) | 0x200u));
    result = evaluate((long double)x);
    robust_set_control(saved);
    return (double)result;
#else
    return log(x);
#endif
}

double fsklearn_robust_exp(double x)
{
#ifdef ROBUST_X87_MATH
    unsigned short saved = robust_get_control();
    volatile long double result;
    long double (*volatile evaluate)(long double) = expl;
    robust_set_control((unsigned short)((saved & ~0x300u) | 0x200u));
    result = evaluate((long double)x);
    robust_set_control(saved);
    return (double)result;
#else
    return exp(x);
#endif
}

double fsklearn_robust_pow(double x, double y)
{
#ifdef ROBUST_X87_MATH
    unsigned short saved = robust_get_control();
    volatile long double result;
    long double (*volatile evaluate)(long double, long double) = powl;
    robust_set_control((unsigned short)((saved & ~0x300u) | 0x200u));
    result = evaluate((long double)x, (long double)y);
    robust_set_control(saved);
    return (double)result;
#else
    return pow(x, y);
#endif
}
