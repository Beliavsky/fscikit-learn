/* Original MIT control-word and rounding-mode regression probe. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

double fsklearn_robust_log(double);
double fsklearn_robust_exp(double);
double fsklearn_robust_pow(double, double);

#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
static unsigned short control_word(void)
{
    unsigned short word;
    __asm__ volatile ("fnstcw %0" : "=m" (word) : : "memory");
    return word;
}
static void set_control(unsigned short word)
{
    __asm__ volatile ("fldcw %0" : : "m" (word) : "memory");
}
#endif

int main(void)
{
    const int rounding[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    fenv_t saved;
    int i, j, checks = 0;
    if (feholdexcept(&saved)) return 1;
    for (i = 0; i < 4; ++i) {
        if (fesetround(rounding[i])) return 2;
        for (j = 0; j < 3; ++j) {
            volatile double result;
#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
            const unsigned short precision[] = {0, 0x200, 0x300};
            unsigned short before = (unsigned short)((control_word() & ~0x300u) | precision[j]);
            set_control(before);
#endif
            result = fsklearn_robust_log(1.25);
            if (!isfinite(result) || fegetround() != rounding[i]) return 3;
#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
            if (control_word() != before) return 4;
#endif
            result = fsklearn_robust_exp(0.25);
            if (!isfinite(result) || fegetround() != rounding[i]) return 5;
#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
            if (control_word() != before) return 6;
#endif
            result = fsklearn_robust_pow(1.25, 1.5);
            if (!isfinite(result) || fegetround() != rounding[i]) return 7;
#if defined(_WIN32) && defined(__GNUC__) && \
    (defined(__i386__) || defined(__x86_64__)) && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
            if (control_word() != before) return 8;
#endif
            checks += 3;
        }
    }
    if (fesetenv(&saved)) return 9;
    printf("Robust scalar math control word and rounding: %d checks PASS\n", checks);
    return 0;
}
