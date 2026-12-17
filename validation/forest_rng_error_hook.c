/* Original MIT validation-only interception of gfortran numeric ERROR STOP. */
#include <stdbool.h>
#include <stdint.h>
static void (*forest_snapshot_hook)(void) = 0;
void fsk_forest_register_error_snapshot(void (*callback)(void)) {
    forest_snapshot_hook = callback;
}
extern void __real__gfortran_error_stop_numeric(int32_t code, bool quiet);
void __wrap__gfortran_error_stop_numeric(int32_t code, bool quiet) {
    void (*callback)(void) = forest_snapshot_hook;
    forest_snapshot_hook = 0;
    if (callback) callback();
    __real__gfortran_error_stop_numeric(code, quiet);
}
