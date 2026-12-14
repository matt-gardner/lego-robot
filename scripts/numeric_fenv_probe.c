/* Owned CPU diagnostic only. No library/environment edits or production use. */
#pragma STDC FENV_ACCESS ON
#include <fenv.h>
static fenv_t saved_environment;
static int saved_valid = 0;
int probe_flags(void) { return fetestexcept(FE_ALL_EXCEPT); }
int probe_round(void) { return fegetround(); }
int probe_save_clear(void) {
  int result = fegetenv(&saved_environment);
  if (result != 0) return result;
  saved_valid = 1;
  return feclearexcept(FE_ALL_EXCEPT);
}
int probe_restore(void) {
  if (!saved_valid) return -1;
  int result = fesetenv(&saved_environment);
  saved_valid = 0;
  return result;
}
int probe_all(void) { return FE_ALL_EXCEPT; }
int probe_invalid(void) { return FE_INVALID; }
int probe_divzero(void) { return FE_DIVBYZERO; }
int probe_overflow(void) { return FE_OVERFLOW; }
int probe_underflow(void) { return FE_UNDERFLOW; }
int probe_inexact(void) { return FE_INEXACT; }
