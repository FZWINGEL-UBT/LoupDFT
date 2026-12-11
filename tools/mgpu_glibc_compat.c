// glibc ABI floor for tools/modal_mgpu_pack.sh (x86_64, Ubuntu 22.04).
#include <stdarg.h>
#include <stdint.h>
#include <sys/random.h>
int __real_vsscanf(const char*, const char*, va_list);
__asm__(".symver __real_vsscanf, vsscanf@GLIBC_2.2.5");
long __real_strtol(const char*, char**, int);
__asm__(".symver __real_strtol, strtol@GLIBC_2.2.5");
long long __real_strtoll(const char*, char**, int);
__asm__(".symver __real_strtoll, strtoll@GLIBC_2.2.5");
unsigned long __real_strtoul(const char*, char**, int);
__asm__(".symver __real_strtoul, strtoul@GLIBC_2.2.5");
int __wrap___isoc23_sscanf(const char* s, const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); int r = __real_vsscanf(s, fmt, ap); va_end(ap); return r;
}
long __wrap___isoc23_strtol(const char* s, char** e, int b) { return __real_strtol(s, e, b); }
long long __wrap___isoc23_strtoll(const char* s, char** e, int b) { return __real_strtoll(s, e, b); }
unsigned long __wrap___isoc23_strtoul(const char* s, char** e, int b) { return __real_strtoul(s, e, b); }
uint32_t __wrap_arc4random(void) { uint32_t v = 0; if (getrandom(&v, sizeof(v), 0) < 0) return 0; return v; }
