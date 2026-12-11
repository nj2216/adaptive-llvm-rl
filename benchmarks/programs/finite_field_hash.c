#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (1572864 * WORKLOAD_SCALE)

int main(void) {
  const uint64_t prime = UINT64_C(2147483647);
  uint64_t hash = UINT64_C(17);
  uint32_t state = UINT32_C(0xc001d00d);
  for (int index = 0; index < N; ++index) {
    state = state * UINT32_C(1103515245) + UINT32_C(12345);
    uint64_t byte = (uint64_t)((state >> 16) & UINT32_C(255));
    hash = (hash * UINT64_C(1315423911) + byte +
            (uint64_t)(unsigned)index) %
           prime;
  }
  printf("%" PRIu64 "\n", hash);
  return 0;
}
