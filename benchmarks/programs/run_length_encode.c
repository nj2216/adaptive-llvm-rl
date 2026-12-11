#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (33554432 * WORKLOAD_SCALE)

int main(void) {
  uint64_t checksum = UINT64_C(0xcbf29ce484222325);
  uint32_t state = UINT32_C(0xabcdef01);
  uint8_t previous = 0;
  uint32_t run = 0;
  for (int index = 0; index < N; ++index) {
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    uint8_t current = (uint8_t)((state >> 24) / 37u);
    if (index == 0 || current != previous) {
      if (index != 0) {
        checksum = (checksum ^ ((uint64_t)run << 8 | previous)) *
                   UINT64_C(1099511628211);
      }
      previous = current;
      run = 1;
    } else {
      ++run;
    }
  }
  checksum = (checksum ^ ((uint64_t)run << 8 | previous)) *
             UINT64_C(1099511628211);
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
