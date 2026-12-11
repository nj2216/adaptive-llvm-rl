#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (16777216 * WORKLOAD_SCALE)

int main(void) {
  uint64_t counts[256] = {0};
  uint32_t state = UINT32_C(0x12345678);
  for (int index = 0; index < N; ++index) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    ++counts[(unsigned)(state & UINT32_C(255))];
  }

  uint64_t checksum = UINT64_C(2166136261);
  for (unsigned value = 0; value < 256; ++value) {
    checksum ^= counts[value] + (uint64_t)value * UINT64_C(2654435761);
    checksum *= UINT64_C(16777619);
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
