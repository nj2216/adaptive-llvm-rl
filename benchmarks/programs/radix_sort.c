#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (65536 * WORKLOAD_SCALE)
#define RADIX 256

int main(void) {
  static uint32_t values[N];
  static uint32_t scratch[N];
  unsigned counts[RADIX];

  uint32_t state = UINT32_C(0x6d2b79f5);
  for (int index = 0; index < N; ++index) {
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    values[index] = state;
  }
  for (unsigned shift = 0; shift < 32; shift += 8) {
    for (int index = 0; index < RADIX; ++index) {
      counts[index] = 0;
    }
    for (int index = 0; index < N; ++index) {
      ++counts[(values[index] >> shift) & UINT32_C(255)];
    }
    unsigned total = 0;
    for (int index = 0; index < RADIX; ++index) {
      unsigned old_count = counts[index];
      counts[index] = total;
      total += old_count;
    }
    for (int index = 0; index < N; ++index) {
      unsigned bucket = (unsigned)((values[index] >> shift) & UINT32_C(255));
      scratch[counts[bucket]++] = values[index];
    }
    for (int index = 0; index < N; ++index) {
      values[index] = scratch[index];
    }
  }

  uint64_t checksum = UINT64_C(1469598103934665603);
  for (int index = 0; index < N; index += 17) {
    checksum ^= (uint64_t)values[index] + (uint64_t)index;
    checksum *= UINT64_C(1099511628211);
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
