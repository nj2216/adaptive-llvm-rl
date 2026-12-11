#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define VALUES (131072 * WORKLOAD_SCALE)
#define QUERIES (262144 * WORKLOAD_SCALE)

static uint32_t lower_bound(const uint32_t *values, uint32_t target) {
  uint32_t first = 0;
  uint32_t last = VALUES;
  while (first < last) {
    uint32_t middle = first + (last - first) / 2;
    if (values[middle] < target) {
      first = middle + 1;
    } else {
      last = middle;
    }
  }
  return first;
}

int main(void) {
  static uint32_t values[VALUES];
  for (uint32_t index = 0; index < VALUES; ++index) {
    values[index] = index * 7u + 3u;
  }
  uint64_t checksum = 0;
  uint32_t state = UINT32_C(0x243f6a88);
  for (uint32_t query = 0; query < QUERIES; ++query) {
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    uint32_t target = state % (VALUES * 7u + 11u);
    checksum += lower_bound(values, target) + (uint64_t)(query & 7u);
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
