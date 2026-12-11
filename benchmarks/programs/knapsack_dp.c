#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define ITEMS (65536 * WORKLOAD_SCALE)
#define CAPACITY 1024

int main(void) {
  static uint64_t best[CAPACITY + 1];
  static uint32_t weights[ITEMS];
  static uint64_t values[ITEMS];
  uint32_t state = UINT32_C(0x6d2b79f5);
  for (int item = 0; item < ITEMS; ++item) {
    state = state * UINT32_C(1103515245) + UINT32_C(12345);
    weights[item] = state % 47u + 1u;
    values[item] = ((uint64_t)state << 9) ^ (uint64_t)(item * 7919u);
  }
  for (int item = 0; item < ITEMS; ++item) {
    for (int capacity = CAPACITY; capacity >= (int)weights[item]; --capacity) {
      uint64_t candidate = best[capacity - weights[item]] + values[item];
      if (candidate > best[capacity]) {
        best[capacity] = candidate;
      }
    }
  }
  uint64_t checksum = 0;
  for (int capacity = 0; capacity <= CAPACITY; ++capacity) {
    checksum = checksum * UINT64_C(1315423911) + best[capacity];
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
