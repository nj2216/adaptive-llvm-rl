#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (65536 * WORKLOAD_SCALE)

static void merge(uint32_t *values, uint32_t *scratch, int first, int middle,
                  int last) {
  int left = first;
  int right = middle;
  for (int index = first; index < last; ++index) {
    if (right >= last || (left < middle && values[left] <= values[right])) {
      scratch[index] = values[left++];
    } else {
      scratch[index] = values[right++];
    }
  }
  for (int index = first; index < last; ++index) {
    values[index] = scratch[index];
  }
}

static void merge_sort(uint32_t *values, uint32_t *scratch, int first,
                       int last) {
  if (last - first < 2) {
    return;
  }
  int middle = first + (last - first) / 2;
  merge_sort(values, scratch, first, middle);
  merge_sort(values, scratch, middle, last);
  merge(values, scratch, first, middle, last);
}

int main(void) {
  static uint32_t values[N];
  static uint32_t scratch[N];
  uint32_t state = UINT32_C(0x13579bdf);
  for (int index = 0; index < N; ++index) {
    state = state * UINT32_C(1103515245) + UINT32_C(12345);
    values[index] = state;
  }
  merge_sort(values, scratch, 0, N);
  uint64_t checksum = 0;
  for (int index = 0; index < N; index += 17) {
    checksum += values[index] ^ (uint64_t)index;
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
