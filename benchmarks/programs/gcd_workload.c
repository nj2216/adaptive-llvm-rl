#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (160000 * WORKLOAD_SCALE)

static uint32_t gcd(uint32_t left, uint32_t right) {
  while (right != 0) {
    uint32_t remainder = left % right;
    left = right;
    right = remainder;
  }
  return left;
}

int main(void) {
  uint64_t checksum = 0;
  for (uint32_t index = 1; index <= N; ++index) {
    uint32_t left = index * UINT32_C(2654435761) ^ UINT32_C(0x9e3779b9);
    uint32_t right = (index * 97u + 11u) % UINT32_C(1000003);
    checksum += gcd(left, right + 1u) * (uint64_t)(index % 257u + 1u);
  }
  printf("%" PRIu64 "\n", checksum);
  return 0;
}
