#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (1310720 * WORKLOAD_SCALE)

int main(void) {
  static uint64_t table[256];
  const uint64_t polynomial = UINT64_C(0xc96c5795d7870f42);
  for (uint32_t index = 0; index < 256; ++index) {
    uint64_t value = index;
    for (int bit = 0; bit < 8; ++bit) {
      value = (value >> 1) ^ ((value & 1u) ? polynomial : 0u);
    }
    table[index] = value;
  }
  uint64_t crc = UINT64_C(0xffffffffffffffff);
  uint32_t state = UINT32_C(0x12345678);
  for (int index = 0; index < N; ++index) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    uint8_t byte = (uint8_t)(state >> 24);
    crc = table[(crc ^ byte) & UINT8_C(0xff)] ^ (crc >> 8);
  }
  printf("%" PRIu64 "\n", crc ^ UINT64_C(0xffffffffffffffff));
  return 0;
}
