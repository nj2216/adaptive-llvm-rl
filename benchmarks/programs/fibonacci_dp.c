#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif
#define TERMS (1048576 * WORKLOAD_SCALE)

int main(void) {
  static unsigned long long values[TERMS] = {0, 1};
  for (int i = 2; i < TERMS; ++i) {
    values[i] = values[i - 1] + values[i - 2];
  }
  unsigned long long checksum = 0;
  for (int i = 0; i < TERMS; ++i) {
    checksum += values[i] ^ (unsigned long long)(i * 31);
  }
  printf("%llu\n", checksum);
  return 0;
}
