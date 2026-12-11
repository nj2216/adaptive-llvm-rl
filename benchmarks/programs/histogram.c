#include <stdio.h>

#define N 65536
#define BINS 256

int main(void) {
  static unsigned char values[N];
  unsigned counts[BINS] = {0};
  for (int i = 0; i < N; ++i) {
    values[i] = (unsigned char)(i * 73 + (i >> 4));
  }
  for (int i = 0; i < N; ++i) {
    ++counts[values[i]];
  }
  unsigned checksum = 0;
  for (int i = 0; i < BINS; ++i) {
    checksum += counts[i] * (unsigned)i;
  }
  printf("%u %u\n", counts[0], checksum);
  return 0;
}
