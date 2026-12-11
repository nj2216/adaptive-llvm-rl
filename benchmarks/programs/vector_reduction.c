#include <stdio.h>

#define N 100000

int main(void) {
  static unsigned values[N];
  unsigned checksum = 0;
  for (int i = 0; i < N; ++i) {
    values[i] = (unsigned)(i * 17 + 11);
  }
  for (int i = 0; i < N; ++i) {
    checksum = checksum * 33u + values[i];
  }
  printf("%u\n", checksum);
  return checksum == 0;
}
