#include <stdio.h>

#define N 524288

int main(void) {
  static unsigned values[N];
  static unsigned prefixes[N];
  for (int i = 0; i < N; ++i) {
    values[i] = (unsigned)(i * 2654435761u + 97u);
  }
  unsigned running = 0;
  for (int i = 0; i < N; ++i) {
    running += values[i] & 255u;
    prefixes[i] = running;
  }
  unsigned checksum = 0;
  for (int i = 0; i < N; i += 127) {
    checksum ^= prefixes[i];
  }
  printf("%u\n", checksum);
  return 0;
}
